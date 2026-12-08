from __future__ import division, print_function, absolute_import

import os
import logging
import copy
from datetime import datetime
import pickle
import json
import math
from time import sleep
from collections import OrderedDict
import numbers

import pydash
import tensorflow as tf
import numpy as np
from astropy import units as u
from sgp4.api import SatrecArray

from satsim.math import signal_to_noise_ratio, aperture_signal_to_noise_ratio, mean_degrees, diff_degrees, interp_degrees
from satsim.geometry.transform import rotate_and_translate, apply_wrap_around
from satsim.geometry.sprite import load_sprite_from_file
from satsim.image.fpa import analog_to_digital, mv_to_pe, pe_to_mv, add_patch, crop
from satsim.image.psf import gen_gaussian, eod_to_sigma, gen_from_poppy_configuration
from satsim.image.noise import add_photon_noise, add_read_noise
from satsim.image.render import render_piecewise, render_full, render_epsf, normalize_star_render_mode
from satsim.image.coordinates import oversampled_to_detector
from satsim.image.epsf import (
    EPSF_BATCH_ELEMENT_BUDGET_DEFAULT,
    build_epsf_lut,
    phase_nearest_error_bound_px,
    resolve_phase_oversample,
)
from satsim.geometry.distortion import DetectorDistortion, DistortionError, sample_distorted_track, distorted_star_motion
from satsim.geometry.draw import MAX_TRACK_SAMPLES, gen_line, gen_line_from_endpoints, gen_curve_from_points
from satsim.geometry.random import gen_random_points
from satsim.geometry.sstr7 import query_by_los
from satsim.geometry import gcvs5
from satsim.geometry.csvsc import query_by_los as csvsc_query_by_los
from satsim.geometry.sgp4 import (
    create_satrec,
    create_sgp4,
    create_sgp4_from_satrec,
    batch_sgp4_position_gcrs_km,
)
from satsim.geometry.ephemeris import create_ephemeris_object
from satsim.geometry.astrometric import (
    create_topocentric,
    gen_track,
    get_los,
    get_los_azel,
    get_los_radec,
    get_analytical_los,
    load_earth,
    optimized_angle_from_los_cosine,
    radec_to_eci,
)
from satsim.geometry.greatcircle import GreatCircle
from skyfield.toposlib import _ltude
from satsim.geometry.photometric import interpolate_magnitudes, model_to_mv
from satsim.geometry.shadow import earth_shadow_umbra_mask
from satsim.geometry.twobody import create_twobody
from satsim.geometry.observation import create_observation
from satsim.io.satnet import write_frame, write_annotation, set_frame_annotation, init_annotation
from satsim.io.image import save_apng
from satsim.io.czml import save_czml
from satsim.util import tic, toc, MultithreadedTaskQueue, configure_eager, configure_single_gpu, merge_dicts, Profiler
from satsim.clouds import (
    cloud_brightness_pe_from_field,
    cloud_field_from_config,
    cloud_geometry_from_config,
    cloud_layers_from_config,
    crop_cloud_field,
)
from satsim.background import (
    apply_background_stray_augmentation,
    background_components_from_config,
    background_frame_components_from_config,
)
from satsim.geometry import analytic_obs
from satsim.io import analytical
from satsim.config import (
    transform,
    save_debug,
    _transform,
    save_cache,
    parse_cache,
    _ref,
    _has_rkey_deep,
    get_spatial_osf,
)
from satsim.pipeline import _delta_t, _avg_t
from satsim import time

logger = logging.getLogger(__name__)
_MAX_CLOUD_SOURCE_PIXELS = 200_000_000
_CLOUD_PAD_EPSILON_PX = 1e-9


def gen_multi(ssp, eager=True, output_dir='./', input_dir='./', device=None, memory=None, pid=0, output_debug=False, folder_name=None):
    """Generates multiple sets of images. Number of sets is based on the
    parameters `ssp['sim']['samples']`.

    Examples::

        # load a template json file
        ssp = load_json('input/config.json')

        # edit some parameters
        ssp['sim']['samples'] = 50
        ssp['geometry']['obs']['list']['mv'] = 17.5

        # generate SatNet files to the output directory
        gen_multi(ssp, eager=True, output_dir='output/')

    Args:
        ssp: `dict`, static or dynamic satsim configuration and parameters.
        eager: `boolean`, Has no effect. `True` only.
        output_dir: `str`, output directory to save SatNet files.
        input_dir: `str`, typically the input directory of the configuration file.
        device: `array`, array of GPU device IDs to enable. If `None`, enable all.
        pid: `int`, an ID to associate this instance to.
        output_debug: `boolean`, output intermediate debug files.
        folder_name: `str`, Optional name for folder to save files to.
    """
    if(eager):
        configure_eager()

    if device is not None:
        logger.info('Starting process id {} on GPU {} with {} MB.'.format(pid, device, memory if memory is not None else 'MAX'))
        configure_single_gpu(device, memory)

    queue = MultithreadedTaskQueue()

    n = ssp['sim']['samples'] if 'samples' in ssp['sim'] else 1

    for set_num in range(n):

        tic('gen_set', set_num)

        logger.info('Generating set {} of {} on process {}.'.format(set_num + 1, n, pid))

        misc_param = None
        misc_candidate = pydash.objects.get(ssp, 'fpa.noise.misc', None)
        if isinstance(misc_candidate, (dict, list)):
            for key in ('$sample', '$generator', '$function', '$compound'):
                if _has_rkey_deep(misc_candidate, key):
                    misc_param = copy.deepcopy(misc_candidate)
                    break

        # transform the original satsim parameters (eval any random sampling)
        # do a deep copy to preserve the original configuration
        tssp, issp = transform(copy.deepcopy(ssp), input_dir, with_debug=True)

        if misc_param is not None:
            if 'fpa' in tssp:
                tssp['fpa'].setdefault('noise', {})
                tssp['fpa']['noise']['_misc_param'] = misc_param

        tssp['_input_dir'] = input_dir

        # run the transformed parameters
        dir_name = gen_images(tssp, eager, output_dir, set_num, queue=queue, output_debug=output_debug, set_name=folder_name)

        # save intermediate transforms
        save_debug(issp, dir_name)

        logger.info('Finished set {} of {} in {} sec on process {}.'.format(set_num + 1, n, toc('gen_set', set_num), pid))

    queue.stop()
    queue.waitUntilEmpty()
    logger.info('SatSim process {} exiting.'.format(pid))


def gen_images(ssp, eager=True, output_dir='./', sample_num=0, output_debug=False, queue=None, set_name=None):
    """Generates a single set of images.

    Examples::

        # load a template json file
        ssp = load_json('input/config.json')
        ssp = transform(copy.deepcopy(ssp), 'input/')

        # generate SatNet files to the output directory
        gen_images(ssp, eager=True, output_dir='output/')

    Args:
        ssp: `dict`, static satsim configuration and parameters. Any dynamic
            parameters should already be transformed.
        eager: `boolean`, Has no effect. `True` only.
        output_dir: `str`, output directory to save SatNet files.
        sample_num: `int`, recorded to annotation files.
        output_debug: `boolean`, output intermediate debug files.
        queue: `MultithreadedTaskQueue`, if not None, files will be written.
        set_name: `str`, sets the directory name to save the images to, if None, is set to current time.

    Returns:
        A `str`, directory to where the output files are saved.
    """
    ssp_orig = copy.deepcopy(ssp)

    (num_frames, t_exposure, h_fpa_os, w_fpa_os, s_osf, y_ifov, x_ifov, a2d_dtype, height, width) = _parse_sensor_params(ssp)

    dt = datetime.now()
    if set_name is None:
        dir_name = os.path.join(output_dir, dt.isoformat().replace(':','-'))
        set_name = 'sat_{:05d}'.format(sample_num)
    else:
        dir_name = os.path.join(output_dir, set_name)

    # make output dirs
    os.makedirs(dir_name, exist_ok=True)
    dir_debug = os.path.join(dir_name,'Debug')
    if output_debug and not os.path.exists(dir_debug):
        os.makedirs(dir_debug, exist_ok=True)

    # init annotations
    meta_data = init_annotation(
        'dir.name',
        ['{}.{:04d}.json'.format(set_name,x) for x in range(num_frames)],
        height,
        width,
        y_ifov,
        x_ifov)

    astrometrics_list = []
    for fpa_digital, frame_num, astrometrics, obs_os_pix, fpa_conv_star, fpa_conv_targ, bg_tf, dc_tf, rn_tf, num_shot_noise_samples, obs_cache, ground_truth, star_os_pix, segmentation in image_generator(ssp, dir_name, output_debug, dir_debug, with_meta=True, num_sets=1):
        astrometrics_list.append(astrometrics)
        if fpa_digital is not None:
            snr = signal_to_noise_ratio(fpa_conv_targ, fpa_conv_star + bg_tf + dc_tf, rn_tf)
            if num_shot_noise_samples is not None:
                snr = snr * np.sqrt(num_shot_noise_samples)
            meta_data = set_frame_annotation(meta_data, frame_num, h_fpa_os, w_fpa_os, obs_os_pix, [20 * s_osf, 20 * s_osf], snr=snr, star_os_pix=star_os_pix, metadata=astrometrics)
            if queue is not None:
                queue.task(write_frame, {
                    'dir_name': dir_name,
                    'sat_name': set_name,
                    'fpa_digital': fpa_digital.numpy(),
                    'meta_data': copy.deepcopy(meta_data),
                    'frame_num': frame_num,
                    'exposure_time': t_exposure,
                    'time_stamp': astrometrics['exposure_start'],
                    'ssp': ssp_orig,
                    'show_obs_boxes': ssp['sim']['show_obs_boxes'],
                    'show_star_boxes': ssp['sim']['show_star_boxes'],
                    'astrometrics': astrometrics,
                    'save_pickle': ssp['sim']['save_pickle'],
                    'dtype': a2d_dtype,
                    'fits_compression': ssp['sim']['fits_compression'],
                    'save_jpeg': ssp['sim']['save_jpeg'],
                    'ground_truth': ground_truth,
                    'segmentation': segmentation,
                }, tag=dir_name)
            if output_debug:
                with open(os.path.join(dir_debug, 'metadata_{}.json'.format(frame_num)), 'w') as jsonfile:
                    json.dump(meta_data, jsonfile, indent=2, default=str)

            logger.debug('Finished frame {} of {} in {} sec.'.format(frame_num + 1, num_frames, toc('gen_frame', frame_num)))
        else:
            if ssp['sim'].get('analytical_obs', False):
                meta_data = set_frame_annotation(
                    meta_data,
                    frame_num,
                    h_fpa_os,
                    w_fpa_os,
                    obs_os_pix,
                    [20 * s_osf, 20 * s_osf],
                    snr=None,
                    star_os_pix=None,
                    metadata=astrometrics,
                )
                if queue is not None:
                    queue.task(
                        write_annotation,
                        {
                            'dir_name': dir_name,
                            'sat_name': set_name,
                            'meta_data': copy.deepcopy(meta_data),
                            'frame_num': frame_num,
                            'ssp': ssp_orig,
                            'save_pickle': ssp['sim']['save_pickle'],
                        },
                        tag=dir_name,
                    )
            else:
                if queue is not None:
                    def f():
                        return None
                    queue.task(f, {}, tag=dir_name)
                logger.debug('Render mode off. Skipping frame generation.')

    # write movie
    def wait_and_run():
        while True:
            if queue.has_tag(dir_name):
                sleep(0.1)
            else:
                if ssp['sim']['save_movie']:
                    logger.debug('Saving PNG movie.')
                    save_apng(dirname=os.path.join(dir_name,'AnnotatedImages'), filename='movie.png')
                if ssp['sim']['save_czml']:
                    logger.debug('Saving CZML.')
                    save_czml(ssp, obs_cache, astrometrics_list, os.path.join(dir_name,'satsim.czml'))
                return

    if queue is not None:
        queue.task(wait_and_run, {})

    return dir_name


def _parse_sensor_params(ssp):
    """ TODO Temporary.
    """
    s_osf = get_spatial_osf(ssp)

    y_ifov = ssp['fpa']['y_fov'] / ssp['fpa']['height']
    x_ifov = ssp['fpa']['x_fov'] / ssp['fpa']['width']

    if 'crop' in ssp['fpa']:
        cp = ssp['fpa']['crop']
        h_fpa_os = cp['height'] * s_osf
        w_fpa_os = cp['width'] * s_osf
        height = cp['height']
        width = cp['width']
    else:
        h_fpa_os = ssp['fpa']['height'] * s_osf
        w_fpa_os = ssp['fpa']['width'] * s_osf
        height = ssp['fpa']['height']
        width = ssp['fpa']['width']

    t_exposure = ssp['fpa']['time']['exposure']

    num_frames = ssp['fpa']['num_frames']

    if 'dtype' in ssp['fpa']['a2d']:
        a2d_dtype = ssp['fpa']['a2d']['dtype']
    else:
        a2d_dtype = 'uint16'

    return num_frames, t_exposure, h_fpa_os, w_fpa_os, s_osf, y_ifov, x_ifov, a2d_dtype, height, width


def _sample_bilinear_clamped_many(values, rows, cols):
    values = np.asarray(values, dtype=np.float32)
    rows = np.clip(np.asarray(rows, dtype=np.float64), 0.0, values.shape[0] - 1)
    cols = np.clip(np.asarray(cols, dtype=np.float64), 0.0, values.shape[1] - 1)
    r0 = np.floor(rows).astype(np.int64)
    c0 = np.floor(cols).astype(np.int64)
    r1 = np.minimum(r0 + 1, values.shape[0] - 1)
    c1 = np.minimum(c0 + 1, values.shape[1] - 1)
    dr = rows - r0
    dc = cols - c0
    top = values[r0, c0] * (1.0 - dc) + values[r0, c1] * dc
    bottom = values[r1, c0] * (1.0 - dc) + values[r1, c1] * dc
    return top * (1.0 - dr) + bottom * dr


def _sample_bilinear_clamped(values, row, col):
    return float(_sample_bilinear_clamped_many(values, [row], [col])[0])


def _weighted_detector_centroid(rows, cols, weights):
    rows = np.asarray(rows, dtype=np.float64)
    cols = np.asarray(cols, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(rows) & np.isfinite(cols)
    if weights.shape == rows.shape:
        mask &= np.isfinite(weights) & (weights > 0.0)
    else:
        weights = np.ones_like(rows, dtype=np.float64)
    if not np.any(mask):
        return None
    total = float(np.sum(weights[mask]))
    if total <= 0.0:
        return float(np.mean(rows[mask])), float(np.mean(cols[mask]))
    return (
        float(np.sum(rows[mask] * weights[mask]) / total),
        float(np.sum(cols[mask] * weights[mask]) / total),
    )


def _add_cloud_transmission_to_objects(obs_os_pix, cloud_transmission):
    """Annotate objects with the cloud attenuation applied by the renderer.

    The renderer scales each nonzero time-bin sample by the transmission at
    its position before PSF convolution, so ``cloud_transmission`` is the
    flux-weighted mean of the per-sample transmission along the object's
    path. ``cloud_sample_row``/``cloud_sample_col`` locate the flux-weighted
    path centroid.
    """
    if cloud_transmission is None:
        return
    for ob in obs_os_pix:
        rows = np.asarray(ob.get('rrr', []), dtype=np.float64)
        cols = np.asarray(ob.get('rcc', []), dtype=np.float64)
        weights = np.asarray(ob.get('pp', []), dtype=np.float64)
        centroid = _weighted_detector_centroid(rows, cols, weights)
        if centroid is None:
            continue
        ob['cloud_sample_row'] = centroid[0]
        ob['cloud_sample_col'] = centroid[1]
        finite_mask = np.isfinite(rows) & np.isfinite(cols)
        if weights.shape == rows.shape:
            weight_mask = finite_mask & np.isfinite(weights) & (weights > 0.0)
        else:
            weight_mask = np.zeros(rows.shape, dtype=bool)
        if np.any(weight_mask):
            transmission_samples = _sample_bilinear_clamped_many(
                cloud_transmission, rows[weight_mask], cols[weight_mask])
            ob['cloud_transmission'] = float(
                np.sum(transmission_samples * weights[weight_mask]) /
                np.sum(weights[weight_mask]))
        else:
            ob['cloud_transmission'] = _sample_bilinear_clamped(
                cloud_transmission,
                centroid[0],
                centroid[1],
            )
        path_mask = np.isfinite(rows) & np.isfinite(cols)
        if np.count_nonzero(path_mask) > 1:
            path_rows = rows[path_mask]
            path_cols = cols[path_mask]
        else:
            path_rows = np.array([], dtype=np.float64)
            path_cols = np.array([], dtype=np.float64)
        if path_rows.size > 1 and (
                np.max(path_rows) - np.min(path_rows) > 1e-6 or
                np.max(path_cols) - np.min(path_cols) > 1e-6):
            mid = path_rows.size // 2
            samples = [
                _sample_bilinear_clamped(cloud_transmission, path_rows[0], path_cols[0]),
                _sample_bilinear_clamped(cloud_transmission, path_rows[mid], path_cols[mid]),
                _sample_bilinear_clamped(cloud_transmission, path_rows[-1], path_cols[-1]),
            ]
            ob['cloud_transmission_min'] = float(np.min(samples))


def image_generator(ssp, output_dir='.', output_debug=False, dir_debug='./Debug', with_meta=False, eager=True, num_sets=0):
    """Generator function for a single set of images.

    Examples::

        # load a template json file
        ssp = load_json('input/config.json')
        ssp = transform(copy.deepcopy(ssp), 'input/')

        # generate SatNet files to the output directory
        for results in image_generator(ssp, eager=True, output_dir='output/'):
            imshow(results.numpy())

    Args:
        ssp: `dict`, static satsim configuration and parameters. Any dynamic
            parameters should already be transformed.
        output_dir: `str`, root directory for SatSim configuration file.
        sample_num: `int`, recorded to annotation files.
        output_debug: `boolean`, output intermediate debug files.
        dir_debug: `str`, directory to output debug files.
        with_meta: `boolean`, add metadata to the return function.
            exposure_start/exposure_end are per-frame UTC FITS date strings;
            time, when present, remains the astrometric exposure midpoint.
        eager: `boolean`, Has no effect. `True` only.
        num_sets: `int`, number of sets until generator exits. Set to 0 to run forever.

    Returns:
        An `image`, the rendered image. If `with_meta` is set to `True`, additional values are returned:
            fpa_digital: `image`, rendered image.
            frame_num: `int`, frame number.
            astrometrics: `dict`, astrometry meta data.
            obs_os_pix: `dict`, observations meta data.
            fpa_conv_star: `image`, pristine image with stars.
            fpa_conv_targ: `image`, pristine image with targets.
            bg_tf: `image`, background image.
            dc_tf: `image`, dark current image.
            rn_tf: `image`, read noise image.
            num_shot_noise_samples: `int`, number of shot noise samples averaged
    """
    tic('init')
    logger.debug('Initializing variables.')

    misc_param_cfg = None
    if 'fpa' in ssp and 'noise' in ssp['fpa']:
        misc_param_cfg = ssp['fpa']['noise'].pop('_misc_param', None)

    # evaluate any python pipelines
    ssp = _transform(ssp, output_dir, False, True)

    astrometrics = {}
    distortion = DetectorDistortion.from_config(ssp)
    if distortion is not None:
        # A fresh start-of-frame reference gives exported WCS an exact epoch.
        ssp['sim']['star_catalog_query_mode'] = 'frame'
        ssp['sim']['apply_star_wrap_around'] = False
        for ob in ssp.get('geometry', {}).get('obs', {}).get('list', []):
            if isinstance(ob.get('model'), dict) and ob['model'].get('mode') == 'sprite':
                raise DistortionError('Polynomial distortion supports point sources and streaks; sprite models are unsupported.')

    h = ssp['fpa']['height']
    w = ssp['fpa']['width']

    s_osf = get_spatial_osf(ssp)
    t_osf = ssp['sim']['temporal_osf']
    if 'mode' not in ssp['sim']:
        ssp['sim']['mode'] = 'fftconv2p'
    point_rendering = str(ssp['sim'].get('point_rendering', 'bilinear')).lower()
    if point_rendering not in ('floor', 'bilinear', 'phase_nearest'):
        raise ValueError("sim.point_rendering must be 'floor', 'bilinear', or 'phase_nearest'")
    if point_rendering == 'phase_nearest' and ssp['sim']['mode'] != 'epsf':
        raise ValueError('sim.point_rendering="phase_nearest" requires sim.mode="epsf"')

    h_pad_os = 2 * ssp['sim']['padding'] * s_osf
    w_pad_os = 2 * ssp['sim']['padding'] * s_osf

    h_pad_os_div2 = ssp['sim']['padding'] * s_osf
    w_pad_os_div2 = ssp['sim']['padding'] * s_osf

    y_ifov = ssp['fpa']['y_fov'] / ssp['fpa']['height']
    x_ifov = ssp['fpa']['x_fov'] / ssp['fpa']['width']

    y_ifov_os = ssp['fpa']['y_fov'] / ssp['fpa']['height'] / s_osf
    x_ifov_os = ssp['fpa']['x_fov'] / ssp['fpa']['width'] / s_osf

    h_fpa_os = ssp['fpa']['height'] * s_osf
    w_fpa_os = ssp['fpa']['width'] * s_osf

    h_fpa_pad_os = h_fpa_os + h_pad_os
    w_fpa_pad_os = w_fpa_os + w_pad_os

    y_fov = h_fpa_os * y_ifov_os
    x_fov = w_fpa_os * x_ifov_os

    y_fov_pad = h_fpa_pad_os * y_ifov_os
    x_fov_pad = w_fpa_pad_os * x_ifov_os

    render_size_pair = _parse_render_size(ssp['sim'].get('render_size'))
    psf_h_sub = None
    psf_w_sub = None
    if render_size_pair is None:
        h_sub = h
        w_sub = w
        render_mode = 'full'
    elif ssp['sim']['mode'] == 'epsf':
        logger.warning(
            'sim.render_size is ignored for ePSF tiling; rendering full detector-space frames '
            'and using render_size only as the PSF-generation reference.'
        )
        psf_h_sub, psf_w_sub = render_size_pair
        h_sub = h
        w_sub = w
        render_mode = 'full'
    else:
        h_sub, w_sub = render_size_pair
        render_mode = 'piecewise'

    if psf_h_sub is None:
        psf_h_sub = h_sub
        psf_w_sub = w_sub
    psf_h_sub_pad_os = psf_h_sub * s_osf + h_pad_os
    psf_w_sub_pad_os = psf_w_sub * s_osf + w_pad_os
    epsf_uses_fft_fallback = (
        ssp['sim']['mode'] == 'epsf'
        and ssp['sim'].get('epsf', {}).get('fallback_to_fft_for_models', False)
    )
    psf_shape_h_os = h_fpa_pad_os if epsf_uses_fft_fallback else psf_h_sub_pad_os
    psf_shape_w_os = w_fpa_pad_os if epsf_uses_fft_fallback else psf_w_sub_pad_os
    psf_h_os, psf_w_os = _gen_psf_shape(ssp, psf_shape_h_os, psf_shape_w_os, s_osf)

    t_exposure = ssp['fpa']['time']['exposure']
    t_frame = ssp['fpa']['time']['gap'] + t_exposure

    num_frames = ssp['fpa']['num_frames']
    astrometrics['num_frames'] = num_frames

    zeropoint = ssp['fpa']['zeropoint']

    if 'flip_up_down' not in ssp['fpa']:
        ssp['fpa']['flip_up_down'] = False

    if 'flip_left_right' not in ssp['fpa']:
        ssp['fpa']['flip_left_right'] = False

    if 'detection' not in ssp['fpa']:
        ssp['fpa']['detection'] = {
            'snr_threshold': 0.0,
            'pixel_error': 0.0,
            'false_alarm_rate': 0.0,
            'max_false': 10,
        }
    else:
        ssp['fpa']['detection'].setdefault('snr_threshold', 0.0)
        ssp['fpa']['detection'].setdefault('pixel_error', 0.0)
        ssp['fpa']['detection'].setdefault('false_alarm_rate', 0.0)
        ssp['fpa']['detection'].setdefault('max_false', 10)

    star_mode = ssp['geometry']['stars']['mode']
    gcvs5_cfg = ssp['geometry']['stars'].get('gcvs5')
    gcvs5_catalog = None
    gcvs5_state = None
    gcvs5_enabled = False
    if star_mode == 'sstr7' and gcvs5_cfg and gcvs5_cfg.get('enabled', False):
        gcvs5_cfg = gcvs5.normalize_config(gcvs5_cfg)
        gcvs5_catalog = gcvs5.load_gcvs5_catalog(
            gcvs5_cfg['path'],
            gcvs5_cfg['mag_systems'],
        )
        gcvs5_enabled = True

    # TODO move defaults to a different file
    if 'velocity_units' in ssp['sim']:
        if ssp['sim']['velocity_units'] == 'arcsec':
            y_to_pix = y_ifov * 3600
            x_to_pix = x_ifov * 3600
    else:
        y_to_pix = 1.0
        x_to_pix = 1.0

    if 'star_render_mode' not in ssp['sim']:
        ssp['sim']['star_render_mode'] = 'transform'
    else:
        raw_star_render_mode = ssp['sim']['star_render_mode']
        ssp['sim']['star_render_mode'] = normalize_star_render_mode(raw_star_render_mode)
        if str(raw_star_render_mode).lower() == 'fft':
            logger.warning('sim.star_render_mode="fft" is deprecated; use "streak" for shared-streak star rendering.')

    if 'show_obs_boxes' not in ssp['sim']:
        ssp['sim']['show_obs_boxes'] = True

    if 'show_star_boxes' not in ssp['sim']:
        ssp['sim']['show_star_boxes'] = False

    if 'enable_shot_noise' not in ssp['sim']:
        ssp['sim']['enable_shot_noise'] = True

    if 'num_shot_noise_samples' not in ssp['sim']:
        ssp['sim']['num_shot_noise_samples'] = None

    if 'star_catalog_query_mode' not in ssp['sim']:
        ssp['sim']['star_catalog_query_mode'] = 'frame'

    if 'apply_star_wrap_around' not in ssp['sim']:
        ssp['sim']['apply_star_wrap_around'] = False

    if 'num_target_samples' not in ssp['sim']:
        ssp['sim']['num_target_samples'] = 3

    if 'calculate_snr' not in ssp['sim']:
        ssp['sim']['calculate_snr'] = True

    if 'save_jpeg' not in ssp['sim']:
        ssp['sim']['save_jpeg'] = True

    if 'fits_compression' not in ssp['sim']:
        ssp['sim']['fits_compression'] = 'none'

    if 'save_movie' not in ssp['sim']:
        ssp['sim']['save_movie'] = ssp['sim']['save_jpeg']

    if 'save_czml' not in ssp['sim']:
        ssp['sim']['save_czml'] = True

    if 'save_ground_truth' not in ssp['sim']:
        ssp['sim']['save_ground_truth'] = False

    if 'star_annotation_threshold' not in ssp['sim']:
        ssp['sim']['star_annotation_threshold'] = False

    if 'save_segmentation' not in ssp['sim']:
        ssp['sim']['save_segmentation'] = False

    if 'save_cloud_transmission' not in ssp['sim']:
        ssp['sim']['save_cloud_transmission'] = False

    if 'save_pickle' not in ssp['sim']:
        ssp['sim']['save_pickle'] = False

    if 'analytical_obs' not in ssp['sim']:
        ssp['sim']['analytical_obs'] = False

    if 'analytical_obs_frame' not in ssp['sim']:
        ssp['sim']['analytical_obs_frame'] = 'geocentric'

    if 'psf_sample_frequency' not in ssp['sim']:
        ssp['sim']['psf_sample_frequency'] = 'once'

    if 'enable_deflection' not in ssp['sim']:
        ssp['sim']['enable_deflection'] = False

    if 'enable_light_transit' not in ssp['sim']:
        ssp['sim']['enable_light_transit'] = True

    if 'enable_stellar_aberration' not in ssp['sim']:
        ssp['sim']['enable_stellar_aberration'] = True

    if 'enable_fov_filter' not in ssp['sim']:
        ssp['sim']['enable_fov_filter'] = False

    if 'fov_filter_radius' not in ssp['sim']:
        ssp['sim']['fov_filter_radius'] = None

    if star_mode == 'bins':
        star_dn = ssp['geometry']['stars']['mv']['density']
        star_pe = mv_to_pe(zeropoint, ssp['geometry']['stars']['mv']['bins']) * t_exposure
    elif star_mode == 'sstr7' or star_mode == 'csv':
        star_ra = ssp['geometry']['stars']['ra'] if 'ra' in ssp['geometry']['stars'] else 0
        star_dec = ssp['geometry']['stars']['dec'] if 'dec' in ssp['geometry']['stars'] else 0
        star_rot = ssp['geometry']['stars']['rotation'] if 'rotation' in ssp['geometry']['stars'] else 0
        star_path = ssp['geometry']['stars']['path']

    if ssp['geometry']['stars']['motion']['mode'] == 'affine':
        star_rot_rate = ssp['geometry']['stars']['motion']['rotation']
        star_tran_os = [ssp['geometry']['stars']['motion']['translation'][0],ssp['geometry']['stars']['motion']['translation'][1]]
        star_tran_os[0] = star_tran_os[0] / y_to_pix * s_osf
        star_tran_os[1] = star_tran_os[1] / x_to_pix * s_osf
    elif ssp['geometry']['stars']['motion']['mode'] == 'affine-polar':
        star_rot_rate = ssp['geometry']['stars']['motion']['rotation']
        star_vel_angle = ssp['geometry']['stars']['motion']['translation'][0] * math.pi / 180
        star_vel_mag = ssp['geometry']['stars']['motion']['translation'][1]
        star_tran_os = [star_vel_mag * math.sin(star_vel_angle), star_vel_mag * math.cos(star_vel_angle)]
        star_tran_os[0] = star_tran_os[0] / y_to_pix * s_osf
        star_tran_os[1] = star_tran_os[1] / x_to_pix * s_osf
    elif ssp['geometry']['stars']['motion']['mode'] == 'none':
        star_rot_rate = 0.0
        star_tran_os = [0.0, 0.0]

    # todo make this auto
    if 'pad' in ssp['geometry']['stars']:
        star_pad = ssp['geometry']['stars']['pad']
    else:
        star_pad = 1.2
    if distortion is not None:
        star_pad = max(star_pad, distortion.query_padding(ssp['sim']['padding']) / min(h, w) + 1)
    star_bounds = [[-star_pad * h_fpa_pad_os, (star_pad + 1) * h_fpa_pad_os], [-star_pad * w_fpa_pad_os, (star_pad + 1) * w_fpa_pad_os], [0, 0]]

    obs = ssp['geometry']['obs']['list']

    pixel_area_arcsec2 = y_ifov * 3600 * x_ifov * 3600
    background_components = background_components_from_config(
        ssp,
        zeropoint,
        pixel_area_arcsec2,
        t_exposure,
    )
    bg = background_components['background_pre_cloud_pe']

    dc = ssp['fpa']['dark_current'] * t_exposure
    rn = ssp['fpa']['noise']['read']
    en = ssp['fpa']['noise']['electronic']
    gain = ssp['fpa']['gain']
    bias = ssp['fpa']['bias']
    a2d_fwc = ssp['fpa']['a2d']['fwc']
    a2d_gain = ssp['fpa']['a2d']['gain']
    a2d_bias = ssp['fpa']['a2d']['bias']

    if 'dtype' in ssp['fpa']['a2d']:
        a2d_dtype = ssp['fpa']['a2d']['dtype']
    else:
        a2d_dtype = 'uint16'

    astrometrics['bias'] = a2d_bias

    pipeline_profiler = Profiler.from_sim(ssp['sim'], logger)

    epsf_cfg = ssp['sim'].get('epsf', {})
    epsf_phase_oversample = 1
    if ssp['sim']['mode'] == 'epsf' and point_rendering == 'phase_nearest':
        epsf_phase_oversample = resolve_phase_oversample(
            s_osf,
            epsf_cfg.get('phase_oversample'),
        )
        logger.debug(
            'ePSF phase_nearest phase_oversample set to {} (worst-case centroid quantization {:.4f} detector px).'.format(
                epsf_phase_oversample,
                phase_nearest_error_bound_px(s_osf, epsf_phase_oversample),
            )
        )
    epsf_batch_size_cap = epsf_cfg['batch_size'] if 'batch_size' in epsf_cfg else None
    epsf_batch_element_budget = epsf_cfg.get('batch_element_budget', EPSF_BATCH_ELEMENT_BUDGET_DEFAULT)
    epsf_crop_cfg = _normalize_epsf_crop_config(epsf_cfg) if ssp['sim']['mode'] == 'epsf' else {'mode': 'off'}
    epsf_lut_cache_param = _epsf_lut_cache_param(ssp, psf_h_os, psf_w_os, y_ifov, x_ifov, s_osf)

    def _tensor_mean_float(value):
        value = tf.cast(value, tf.float32)
        return float(tf.reduce_mean(value).numpy()) if hasattr(value, 'numpy') else float(np.mean(value))

    def _epsf_crop_config_for_frame(frame_bg_tf):
        if epsf_crop_cfg.get('mode') == 'off':
            return None

        crop_frame_cfg = copy.deepcopy(epsf_crop_cfg)
        if crop_frame_cfg['mode'] == 'manual':
            crop_frame_cfg['threshold_pe'] = float(mv_to_pe(zeropoint, crop_frame_cfg['threshold_mv']) * t_exposure)
        elif crop_frame_cfg['mode'] == 'auto':
            bg_mean = _tensor_mean_float(frame_bg_tf)
            dc_mean = _tensor_mean_float(dc_tf)
            crop_frame_cfg['sigma_pix'] = math.sqrt(max(0.0, rn * rn + en * en + bg_mean + dc_mean))
        return crop_frame_cfg

    def _finalize_epsf_metadata(epsf_metadata):
        if not epsf_metadata:
            return None

        for tier in epsf_metadata.get('tiers', []):
            flux_max_pe = tier.get('flux_max_pe')
            if flux_max_pe is None:
                tier['flux_max_mv'] = None
            else:
                tier['flux_max_mv'] = float(pe_to_mv(zeropoint, flux_max_pe / t_exposure))

        return {
            'crop': epsf_metadata,
        }

    def _load_epsf_lut_for_mode():
        if ssp['sim']['mode'] != 'epsf':
            return None
        return _load_epsf_lut_cache(epsf_lut_cache_param)

    def _build_epsf_lut_for_mode(psf, use_cache=True, cached_lut=None):
        if ssp['sim']['mode'] != 'epsf':
            return None
        if 'kernel_size' not in epsf_cfg:
            raise ValueError('sim.epsf.kernel_size is required when sim.mode is "epsf"')
        if cached_lut is not None:
            return cached_lut
        if use_cache:
            epsf_lut_cached = _load_epsf_lut_for_mode()
            if epsf_lut_cached is not None:
                return epsf_lut_cached
        epsf_lut_built = build_epsf_lut(
            psf,
            s_osf,
            epsf_cfg['kernel_size'],
            normalize=epsf_cfg.get('normalize', False),
            dtype=tf.float32,
            phase_oversample=epsf_phase_oversample,
        )
        if use_cache:
            _save_epsf_lut_cache(epsf_lut_cache_param, epsf_lut_built)
        return epsf_lut_built

    def _can_use_cached_epsf_lut_without_psf():
        return (
            ssp['sim']['mode'] == 'epsf'
            and not pydash.objects.has(ssp, 'augment.fpa.psf')
            and not epsf_cfg.get('fallback_to_fft_for_models', False)
        )

    def _gen_psf_and_epsf_lut():
        epsf_lut_cached = _load_epsf_lut_for_mode()
        if epsf_lut_cached is not None and _can_use_cached_epsf_lut_without_psf():
            return None, epsf_lut_cached
        psf = _gen_psf(ssp, psf_h_os, psf_w_os, y_ifov, x_ifov, s_osf)
        return psf, _build_epsf_lut_for_mode(psf, cached_lut=epsf_lut_cached)

    # gen psf
    psf_os = None
    epsf_lut = None
    if ssp['sim']['psf_sample_frequency'] == 'once':
        psf_profiler = pipeline_profiler.child('PSF generation (once)')
        with psf_profiler.time('total'):
            psf_os, epsf_lut = _gen_psf_and_epsf_lut()
        psf_profiler.log(order_times=['total'])

    set_number = 0
    while num_sets <= 0 or set_number < num_sets:
        set_number = set_number + 1

        # time
        if 'time' in ssp['geometry']:
            tt = ssp['geometry']['time']
        else:
            tt = [2020, 1, 1, 0, 0, 0.0]

        ts_collect_start = time.utc_from_list(tt)
        ts_frame_end = time.utc_from_list(tt, t_exposure)
        ts_collect_end = time.utc_from_list(tt, t_frame * num_frames)
        track_apparent = True

        # site
        site_mode = None
        if 'site' in ssp['geometry']:

            # note: stars will track horizontally where zenith is pointed up. focal plane rotation is simulated with the `rotation` variable
            star_rot = ssp['geometry']['site']['gimbal']['rotation']
            track_mode = ssp['geometry']['site']['track']['mode']
            astrometrics['track_mode'] = _parse_track_mode(track_mode, 0, num_frames)

            if 'tle' in ssp['geometry']['site']:
                observer = create_sgp4(ssp['geometry']['site']['tle'][0], ssp['geometry']['site']['tle'][1])
                site_mode = 'space'
            elif 'tle1' in ssp['geometry']['site']:
                observer = create_sgp4(ssp['geometry']['site']['tle1'], ssp['geometry']['site']['tle2'])
                site_mode = 'space'
            elif 'positions' in ssp['geometry']['site']:
                site_epoch = time.utc_from_list_or_scalar(ssp['geometry']['site']['epoch'], default_t=tt)
                observer = create_ephemeris_object(ssp['geometry']['site']['positions'], ssp['geometry']['site']['velocities'], ssp['geometry']['site']['seconds_from_epoch'], site_epoch)
                site_mode = 'space'
            elif 'position' in ssp['geometry']['site']:
                site_epoch = time.utc_from_list_or_scalar(ssp['geometry']['site']['epoch'], default_t=tt)
                observer = create_twobody(np.array(ssp['geometry']['site']['position']) * u.km, np.array(ssp['geometry']['site']['velocity']) * u.km / u.s, site_epoch)
                site_mode = 'space'
            else:
                lat = ssp['geometry']['site']['lat']
                lon = ssp['geometry']['site']['lon']
                astrometrics['lat'] = float(_ltude(lat, 'latitude', 'N', 'S')) if isinstance(lat, str) else float(lat)
                astrometrics['lon'] = float(_ltude(lon, 'longitude', 'E', 'W')) if isinstance(lon, str) else float(lon)
                astrometrics['alt'] = float(ssp['geometry']['site'].get('alt', 0))
                observer = create_topocentric(astrometrics['lat'], astrometrics['lon'], astrometrics['alt'])
                site_mode = 'ground'

            if track_mode == 'radec':
                track = None
            elif 'tle' in ssp['geometry']['site']['track']:
                track = create_sgp4(ssp['geometry']['site']['track']['tle'][0], ssp['geometry']['site']['track']['tle'][1])
            elif 'tle1' in ssp['geometry']['site']['track']:
                track = create_sgp4(ssp['geometry']['site']['track']['tle1'], ssp['geometry']['site']['track']['tle2'])
            elif 'epoch' in ssp['geometry']['site']['track']:
                track_epoch = time.utc_from_list_or_scalar(ssp['geometry']['site']['track']['epoch'])
                track = create_twobody(np.array(ssp['geometry']['site']['track']['position']) * u.km, np.array(ssp['geometry']['site']['track']['velocity']) * u.km / u.s, track_epoch)
            else:
                track = None

            astrometrics['object'] = pydash.objects.get(ssp, 'geometry.site.track.name', '')
            track_az = pydash.objects.get(ssp, 'geometry.site.track.az', 0)
            track_el = pydash.objects.get(ssp, 'geometry.site.track.el', 0)
            track_ra = pydash.objects.get(ssp, 'geometry.site.track.ra', None)
            track_dec = pydash.objects.get(ssp, 'geometry.site.track.dec', None)
            track_apparent = pydash.objects.get(ssp, 'geometry.site.track.track_apparent', True)

            if type(track_az) is not list:
                track_az = [track_az, track_az]

            if type(track_el) is not list:
                track_el = [track_el, track_el]

            # deprecated
            if 'time' in ssp['geometry']['site']:
                logger.warning('geometry.site.time is deprecated. Use geometry.time instead.')
                tt = ssp['geometry']['site']['time']
                ts_collect_start = time.utc_from_list(tt)
                ts_frame_end = time.utc_from_list(tt, t_exposure)
                ts_collect_end = time.utc_from_list(tt, t_frame * num_frames)

            star_ra, star_dec, star_tran_os, star_rot_rate = _calculate_star_position_and_motion(
                ssp,
                astrometrics,
                ts_collect_start,
                ts_collect_end,
                ts_collect_start,
                ts_frame_end,
                t_exposure,
                h_fpa_pad_os,
                w_fpa_pad_os,
                y_fov_pad,
                x_fov_pad,
                y_fov,
                x_fov,
                y_ifov,
                x_ifov,
                observer,
                track,
                star_rot,
                astrometrics['track_mode'],
                track_az,
                track_el,
                track_apparent=track_apparent,
                track_ra=track_ra,
                track_dec=track_dec,
            )
        else:
            observer = None
            track = None
            star_rot = ssp['geometry']['stars'].get('rotation', 0.)
            track_mode = None
            track_az = None
            track_el = None
            track_ra = None
            track_dec = None
            ssp['sim']['star_catalog_query_mode'] = 'at_start'

        if ssp['sim']['temporal_osf'] == 'auto':
            if star_mode != 'none':
                t_osf = _auto_temporal_osf_for_star_motion(
                    h_fpa_pad_os,
                    w_fpa_pad_os,
                    t_exposure,
                    star_rot_rate,
                    star_tran_os,
                    s_osf,
                    sim_mode=ssp['sim']['mode'],
                    fallback_to_fft_for_models=epsf_uses_fft_fallback,
                )
                logger.debug('Auto temporal oversample factor set to {}.'.format(t_osf.numpy()))
            else:
                t_osf = 1

        # gen stars
        if star_mode == 'bins':
            r_stars_os, c_stars_os, pe_stars_os = gen_random_points(h_fpa_pad_os, w_fpa_pad_os, y_fov_pad, x_fov_pad, star_pe, star_dn, pad_mult=star_pad)
            ra_stars = np.array(range(len(r_stars_os)))
            dec_stars = np.zeros(len(r_stars_os))
            m_stars_os = pe_to_mv(zeropoint, pe_stars_os / t_exposure)
        else:
            r_stars_os, c_stars_os, m_stars_os = [], [], []
            pe_stars_os = []
            ra_stars = np.zeros(0)
            dec_stars = np.zeros(0)
        m_stars_os_base = None
        variable_stars = None
        star_catalog = None
        synthetic_star_catalog = None
        if star_mode == 'bins' and distortion is not None and distortion.image_plane == 'ideal':
            synthetic_star_catalog = tuple(np.asarray(a).copy() for a in (
                r_stars_os, c_stars_os, pe_stars_os, m_stars_os, ra_stars, dec_stars))

        # gen psf
        if ssp['sim']['psf_sample_frequency'] == 'collect':
            psf_profiler = pipeline_profiler.child('PSF generation (collect)')
            with psf_profiler.time('total'):
                psf_os, epsf_lut = _gen_psf_and_epsf_lut()
            psf_profiler.log(order_times=['total'])

        if pydash.objects.has(ssp, 'augment.background.stray'):
            bg = ssp['augment']['background']['stray'](bg)
            bg = tf.cast(bg, tf.float32)
            bg = tf.where(tf.math.is_nan(bg), tf.zeros_like(bg), bg)
            background_components = apply_background_stray_augmentation(background_components, bg)

        logger.debug('Exposure time {}.'.format(t_exposure))
        logger.debug('Background pe/pix {}.'.format(np.mean(bg)))
        logger.debug('Finished initializing variables in {} sec.'.format(toc('init')))

        star_uid_map = {}
        obs_cache = [None] * len(obs)
        batch_cache = {}
        gain_tf = tf.cast(gain, tf.float32)
        background_component_tfs = {
            key: tf.cast(value, tf.float32)
            for key, value in background_components.items()
            if key.endswith('_pe')
        }
        background_component_active = background_components['active']
        dc_tf = tf.cast(dc, tf.float32)
        bias_tf = tf.cast(bias, tf.float32)
        _rn = tf.cast(rn, tf.float32)
        _en = tf.cast(en, tf.float32)
        rn_tf = tf.math.sqrt(_rn * _rn + _en * _en)
        cloud_motion = None
        cloud_source_field = None
        cloud_has_brightness = False
        if ssp.get('clouds'):
            cloud_layer_configs = cloud_layers_from_config(ssp)
            cloud_geometry = cloud_geometry_from_config(ssp)
            cloud_motion = _plan_cloud_motion(
                ssp,
                num_frames,
                t_frame,
                t_exposure,
                tt,
                ts_collect_start,
                ts_collect_end,
                s_osf,
                star_tran_os,
                track_mode,
                observer,
                track,
                star_rot,
                track_az,
                track_el,
                track_apparent,
                track_ra,
                track_dec,
                h_fpa_pad_os,
                w_fpa_pad_os,
                y_fov_pad,
                x_fov_pad,
                y_fov,
                x_fov,
                y_ifov,
                x_ifov,
                cloud_layer_configs=cloud_layer_configs,
                cloud_geometry=cloud_geometry,
            )
            cloud_source_field = cloud_field_from_config(
                ssp,
                y_pad_px=cloud_motion['pad_px'][0],
                x_pad_px=cloud_motion['pad_px'][1],
                y_pad_after_px=cloud_motion['pad_after_px'][0],
                x_pad_after_px=cloud_motion['pad_after_px'][1],
                layer_configs=cloud_layer_configs,
            )
            if cloud_source_field is not None:
                cloud_has_brightness = any(layer.config.brightness is not None for layer in cloud_source_field.layers)

        misc_param = None
        misc_tf_static = None
        input_dir = ssp.get('_input_dir', './')
        if misc_param_cfg is not None:
            if isinstance(misc_param_cfg, (dict, list)):
                misc_param = misc_param_cfg
            else:
                misc_tf_static = tf.cast(misc_param_cfg, tf.float32)
        elif 'fpa' in ssp and 'noise' in ssp['fpa']:
            misc_static = ssp['fpa']['noise'].get('misc')
            if misc_static is not None:
                misc_tf_static = tf.cast(misc_static, tf.float32)

        # gen frame and yield
        for frame_num in range(num_frames):
            frame_profiler = pipeline_profiler.child('Frame {} profile'.format(frame_num + 1))
            frame_total = frame_profiler.start('total')
            frame_time_order = [
                'psf',
                'objects',
                'track',
                'star_query',
                'star_wrap',
                'render',
                'noise',
                'a2d',
                'segmentation',
                'crop',
                'analytical',
                'total',
            ]
            tic('gen_frame', frame_num)
            logger.debug('Generating frame {} of {}.'.format(frame_num + 1, num_frames))
            astrometrics['frame_num'] = frame_num + 1
            astrometrics['track_mode'] = _parse_track_mode(track_mode, frame_num, num_frames)

            if ssp['sim']['psf_sample_frequency'] == 'frame':
                with frame_profiler.time('psf'):
                    psf_os, epsf_lut = _gen_psf_and_epsf_lut()

            t_start = frame_num * t_frame
            t_end = t_start + t_exposure
            ts_start = time.utc_from_list(tt, t_start)
            ts_end = time.utc_from_list(tt, t_end)
            ts_mid = time.mid(ts_start, ts_end)
            exposure_start_utc = time.to_astropy(ts_start)
            exposure_end_utc = time.to_astropy(ts_end)
            exposure_start_utc.precision = exposure_end_utc.precision = 6
            astrometrics['exposure_start'] = exposure_start_utc.to_value('fits', subfmt='date_hms')
            astrometrics['exposure_end'] = exposure_end_utc.to_value('fits', subfmt='date_hms')
            t_jd = float(time.to_astropy(ts_mid).jd)
            t_start_star = t_start
            t_end_star = t_end
            t_frame_track_start = _parse_start_track_time(track_mode, frame_num, num_frames, ts_collect_start, ts_start)

            # sensor position and velocity
            if site_mode == 'space':
                ts_mid = time.mid(ts_start, ts_end)
                eci_sv = (observer - load_earth()).at(ts_mid)
                pos = eci_sv.position.km
                vel = eci_sv.velocity.km_per_s
                astrometrics['x'] = float(pos[0])
                astrometrics['y'] = float(pos[1])
                astrometrics['z'] = float(pos[2])
                astrometrics['vx'] = float(vel[0])
                astrometrics['vy'] = float(vel[1])
                astrometrics['vz'] = float(vel[2])

            # calculate object pixels
            with frame_profiler.time('objects'):
                r_obs_os, c_obs_os, pe_obs_os, obs_os_pix, obs_model = _gen_objects(ssp, render_mode,
                                                                                    obs, obs_cache, batch_cache,
                                                                                    t_frame_track_start, ts_collect_end, t_start, t_end, tt,
                                                                                    observer, track, track_az, track_el,
                                                                                    track_ra, track_dec,
                                                                                    zeropoint, s_osf,
                                                                                    h_fpa_os, w_fpa_os,
                                                                                    h_pad_os, w_pad_os,
                                                                                    h_pad_os_div2, w_pad_os_div2,
                                                                                    h_fpa_pad_os, w_fpa_pad_os,
                                                                                    y_fov, x_fov,
                                                                                    y_to_pix, x_to_pix,
                                                                                    star_rot, astrometrics['track_mode'], track_apparent, distortion=distortion)
            logger.debug('Number of objects {}.'.format(len(obs_os_pix)))

            if track_mode is not None:
                with frame_profiler.time('track'):
                    star_ra, star_dec, star_tran_os, star_rot_rate = _calculate_star_position_and_motion(ssp, astrometrics,
                                                                                                         t_frame_track_start, ts_collect_end, ts_start, ts_end, t_exposure,
                                                                                                         h_fpa_pad_os, w_fpa_pad_os,
                                                                                                         y_fov_pad, x_fov_pad,
                                                                                                         y_fov, x_fov,
                                                                                                         y_ifov, x_ifov,
                                                                                                         observer, track, star_rot, astrometrics['track_mode'], track_az, track_el,
                                                                                                         track_apparent=track_apparent,
                                                                                                         track_ra=track_ra,
                                                                                                         track_dec=track_dec)

            astrometrics['background'] = copy.deepcopy(background_components['metadata'])
            frame_background_components = background_frame_components_from_config(
                ssp,
                zeropoint,
                pixel_area_arcsec2,
                t_exposure,
                observer,
                site_mode,
                astrometrics,
                ts_mid,
            )
            astrometrics['background'].update(frame_background_components['metadata'])
            frame_background_component_tfs = dict(background_component_tfs)
            frame_background_component_active = dict(background_component_active)
            for key, value in frame_background_components['components'].items():
                frame_background_component_tfs[key] = tf.cast(value, tf.float32)
            frame_background_component_active.update(frame_background_components['active'])
            frame_pre_cloud_component_keys = [
                key for key in frame_background_component_tfs
                if (
                    key.startswith('background_')
                    and key.endswith('_pe')
                    and key not in ('background_pre_cloud_pe', 'background_pe')
                )
            ]
            frame_pre_cloud_bg_tf = sum(
                [frame_background_component_tfs[key] for key in frame_pre_cloud_component_keys],
                tf.cast(0.0, tf.float32),
            )
            frame_background_component_tfs['background_pre_cloud_pe'] = frame_pre_cloud_bg_tf
            frame_epsf_crop_cfg = _epsf_crop_config_for_frame(frame_pre_cloud_bg_tf)

            # if image rendering is disabled, optionally generate analytical observations and return
            if ssp['sim']['mode'] == 'none':
                if ssp['sim'].get('analytical_obs', False):
                    if 'crop' in ssp['fpa']:
                        cp = ssp['fpa']['crop']
                        for opp in obs_os_pix:
                            opp['rr'] = opp['rr'] - cp['height_offset'] * s_osf
                            opp['cc'] = opp['cc'] - cp['width_offset'] * s_osf
                            opp['rrr'] = opp['rrr'] - cp['height_offset']
                            opp['rcc'] = opp['rcc'] - cp['width_offset']

                    bg_val = float(tf.reduce_mean(frame_pre_cloud_bg_tf).numpy()) if hasattr(frame_pre_cloud_bg_tf, 'numpy') else float(np.mean(frame_pre_cloud_bg_tf))
                    dc_val = float(tf.reduce_mean(dc_tf).numpy()) if hasattr(dc_tf, 'numpy') else float(np.mean(dc_tf))
                    rn_val = float(rn)
                    en_val = float(en)
                    obs_list = analytic_obs.generate(
                        ssp,
                        obs_os_pix,
                        astrometrics,
                        bg_val,
                        dc_val,
                        rn_val,
                        en_val,
                    )
                    analytical.save(output_dir, frame_num, obs_list)
                frame_profiler.stop('total', frame_total)
                frame_profiler.log(order_times=frame_time_order)
                if with_meta:
                    yield None, frame_num, astrometrics.copy(), obs_os_pix, None, None, None, None, None, None, obs_cache, None, None, None
                else:
                    yield None
                continue

            # refresh catalog stars
            if (star_mode == 'sstr7' or star_mode == 'csv') and (ssp['sim']['star_catalog_query_mode'] == 'frame' or frame_num == 0):
                with frame_profiler.time('star_query'):
                    if star_mode == 'sstr7':
                        query_duration = (t_exposure if ssp['sim']['star_catalog_query_mode'] == 'frame'
                                          else (num_frames - 1) * t_frame + t_exposure)
                        # note star_ra and star_dec are apparent positions which includes stellar aberration
                        r_stars_os, c_stars_os, m_stars_os, ra_stars, dec_stars = query_by_los(h_fpa_pad_os, w_fpa_pad_os, y_fov_pad, x_fov_pad, star_ra, star_dec, rot=star_rot, rootPath=star_path, pad_mult=star_pad, filter_ob=distortion is None, flipud=ssp['fpa']['flip_up_down'], fliplr=ssp['fpa']['flip_left_right'], sky_bounds=distortion.catalog_bounds(star_ra, star_dec, y_ifov, x_ifov, ssp['sim']['padding'], np.linalg.norm(star_tran_os) * query_duration / s_osf) if distortion is not None else None)
                    elif star_mode == 'csv':
                        r_stars_os, c_stars_os, m_stars_os, ra_stars, dec_stars = csvsc_query_by_los(h_fpa_pad_os, w_fpa_pad_os, y_fov_pad, x_fov_pad, star_ra, star_dec, rot=star_rot, rootPath=star_path, flipud=ssp['fpa']['flip_up_down'], fliplr=ssp['fpa']['flip_left_right'])

                    m_stars_os_base = np.asarray(m_stars_os, dtype=float)
                    if distortion is not None:
                        # Candidate selection and rendering use frame copies;
                        # stars outside this exposure may enter a later one.
                        star_catalog = tuple(np.asarray(a).copy() for a in (
                            r_stars_os, c_stars_os, m_stars_os_base, ra_stars, dec_stars))
                    if gcvs5_enabled and star_mode == 'sstr7':
                        gcvs5_state = gcvs5.prepare_gcvs5_state(
                            ra_stars,
                            dec_stars,
                            m_stars_os_base,
                            gcvs5_catalog,
                            gcvs5_cfg,
                        )
                    t_start_star = 0.0
                    t_end_star = t_exposure
                    if ssp['sim']['star_catalog_query_mode'] == 'frame':
                        ssp['sim']['apply_star_wrap_around'] = False

            if star_catalog is not None:
                r_stars_os, c_stars_os, m_stars_os_base, ra_stars, dec_stars = star_catalog
            if synthetic_star_catalog is not None:
                r_stars_os, c_stars_os, pe_stars_os, m_stars_os, ra_stars, dec_stars = synthetic_star_catalog
                variable_stars = None

            # wrap stars around
            if ssp['sim']['apply_star_wrap_around']:
                with frame_profiler.time('star_wrap'):
                    r_stars_os, c_stars_os, star_bounds = apply_wrap_around(h_fpa_pad_os, w_fpa_pad_os, r_stars_os, c_stars_os, t_start, t_end, star_rot_rate, star_tran_os, star_bounds)

            logger.debug('Number of stars {}.'.format(len(r_stars_os)))

            if star_mode in ('sstr7', 'csv'):
                if m_stars_os_base is None:
                    m_stars_os_base = np.asarray(m_stars_os, dtype=float)

                variable_stars = np.full(m_stars_os_base.shape, False, dtype=object)

                if gcvs5_enabled and star_mode == 'sstr7' and gcvs5_state is not None:
                    variable_stars = gcvs5.get_variable_flags(
                        m_stars_os_base,
                        gcvs5_catalog,
                        gcvs5_state,
                        gcvs5_cfg,
                    )
                    m_stars_os = gcvs5.apply_gcvs5_variability(
                        m_stars_os_base,
                        ra_stars,
                        dec_stars,
                        t_jd,
                        gcvs5_catalog,
                        gcvs5_state,
                        gcvs5_cfg,
                        frame_index=frame_num,
                    )
                else:
                    m_stars_os = m_stars_os_base

                pe_stars_os = mv_to_pe(zeropoint, m_stars_os) * t_exposure

            star_position_transform = None
            star_annotation_positions = None
            if distortion is not None:
                celestial_stars = star_mode in ('sstr7', 'csv')
                if celestial_stars or distortion.image_plane == 'ideal':
                    mask = distortion.star_candidates(
                        r_stars_os, c_stars_os, s_osf, h_pad_os_div2,
                        t_start_star, t_end_star, star_tran_os, star_rot_rate, celestial_stars)
                    r_stars_os, c_stars_os, pe_stars_os = [np.asarray(a)[mask] for a in (r_stars_os, c_stars_os, pe_stars_os)]
                    m_stars_os, ra_stars, dec_stars = [
                        np.asarray(a)[mask] for a in (m_stars_os, ra_stars, dec_stars)]
                    if variable_stars is not None:
                        variable_stars = np.asarray(variable_stars)[mask]
                if celestial_stars or distortion.image_plane == 'ideal':
                    t_osf, star_annotation_positions = distorted_star_motion(
                        distortion, r_stars_os, c_stars_os, s_osf, h_pad_os_div2,
                        float(t_start_star), float(t_end_star), star_rot_rate, star_tran_os,
                        int(t_osf), celestial_stars,
                        _positive_int_setting(ssp['sim'], 'max_track_samples', MAX_TRACK_SAMPLES))
                    star_position_transform = distortion.transform(s_osf, h_pad_os_div2, celestial_stars)
                wcs = distortion.sky_wcs(
                    float(star_ra) if celestial_stars or track_mode is not None else 0.,
                    float(star_dec) if celestial_stars or track_mode is not None else 0.,
                    y_ifov, x_ifov, star_rot, ssp['fpa'].get('crop'),
                    motion_time=float(t_start_star) if celestial_stars else 0.,
                    rotation=star_rot_rate, translation=np.asarray(star_tran_os) / s_osf,
                    osf=s_osf)
                # No-site catalogs are projected directly; the aberration
                # setting only changes catalog coordinates with a site.
                wcs.wcs.radesys = ('GAPPT' if track_mode is not None
                                   and ssp['sim']['enable_stellar_aberration'] else 'ICRS')
                header = dict(wcs.to_header(relax=True))
                header['WCSERR'] = distortion.metadata['wcs_export']['maximum_checked_error_px']
                header['WCSMJD'] = float(ts_start.tt - 2400000.5)
                header['WCSREF'] = 'Exposure start; WCSMJD uses TT'
                header['DATE-OBS'] = astrometrics['exposure_start']
                header['TIME-OBS'] = astrometrics['exposure_start'].split('T')[1]
                header['MJD-OBS'] = float(exposure_start_utc.mjd)
                astrometrics['wcs_header'] = header
                astrometrics['distortion'] = dict(
                    distortion.metadata, temporal_samples=int(t_osf),
                    wcs_convention=distortion.metadata['wcs_export']['convention'])

            t_start_star = tf.cast(t_start_star, tf.float32)
            t_end_star = tf.cast(t_end_star, tf.float32)
            r_stars_os = tf.cast(r_stars_os, tf.float32)
            c_stars_os = tf.cast(c_stars_os, tf.float32)
            pe_stars_os = tf.cast(pe_stars_os, tf.float32)

            r_obs_os = tf.cast(r_obs_os, tf.float32)
            c_obs_os = tf.cast(c_obs_os, tf.float32)
            pe_obs_os = tf.cast(pe_obs_os, tf.float32)

            # augment TODO abstract this
            if pydash.objects.has(ssp, 'augment.fpa.psf'):
                psf_os_curr = ssp['augment']['fpa']['psf'](psf_os)
                psf_os_curr = tf.cast(psf_os_curr, tf.float32)
                epsf_lut_curr = _build_epsf_lut_for_mode(psf_os_curr, use_cache=False)
            else:
                psf_os_curr = psf_os
                epsf_lut_curr = epsf_lut

            # helper function for image rendering and segmentation rendering
            def _render(r_obs_os, c_obs_os, pe_obs_os, r_stars_os, c_stars_os, pe_stars_os, render_separate, epsf_metadata=None):
                if ssp['sim']['mode'] == 'epsf':
                    return render_epsf(
                        h_fpa_os, w_fpa_os,
                        h_fpa_pad_os, w_fpa_pad_os,
                        h_pad_os_div2, w_pad_os_div2,
                        s_osf,
                        epsf_lut_curr,
                        r_obs_os, c_obs_os, pe_obs_os,
                        r_stars_os, c_stars_os, pe_stars_os,
                        t_start_star, t_end_star,
                        t_osf,
                        star_rot_rate,
                        star_tran_os,
                        render_separate=render_separate,
                        obs_model=obs_model,
                        star_render_mode=ssp['sim']['star_render_mode'],
                        point_rendering=point_rendering,
                        batch_size_cap=epsf_batch_size_cap,
                        batch_element_budget=epsf_batch_element_budget,
                        fallback_to_fft_for_models=epsf_cfg.get('fallback_to_fft_for_models', False),
                        psf_os=psf_os_curr,
                        psf_support_shape=(psf_h_os, psf_w_os),
                        epsf_crop=frame_epsf_crop_cfg,
                        epsf_metadata=epsf_metadata,
                        star_position_transform=star_position_transform,
                    )
                if render_mode == 'piecewise':
                    return render_piecewise(h, w, h_sub, w_sub, h_pad_os, w_pad_os, s_osf, psf_os_curr, r_obs_os, c_obs_os, pe_obs_os, r_stars_os, c_stars_os, pe_stars_os, t_start_star, t_end_star, t_osf, star_rot_rate, star_tran_os, render_separate=render_separate, star_render_mode=ssp['sim']['star_render_mode'], point_rendering=point_rendering)
                else:
                    return render_full(h_fpa_os, w_fpa_os, h_fpa_pad_os, w_fpa_pad_os, h_pad_os_div2, w_pad_os_div2, s_osf, psf_os_curr, r_obs_os, c_obs_os, pe_obs_os, r_stars_os, c_stars_os, pe_stars_os, t_start_star, t_end_star, t_osf, star_rot_rate, star_tran_os, render_separate=render_separate, obs_model=obs_model, star_render_mode=ssp['sim']['star_render_mode'], point_rendering=point_rendering, star_position_transform=star_position_transform)

            frame_cloud_field = None
            cloud_transmission_tf = None
            cloud_brightness_pe_tf = None
            cloud_brightness_component_tfs = {}
            frame_cloud_brightness_active = False
            if cloud_source_field is not None:
                cloud_frame_motion = cloud_motion['frames'][frame_num]
                frame_cloud_field = crop_cloud_field(
                    cloud_source_field,
                    cloud_frame_motion['total_offset_px'],
                    h,
                    w,
                    pad_px=cloud_motion['pad_px'],
                    layer_offsets_px=cloud_frame_motion.get('layer_total_offsets_px'),
                )
                frame_cloud_field.metadata['motion'].update(cloud_frame_motion)
                cloud_transmission_tf = tf.cast(frame_cloud_field.transmission, tf.float32)
                cloud_brightness_components_np = cloud_brightness_pe_from_field(
                    frame_cloud_field,
                    zeropoint,
                    t_exposure,
                    pixel_area_arcsec2,
                    source_components=_cloud_source_components(
                        frame_background_component_tfs,
                        astrometrics.get('background', {}),
                    ),
                    return_components=True,
                )
                cloud_brightness_pe_tf = tf.cast(
                    cloud_brightness_components_np['cloud_brightness_pe'],
                    tf.float32,
                )
                cloud_brightness_component_tfs = {
                    key: tf.cast(value, tf.float32)
                    for key, value in cloud_brightness_components_np.items()
                }
                frame_cloud_brightness_active = (
                    cloud_has_brightness
                    or np.any(cloud_brightness_components_np['cloud_source_brightness_pe'])
                )
                astrometrics['clouds'] = frame_cloud_field.metadata
                if ssp['sim'].get('save_cloud_transmission', False):
                    astrometrics['clouds']['cloud_transmission'] = {
                        'scale': 65535,
                        'dtype': 'uint16',
                        'clear_value': 65535,
                    }

            # Cloud extinction acts on the source light itself, so point
            # sources are attenuated before PSF convolution: each target
            # time-bin sample and each star is scaled by the transmission at
            # its position. Multiplying the convolved image instead would let
            # flux rendered behind a cloud edge leak into neighboring clear
            # pixels (and vice versa) through the PSF tails.
            pe_obs_os_render = pe_obs_os
            pe_stars_os_render = pe_stars_os
            if cloud_transmission_tf is not None:
                cloud_transmission_np = np.asarray(frame_cloud_field.transmission, dtype=np.float32)
                if int(tf.size(pe_obs_os)) > 0:
                    obs_transmission = _sample_bilinear_clamped_many(
                        cloud_transmission_np,
                        oversampled_to_detector(np.asarray(r_obs_os, dtype=np.float64), s_osf),
                        oversampled_to_detector(np.asarray(c_obs_os, dtype=np.float64), s_osf),
                    )
                    pe_obs_os_render = pe_obs_os * tf.cast(obs_transmission, tf.float32)
                if int(tf.size(pe_stars_os)) > 0:
                    # sample at the mid-exposure position, matching the star
                    # annotation sampling in satsim.io.satnet
                    r_stars_mid, c_stars_mid = rotate_and_translate(
                        h_fpa_pad_os - 1.0,
                        w_fpa_pad_os - 1.0,
                        r_stars_os,
                        c_stars_os,
                        (t_start_star + t_end_star) * 0.5,
                        star_rot_rate,
                        star_tran_os,
                    )
                    if star_position_transform is not None:
                        r_stars_mid, c_stars_mid = star_position_transform(r_stars_mid, c_stars_mid)
                    star_transmission = _sample_bilinear_clamped_many(
                        cloud_transmission_np,
                        oversampled_to_detector(np.asarray(r_stars_mid, dtype=np.float64) - h_pad_os_div2, s_osf),
                        oversampled_to_detector(np.asarray(c_stars_mid, dtype=np.float64) - w_pad_os_div2, s_osf),
                    )
                    pe_stars_os_render = pe_stars_os * tf.cast(star_transmission, tf.float32)
                if obs_model is not None and len(obs_model) > 0:
                    # extended-model sources are attenuated pixelwise in the
                    # pre-convolution oversampled frame
                    row_idx = np.clip(
                        (np.arange(h_fpa_pad_os) - h_pad_os_div2) // s_osf,
                        0, cloud_transmission_np.shape[0] - 1)
                    col_idx = np.clip(
                        (np.arange(w_fpa_pad_os) - w_pad_os_div2) // s_osf,
                        0, cloud_transmission_np.shape[1] - 1)
                    cloud_transmission_pad_os_tf = tf.constant(
                        cloud_transmission_np[np.ix_(row_idx, col_idx)], tf.float32)
                    obs_model = [om * cloud_transmission_pad_os_tf for om in obs_model]

            # render
            epsf_render_metadata = {}
            with frame_profiler.time('render'):
                fpa_conv_star, fpa_conv_targ, fpa_os_w_targets, fpa_conv_os, fpa_conv_crop = _render(r_obs_os, c_obs_os, pe_obs_os_render, r_stars_os, c_stars_os, pe_stars_os_render, ssp['sim']['calculate_snr'], epsf_metadata=epsf_render_metadata)

            if epsf_render_metadata:
                epsf_render_metadata['noise_fraction'] = frame_epsf_crop_cfg.get('noise_fraction') if frame_epsf_crop_cfg else None
                epsf_render_metadata['threshold_mv'] = frame_epsf_crop_cfg.get('threshold_mv') if frame_epsf_crop_cfg else None
                epsf_render_metadata['threshold_pe'] = frame_epsf_crop_cfg.get('threshold_pe') if frame_epsf_crop_cfg else None
                astrometrics['epsf'] = _finalize_epsf_metadata(epsf_render_metadata)
                logger.debug('ePSF crop tiers: {}'.format(astrometrics['epsf']['crop']['tiers']))

            frame_bg_tf = frame_pre_cloud_bg_tf
            if cloud_transmission_tf is not None:
                frame_bg_tf = frame_pre_cloud_bg_tf * cloud_transmission_tf + cloud_brightness_pe_tf
                for key in frame_pre_cloud_component_keys:
                    frame_background_component_tfs[key] = frame_background_component_tfs[key] * cloud_transmission_tf
                if frame_cloud_brightness_active:
                    frame_background_component_tfs.update(cloud_brightness_component_tfs)
            frame_background_component_tfs['background_pe'] = frame_bg_tf

            # add noise
            with frame_profiler.time('noise'):
                fpa_conv = (fpa_conv_star + fpa_conv_targ + frame_bg_tf) * gain_tf + dc_tf
                if ssp['sim']['enable_shot_noise'] is True:
                    fpa_conv_noise = add_photon_noise(fpa_conv, ssp['sim']['num_shot_noise_samples'])
                else:
                    fpa_conv_noise = fpa_conv
                fpa, rn_gt = add_read_noise(fpa_conv_noise, rn, en)
                if misc_param is not None:
                    misc_val = _eval_misc_noise(ssp, misc_param, frame_num, input_dir)
                    if misc_val is not None:
                        fpa = fpa + tf.cast(misc_val, tf.float32)
                elif misc_tf_static is not None:
                    fpa = fpa + misc_tf_static

            # analog to digital
            with frame_profiler.time('a2d'):
                fpa_digital = analog_to_digital(fpa + bias_tf, a2d_gain, a2d_fwc, a2d_bias, dtype=a2d_dtype)

            # augment TODO abstract this
            if pydash.objects.has(ssp, 'augment.image'):
                if ssp['augment']['image']['post'] is None:
                    pass
                elif callable(ssp['augment']['image']['post']):
                    fpa_digital = ssp['augment']['image']['post'](fpa_digital)
                else:
                    fpa_digital = fpa_digital + ssp['augment']['image']['post']

            # save segmentation matadata
            segmentation = None
            seg_id_stars = None
            if ssp['sim']['save_segmentation']:
                with frame_profiler.time('segmentation'):
                    star_threshold = 50.0
                    if ssp['sim']['star_annotation_threshold'] is not False:
                        star_threshold = ssp['sim']['star_annotation_threshold']

                    if 'crop' in ssp['fpa']:
                        cp = ssp['fpa']['crop']
                        segmentation = {
                            'star_segmentation': np.zeros((cp['height'], cp['width']), dtype=np.uint16),
                            'object_segmentation': np.zeros((cp['height'], cp['width']), dtype=np.uint16)
                        }
                    else:
                        segmentation = {
                            'star_segmentation': np.zeros((h, w), dtype=np.uint16),
                            'object_segmentation': np.zeros((h, w), dtype=np.uint16)
                        }
                    seg_id_stars = np.zeros(len(r_stars_os))
                    min_dn = 1

                    # sort stars by brightness to ensure bright stars are rendered last
                    star_order = tf.argsort(pe_stars_os, direction='ASCENDING')
                    r_stars_os_sort = tf.gather(r_stars_os, star_order)
                    c_stars_os_sort = tf.gather(c_stars_os, star_order)
                    pe_stars_os_sort = tf.gather(pe_stars_os, star_order)
                    m_stars_os_sort = tf.gather(m_stars_os, star_order)
                    ra_stars_sort = tf.gather(ra_stars, star_order)
                    dec_stars_sort = tf.gather(dec_stars, star_order)

                    # for each bright star, create a segmentation mask
                    for i in range(len(ra_stars_sort)):
                        if m_stars_os_sort[i] < star_threshold:
                            fpa_segmentation, _, _, _, _ = _render([], [], [], [r_stars_os_sort[i]], [c_stars_os_sort[i]], [pe_stars_os_sort[i]], False)

                            if 'crop' in ssp['fpa']:
                                cp = ssp['fpa']['crop']
                                fpa_segmentation = crop(fpa_segmentation, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])

                            fpa_segmentation = analog_to_digital(fpa_segmentation, a2d_gain, a2d_fwc, 0, dtype=a2d_dtype)
                            fpa_segmentation = fpa_segmentation.numpy()
                            if np.max(fpa_segmentation.flatten()) > min_dn:
                                # need to assign a unique id to each star and keep track of it as they could pop in and out of the frame
                                star_uid = '{}, {}, {}'.format(ra_stars_sort[i], dec_stars_sort[i], m_stars_os_sort[i])
                                if star_uid in star_uid_map:
                                    star_id = star_uid_map[star_uid]
                                else:
                                    star_id = len(star_uid_map) + 1
                                    star_uid_map[star_uid] = star_id

                                segmentation['star_segmentation'][fpa_segmentation > min_dn] = star_id
                                seg_id_stars[star_order[i]] = star_id
                                logger.debug('Generated star segmentation {}, {} mv.'.format(star_id, m_stars_os_sort[i]))

                    # for each observation, create a segmentation mask
                    obs_os_pix_sorted = sorted(obs_os_pix, key=lambda k: k['pe'], reverse=False)
                    for ob in obs_os_pix_sorted:
                        render_mask = np.isfinite(ob['pp']) & (np.asarray(ob['pp']) != 0.0)
                        fpa_segmentation, _, _, _, _ = _render(
                            np.asarray(ob['rr'])[render_mask],
                            np.asarray(ob['cc'])[render_mask],
                            np.asarray(ob['pp'])[render_mask],
                            [], [], [], False,
                        )
                        if 'crop' in ssp['fpa']:
                            cp = ssp['fpa']['crop']
                            fpa_segmentation = crop(fpa_segmentation, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])

                        fpa_segmentation = analog_to_digital(fpa_segmentation, a2d_gain, a2d_fwc, 0, dtype=a2d_dtype)
                        fpa_segmentation = fpa_segmentation.numpy()
                        if np.max(fpa_segmentation.flatten()) > min_dn:
                            segmentation['object_segmentation'][fpa_segmentation > min_dn] = ob['id']
                            logger.debug('Generated object segmentation {}, {} mv.'.format(ob['id'], ob['mv']))

            snr_aperture_stars = None

            # cropped sensor
            crop_bg_tf = frame_bg_tf
            crop_dc_tf = dc_tf
            crop_rn_tf = rn_tf
            crop_background_component_tfs = dict(frame_background_component_tfs)
            crop_pre_cloud_bg_tf = frame_pre_cloud_bg_tf
            crop_cloud_transmission_tf = cloud_transmission_tf
            crop_h_fpa_os = h_fpa_os
            crop_w_fpa_os = w_fpa_os
            crop_gain_tf = gain_tf
            crop_bias_tf = bias_tf
            if 'crop' in ssp['fpa']:
                cp = ssp['fpa']['crop']

                # crop images
                with frame_profiler.time('crop'):
                    fpa_digital = crop(fpa_digital, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    fpa_conv_targ = crop(fpa_conv_targ, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    fpa_conv_star = crop(fpa_conv_star, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    if len(frame_bg_tf.shape) == 2:
                        crop_bg_tf = crop(frame_bg_tf, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    if len(frame_pre_cloud_bg_tf.shape) == 2:
                        crop_pre_cloud_bg_tf = crop(frame_pre_cloud_bg_tf, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    if cloud_transmission_tf is not None:
                        crop_cloud_transmission_tf = crop(cloud_transmission_tf, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    for key, value in frame_background_component_tfs.items():
                        if len(value.shape) == 2:
                            crop_background_component_tfs[key] = crop(value, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    if len(dc_tf.shape) == 2:
                        crop_dc_tf = crop(dc_tf, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    if len(rn_tf.shape) == 2:
                        crop_rn_tf = crop(rn_tf, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    fpa_conv_noise = crop(fpa_conv_noise, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    fpa_conv = crop(fpa_conv, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    rn_gt = crop(rn_gt, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    if len(gain_tf.shape) == 2:
                        crop_gain_tf = crop(gain_tf, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])
                    if len(bias_tf.shape) == 2:
                        crop_bias_tf = crop(bias_tf, cp['height_offset'], cp['width_offset'], cp['height'], cp['width'])

                if star_annotation_positions is not None:
                    star_annotation_positions[0] -= cp['height_offset'] * s_osf
                    star_annotation_positions[1] -= cp['width_offset'] * s_osf

                # update star positions
                r_stars_os = r_stars_os - cp['height_offset'] * s_osf
                c_stars_os = c_stars_os - cp['width_offset'] * s_osf
                crop_h_fpa_os = cp['height'] * s_osf
                crop_w_fpa_os = cp['width'] * s_osf

                # update target positions
                for opp in obs_os_pix:
                    opp['rr'] = opp['rr'] - cp['height_offset'] * s_osf
                    opp['cc'] = opp['cc'] - cp['width_offset'] * s_osf
                    opp['rrr'] = opp['rrr'] - cp['height_offset']
                    opp['rcc'] = opp['rcc'] - cp['width_offset']

            crop_cloud_transmission_np = None
            if crop_cloud_transmission_tf is not None:
                crop_cloud_transmission_np = crop_cloud_transmission_tf.numpy()
                _add_cloud_transmission_to_objects(obs_os_pix, crop_cloud_transmission_np)

            if frame_cloud_field is not None and (
                    ssp['sim']['save_segmentation'] or ssp['sim'].get('save_cloud_transmission', False)):
                if segmentation is None:
                    segmentation = OrderedDict()
                if ssp['sim']['save_segmentation']:
                    cloud_mask = frame_cloud_field.mask.astype(np.uint16)
                    if 'crop' in ssp['fpa']:
                        cp = ssp['fpa']['crop']
                        cloud_mask = cloud_mask[
                            cp['height_offset']:cp['height_offset'] + cp['height'],
                            cp['width_offset']:cp['width_offset'] + cp['width'],
                        ]
                    segmentation['cloud_segmentation'] = cloud_mask
                if ssp['sim'].get('save_cloud_transmission', False) and crop_cloud_transmission_np is not None:
                    transmission_scaled = np.round(
                        np.clip(crop_cloud_transmission_np, 0.0, 1.0) * 65535.0
                    ).astype(np.uint16)
                    segmentation['cloud_transmission'] = transmission_scaled

            has_photometry_segmentation = segmentation is not None and (
                segmentation.get('object_segmentation') is not None or
                segmentation.get('star_segmentation') is not None
            )
            if has_photometry_segmentation:
                def _to_numpy(value):
                    if hasattr(value, 'numpy'):
                        return value.numpy()
                    return np.asarray(value)

                signal_targ_np = _to_numpy(fpa_conv_targ)
                signal_star_np = _to_numpy(fpa_conv_star)
                bg_np = _to_numpy(crop_bg_tf)
                dc_np = _to_numpy(crop_dc_tf)
                rn_np = _to_numpy(crop_rn_tf)

                background_np = bg_np + dc_np

                if ssp['sim']['calculate_snr']:
                    targ_signal_np = signal_targ_np
                    star_signal_np = signal_star_np
                    targ_background_np = background_np + signal_star_np
                    star_background_np = background_np + signal_targ_np
                else:
                    combined_np = signal_star_np + signal_targ_np
                    targ_signal_np = combined_np
                    star_signal_np = combined_np
                    targ_background_np = background_np
                    star_background_np = background_np

                if ssp['sim']['num_shot_noise_samples'] is not None:
                    snr_scale = math.sqrt(ssp['sim']['num_shot_noise_samples'])
                else:
                    snr_scale = 1.0

                obj_segmentation = segmentation.get('object_segmentation')
                if obj_segmentation is not None:
                    for ob in obs_os_pix:
                        mask = obj_segmentation == ob['id']
                        snr_aperture = aperture_signal_to_noise_ratio(targ_signal_np, targ_background_np, rn_np, mask)
                        ob['snr_aperture'] = float(snr_aperture * snr_scale) if snr_aperture is not None else None

                star_segmentation = segmentation.get('star_segmentation')
                if star_segmentation is not None and seg_id_stars is not None:
                    snr_by_star_id = {}
                    for sid in np.unique(star_segmentation):
                        if sid <= 0:
                            continue
                        mask = star_segmentation == sid
                        snr_aperture = aperture_signal_to_noise_ratio(star_signal_np, star_background_np, rn_np, mask)
                        snr_by_star_id[int(sid)] = float(snr_aperture * snr_scale) if snr_aperture is not None else None
                    seg_ids = np.asarray(seg_id_stars, dtype=int)
                    snr_aperture_stars = [snr_by_star_id.get(int(sid)) if sid > 0 else None for sid in seg_ids]

            if ssp['sim']['star_annotation_threshold'] is not False:
                pes_stars_os = pe_stars_os / t_exposure
                if variable_stars is None:
                    variable_stars = np.full(np.asarray(m_stars_os).shape, False, dtype=object)
                star_os_pix = {
                    'h': crop_h_fpa_os,
                    'w': crop_w_fpa_os,
                    'h_pad': h_pad_os_div2,
                    'w_pad': w_pad_os_div2,
                    'rr': r_stars_os,
                    'cc': c_stars_os,
                    'pe': pes_stars_os,
                    'mv': m_stars_os if m_stars_os is not None else pe_to_mv(zeropoint, pes_stars_os),
                    'variable': variable_stars,
                    'ra': ra_stars,
                    'dec': dec_stars,
                    'seg_id': seg_id_stars,
                    'snr_aperture': snr_aperture_stars,
                    't_start': t_start_star,
                    't_end': t_end_star,
                    'rot': star_rot_rate,
                    'tran': star_tran_os,
                    'min_mv': ssp['sim']['star_annotation_threshold'] if isinstance(ssp['sim']['star_annotation_threshold'], numbers.Number) else 15
                }
                if star_annotation_positions is not None:
                    star_os_pix['annotation_positions'] = star_annotation_positions
                if crop_cloud_transmission_np is not None:
                    star_os_pix['cloud_transmission'] = crop_cloud_transmission_np
            else:
                star_os_pix = None

            if ssp['sim']['save_ground_truth']:
                ground_truth = OrderedDict()
                ground_truth['target_pe'] = fpa_conv_targ.numpy()
                ground_truth['star_pe'] = fpa_conv_star.numpy()
                ground_truth['background_pe'] = crop_bg_tf.numpy()
                if crop_cloud_transmission_tf is not None:
                    ground_truth['background_pre_cloud_pe'] = crop_pre_cloud_bg_tf.numpy()
                    ground_truth['cloud_transmission'] = crop_cloud_transmission_tf.numpy()
                for key in frame_pre_cloud_component_keys:
                    if frame_background_component_active.get(key, False):
                        ground_truth[key] = crop_background_component_tfs[key].numpy()
                if frame_cloud_brightness_active and 'cloud_brightness_pe' in crop_background_component_tfs:
                    ground_truth['cloud_brightness_pe'] = crop_background_component_tfs['cloud_brightness_pe'].numpy()
                    if 'cloud_config_brightness_pe' in crop_background_component_tfs:
                        ground_truth['cloud_config_brightness_pe'] = crop_background_component_tfs['cloud_config_brightness_pe'].numpy()
                    if 'cloud_source_brightness_pe' in crop_background_component_tfs:
                        ground_truth['cloud_source_brightness_pe'] = crop_background_component_tfs['cloud_source_brightness_pe'].numpy()
                ground_truth['dark_current_pe'] = crop_dc_tf.numpy()
                ground_truth['photon_noise_pe'] = (fpa_conv_noise - fpa_conv).numpy()
                ground_truth['read_noise_pe'] = rn_gt.numpy()
                ground_truth['gain'] = crop_gain_tf.numpy()
                ground_truth['bias_pe'] = crop_bias_tf.numpy()
            else:
                ground_truth = None

            if ssp['sim'].get('analytical_obs', False):
                with frame_profiler.time('analytical'):
                    bg_val = float(tf.reduce_mean(crop_bg_tf).numpy()) if hasattr(crop_bg_tf, 'numpy') else float(np.mean(crop_bg_tf))
                    dc_val = float(tf.reduce_mean(crop_dc_tf).numpy()) if hasattr(crop_dc_tf, 'numpy') else float(np.mean(crop_dc_tf))
                    rn_val = float(rn)
                    en_val = float(en)

                    obs_list = analytic_obs.generate(
                        ssp,
                        obs_os_pix,
                        astrometrics,
                        bg_val,
                        dc_val,
                        rn_val,
                        en_val,
                    )
                    analytical.save(output_dir, frame_num, obs_list)

            if output_debug:
                if fpa_os_w_targets is not None:
                    with open(os.path.join(dir_debug, 'fpa_os_{}.pickle'.format(frame_num)), 'wb') as picklefile:
                        pickle.dump(fpa_os_w_targets.numpy(), picklefile)
                if fpa_conv_os is not None:
                    with open(os.path.join(dir_debug, 'fpa_conv_os_{}.pickle'.format(frame_num)), 'wb') as picklefile:
                        pickle.dump(fpa_conv_os.numpy(), picklefile)
                if fpa_conv_crop is not None:
                    with open(os.path.join(dir_debug, 'fpa_conv_crop_{}.pickle'.format(frame_num)), 'wb') as picklefile:
                        pickle.dump(fpa_conv_crop.numpy(), picklefile)
                with open(os.path.join(dir_debug, 'fpa_conv_star_{}.pickle'.format(frame_num)), 'wb') as picklefile:
                    pickle.dump(fpa_conv_star.numpy(), picklefile)
                with open(os.path.join(dir_debug, 'fpa_conv_targ_{}.pickle'.format(frame_num)), 'wb') as picklefile:
                    pickle.dump(fpa_conv_targ.numpy(), picklefile)
                with open(os.path.join(dir_debug, 'fpa_conv_{}.pickle'.format(frame_num)), 'wb') as picklefile:
                    pickle.dump(fpa_conv.numpy(), picklefile)
                with open(os.path.join(dir_debug, 'fpa_conv_noise_{}.pickle'.format(frame_num)), 'wb') as picklefile:
                    pickle.dump(fpa_conv_noise.numpy(), picklefile)
                with open(os.path.join(dir_debug, 'fpa_{}.pickle'.format(frame_num)), 'wb') as picklefile:
                    pickle.dump(fpa.numpy(), picklefile)
                with open(os.path.join(dir_debug, 'fpa_digital_{}.pickle'.format(frame_num)), 'wb') as picklefile:
                    pickle.dump(fpa_digital.numpy(), picklefile)
                with open(os.path.join(dir_debug, 'stars_os_{}.pickle'.format(frame_num)), 'wb') as picklefile:
                    pickle.dump([r_stars_os.numpy(), c_stars_os.numpy(), pe_stars_os.numpy(), t_start_star, t_end_star, t_osf, star_rot_rate, star_tran_os], picklefile)

            frame_profiler.stop('total', frame_total)
            frame_profiler.log(order_times=frame_time_order)

            if with_meta:
                yield fpa_digital, frame_num, astrometrics.copy(), obs_os_pix, fpa_conv_star, fpa_conv_targ, crop_bg_tf, crop_dc_tf, crop_rn_tf, ssp['sim']['num_shot_noise_samples'], obs_cache, ground_truth, star_os_pix, segmentation
            else:
                yield fpa_digital


def _gen_psf(ssp, height, width, y_ifov, x_ifov, s_osf):
    """Generate the point spread function (PSF) for the focal plane array (FPA). """
    psf_os = None
    if ssp['sim']['mode'] != 'none':
        if not isinstance(ssp['fpa']['psf'], dict):  # loaded from config
            psf_os = ssp['fpa']['psf']
            psf_os = tf.cast(psf_os, tf.float32)
        elif ssp['fpa']['psf']['mode'] == 'gaussian':
            logger.debug('Generating {} PSF.'.format(ssp['fpa']['psf']['mode']))
            eod = ssp['fpa']['psf']['eod']
            sigma = eod_to_sigma(eod, s_osf)
            psf_os = gen_gaussian(height, width, sigma)
            save_cache(ssp['fpa']['psf'], psf_os)
        elif ssp['fpa']['psf']['mode'] == 'poppy':
            logger.debug('Generating {} PSF.'.format(ssp['fpa']['psf']['mode']))
            psf_config = _psf_config_for_generation(ssp, height, width, s_osf)
            psf_os = gen_from_poppy_configuration(height / s_osf, width / s_osf, y_ifov, x_ifov, s_osf, psf_config)
            save_cache(psf_config, psf_os)
            psf_os = tf.cast(psf_os, tf.float32)
        elif ssp['fpa']['psf']['mode'] == 'none':
            logger.debug('PSF disabled (mode=none).')
            psf_os = None

    return psf_os


def _psf_config_for_generation(ssp, height_os, width_os, s_osf):
    psf_config = ssp['fpa']['psf']
    if ssp['sim'].get('mode') != 'epsf' or not isinstance(psf_config, dict):
        return psf_config

    if psf_config.get('mode') != 'poppy':
        return psf_config

    psf_config = copy.deepcopy(psf_config)
    psf_config['size'] = [int(height_os // s_osf), int(width_os // s_osf)]
    return psf_config


def _gen_psf_shape(ssp, height, width, s_osf):
    """Return the oversampled PSF generation shape for the active render mode."""
    if ssp['sim'].get('mode') != 'epsf':
        return height, width

    epsf_cfg = ssp['sim'].get('epsf', {})
    if 'kernel_size' not in epsf_cfg:
        raise ValueError('sim.epsf.kernel_size is required when sim.mode is "epsf"')

    kernel_size = _validate_odd_detector_size(epsf_cfg['kernel_size'], 'sim.epsf.kernel_size')
    if epsf_cfg.get('fallback_to_fft_for_models', False):
        return height, width

    explicit_psf_size = 'psf_generation_size' in epsf_cfg
    if explicit_psf_size:
        psf_h = _validate_positive_detector_size(epsf_cfg['psf_generation_size'], 'sim.epsf.psf_generation_size')
        psf_w = psf_h
        if psf_h < kernel_size:
            raise ValueError('sim.epsf.psf_generation_size must be greater than or equal to sim.epsf.kernel_size')
    else:
        padding = int(epsf_cfg.get('psf_generation_padding', kernel_size // 2))
        if padding < 0:
            raise ValueError('sim.epsf.psf_generation_padding must be non-negative')
        psf_h = kernel_size + 2 * padding
        psf_w = psf_h

    psf_cfg = ssp.get('fpa', {}).get('psf')
    if isinstance(psf_cfg, dict) and 'size' in psf_cfg:
        psf_h = max(psf_h, int(psf_cfg['size'][0]))
        psf_w = max(psf_w, int(psf_cfg['size'][1]))

    if not explicit_psf_size:
        ref_h = int(height // s_osf)
        ref_w = int(width // s_osf)
        psf_h = _match_detector_parity(psf_h, ref_h)
        psf_w = _match_detector_parity(psf_w, ref_w)

    return psf_h * s_osf, psf_w * s_osf


def _normalize_epsf_crop_config(epsf_cfg):
    crop_cfg = copy.deepcopy(epsf_cfg.get('crop', {}))
    mode = str(crop_cfg.get('mode', 'auto')).lower()
    if mode not in ('off', 'manual', 'auto'):
        raise ValueError("sim.epsf.crop.mode must be 'off', 'manual', or 'auto'")

    allowed_keys = {'mode', 'noise_fraction', 'sizes', 'threshold_mv', 'kernel_size'}
    unknown = set(crop_cfg.keys()) - allowed_keys
    if unknown:
        raise ValueError('Unknown sim.epsf.crop field(s): {}'.format(', '.join(sorted(unknown))))

    result = {'mode': mode}
    if mode == 'off':
        return result

    if 'kernel_size' not in epsf_cfg:
        raise ValueError('sim.epsf.kernel_size is required when sim.mode is "epsf"')
    full_kernel_size = _validate_odd_detector_size(epsf_cfg['kernel_size'], 'sim.epsf.kernel_size')

    if mode == 'manual':
        mixed = {'noise_fraction', 'sizes'} & set(crop_cfg.keys())
        if mixed:
            raise ValueError('sim.epsf.crop manual mode cannot set auto field(s): {}'.format(', '.join(sorted(mixed))))
        if 'threshold_mv' not in crop_cfg:
            raise ValueError('sim.epsf.crop.threshold_mv is required when crop.mode is "manual"')
        if 'kernel_size' not in crop_cfg:
            raise ValueError('sim.epsf.crop.kernel_size is required when crop.mode is "manual"')

        result['threshold_mv'] = float(crop_cfg['threshold_mv'])
        result['kernel_size'] = _validate_epsf_crop_size(
            crop_cfg['kernel_size'],
            full_kernel_size,
            'sim.epsf.crop.kernel_size',
        )
        return result

    mixed = {'threshold_mv', 'kernel_size'} & set(crop_cfg.keys())
    if mixed:
        raise ValueError('sim.epsf.crop auto mode cannot set manual field(s): {}'.format(', '.join(sorted(mixed))))

    noise_fraction = float(crop_cfg.get('noise_fraction', 0.1))
    if noise_fraction <= 0:
        raise ValueError('sim.epsf.crop.noise_fraction must be positive')

    default_sizes = [5, 9, 17, 33]
    raw_sizes = crop_cfg.get('sizes', [size for size in default_sizes if size < full_kernel_size])
    result['noise_fraction'] = noise_fraction
    result['sizes'] = sorted(set(
        _validate_epsf_crop_size(size, full_kernel_size, 'sim.epsf.crop.sizes')
        for size in raw_sizes
    ))
    return result


def _epsf_lut_cache_param(ssp, height_os, width_os, y_ifov, x_ifov, s_osf):
    """Return a render-mode-specific cache key for a final detector ePSF LUT."""
    if ssp['sim'].get('mode') != 'epsf':
        return None

    epsf_cfg = ssp['sim'].get('epsf', {})
    psf_cfg = ssp.get('fpa', {}).get('psf')
    cache_path = epsf_cfg.get('$cache')
    if cache_path is None and isinstance(psf_cfg, dict):
        cache_path = psf_cfg.get('$cache')
    if cache_path is None or not isinstance(psf_cfg, dict):
        return None

    epsf_key = {}
    for key in ('kernel_size', 'normalize', 'psf_generation_padding', 'psf_generation_size'):
        if key in epsf_cfg:
            epsf_key[key] = epsf_cfg[key]
    point_rendering = str(ssp['sim'].get('point_rendering', 'bilinear')).lower()
    if point_rendering == 'phase_nearest':
        epsf_key['point_rendering'] = 'phase_nearest'
        epsf_key['phase_oversample'] = resolve_phase_oversample(
            s_osf,
            epsf_cfg.get('phase_oversample'),
        )
    else:
        epsf_key['point_rendering'] = 'standard'

    return {
        '$cache': cache_path,
        'cache_type': 'epsf_lut',
        # Older LUTs may contain registration or legacy CPU FFT errors. Rebuild
        # for every device: a CPU-generated table can also be loaded on a GPU.
        'cache_version': 3,
        'render_mode': 'epsf',
        's_osf': int(s_osf),
        'psf_generation_shape_os': [int(height_os), int(width_os)],
        'y_ifov': float(y_ifov),
        'x_ifov': float(x_ifov),
        'epsf': epsf_key,
        'psf': _psf_config_for_generation(ssp, height_os, width_os, s_osf),
    }


def _load_epsf_lut_cache(cache_param):
    if cache_param is None:
        return None

    value, from_cache = parse_cache(cache_param)
    if not from_cache:
        return None

    logger.debug('Loaded ePSF LUT cache.')
    return tf.cast(value, tf.float32)


def _save_epsf_lut_cache(cache_param, epsf_lut):
    if cache_param is None:
        return

    value = epsf_lut.numpy() if hasattr(epsf_lut, 'numpy') else epsf_lut
    save_cache(cache_param, value)


def _validate_odd_detector_size(value, name):
    value = int(value)
    if value <= 0 or value % 2 == 0:
        raise ValueError('{} must be a positive odd integer in detector pixels'.format(name))
    return value


def _validate_epsf_crop_size(value, full_kernel_size, name):
    size = _validate_odd_detector_size(value, name)
    if size >= int(full_kernel_size):
        raise ValueError('{} must be strictly less than sim.epsf.kernel_size'.format(name))
    return size


def _validate_positive_detector_size(value, name):
    value = int(value)
    if value <= 0:
        raise ValueError('{} must be a positive integer in detector pixels'.format(name))
    return value


def _parse_render_size(render_size):
    if render_size is None:
        return None

    if isinstance(render_size, str):
        if render_size.lower() == 'full':
            return None
        raise ValueError('sim.render_size must be "full" or [height, width]')

    if not isinstance(render_size, (list, tuple)) or len(render_size) != 2:
        raise ValueError('sim.render_size must be "full" or [height, width]')

    h_sub = int(render_size[0])
    w_sub = int(render_size[1])
    if h_sub <= 0 or w_sub <= 0:
        raise ValueError('sim.render_size tile dimensions must be positive')

    return h_sub, w_sub


def _match_detector_parity(size, reference_size):
    if size % 2 != reference_size % 2:
        return size + 1
    return size


def _auto_temporal_osf_for_star_motion(
        h_fpa_pad_os, w_fpa_pad_os, t_exposure, star_rot_rate, star_tran_os,
        s_osf, sim_mode='fftconv2p', fallback_to_fft_for_models=False):
    """Return the automatic temporal oversampling factor for star rendering.

    Native ePSF stars use the detector-pixel trail length for either
    ``star_render_mode``. FFT modes, and ePSF with
    ``fallback_to_fft_for_models``, keep the finer oversampled-pixel rule.
    """
    rrr, ccc = rotate_and_translate(
        h_fpa_pad_os,
        w_fpa_pad_os,
        [0, h_fpa_pad_os],
        [0, w_fpa_pad_os],
        t_exposure,
        star_rot_rate,
        star_tran_os,
    )
    rrr -= [0, h_fpa_pad_os]
    ccc -= [0, w_fpa_pad_os]
    trail_os = tf.reduce_max(tf.sqrt(rrr * rrr + ccc * ccc))

    if sim_mode == 'epsf' and not fallback_to_fft_for_models:
        t_osf = tf.cast(tf.math.ceil(trail_os / tf.cast(s_osf, tf.float32)) + 1, tf.int32)
    else:
        # Preserve the legacy FFT oversampled-pixel rule.
        t_osf = tf.cast(trail_os + 1, tf.int32)
    return tf.maximum(t_osf, tf.constant(1, tf.int32))


def _offset_seed_tree(value, offset):
    if offset == 0:
        return value

    if isinstance(value, dict):
        for key, item in value.items():
            if key == 'seed' and isinstance(item, numbers.Real) and not isinstance(item, bool):
                value[key] = item + offset
            else:
                _offset_seed_tree(item, offset)
    elif isinstance(value, list):
        for item in value:
            _offset_seed_tree(item, offset)

    return value


def _eval_misc_noise(ssp, misc_param, frame_num, input_dir='.'):
    if misc_param is None:
        return None

    misc_container = {'misc': copy.deepcopy(misc_param)}
    _ref(misc_container, ssp)

    _offset_seed_tree(misc_container['misc'], frame_num)

    misc_container = _transform(misc_container, input_dir, run_generator=True, eval_python=False, run_compound=True)
    misc_container = _transform(misc_container, input_dir, run_generator=False, eval_python=False, run_compound=True)

    return misc_container['misc']


def _extract_tle_lines(obs_entry):
    if 'tle' in obs_entry:
        return obs_entry['tle'][0], obs_entry['tle'][1]
    return obs_entry['tle1'], obs_entry['tle2']


def _refresh_tle_cache(obs_entry, obs_cache, index):
    tle1, tle2 = _extract_tle_lines(obs_entry)
    satrec = create_satrec(tle1, tle2)
    target = create_sgp4_from_satrec(satrec, obs_entry.get('name'))
    obs_cache[index] = [target, satrec]
    if 'id' not in obs_entry:
        obs_entry['id'] = tle1[2:7]
    return satrec


def _get_or_create_tle_satrec(obs_entry, obs_cache, updated_flags, index):
    if obs_cache[index] is None or updated_flags[index]:
        updated_flags[index] = False
        return _refresh_tle_cache(obs_entry, obs_cache, index)

    if len(obs_cache[index]) > 1 and obs_cache[index][1] is not None:
        return obs_cache[index][1]

    return _refresh_tle_cache(obs_entry, obs_cache, index)


def _load_sgp4_batch_cache(batch_cache, obs_len):
    if not batch_cache:
        return None
    if batch_cache.get('obs_len') != obs_len:
        return None

    tle_indices = batch_cache.get('tle_indices', [])
    sat_array = batch_cache.get('sat_array')
    if not tle_indices or sat_array is None:
        return None
    try:
        if len(tle_indices) != len(sat_array):
            return None
    except TypeError:
        return None

    return tle_indices, sat_array


def _build_sgp4_batch(obs, obs_cache, active_flags, updated_flags):
    tle_indices = []
    tle_satrecs = []
    for i, o in enumerate(obs):
        if not active_flags[i] or o['mode'] != 'tle':
            continue
        satrec = _get_or_create_tle_satrec(o, obs_cache, updated_flags, i)
        if satrec is not None:
            tle_indices.append(i)
            tle_satrecs.append(satrec)

    sat_array = SatrecArray(tle_satrecs) if tle_satrecs else None
    return tle_indices, sat_array


def _batch_sgp4_fov_filter(obs, obs_cache, active_flags, updated_flags, has_events, batch_cache,
                           ts_mid, observer, ra_c, dec_c, fov_half_diag_pad_cos):
    cached = None
    if batch_cache is not None and not has_events:
        cached = _load_sgp4_batch_cache(batch_cache, len(obs))

    if cached is not None:
        tle_indices, sat_array = cached
    else:
        tle_indices, sat_array = _build_sgp4_batch(obs, obs_cache, active_flags, updated_flags)
        if batch_cache is not None and not has_events and sat_array is not None:
            batch_cache.clear()
            batch_cache.update({
                'obs_len': len(obs),
                'tle_indices': tle_indices,
                'sat_array': sat_array,
            })

    if not tle_indices or sat_array is None:
        return None, 0

    try:
        sat_positions, sat_errors = batch_sgp4_position_gcrs_km(sat_array, ts_mid)
        observer_pos = (observer - load_earth()).at(ts_mid).position.km
        los_to_targets = sat_positions - observer_pos
        norms = np.linalg.norm(los_to_targets, axis=1)
        los_unit = np.zeros_like(los_to_targets)
        valid = norms > 0
        los_unit[valid] = (los_to_targets[valid].T / norms[valid]).T

        los_center = np.array(radec_to_eci(ra_c, dec_c, 1.0))
        cos_angles = np.einsum('ij,j->i', los_unit, los_center)
        cos_angles = np.clip(cos_angles, -1.0, 1.0)

        if sat_errors is not None:
            cos_angles = np.where(sat_errors != 0, -1.0, cos_angles)

        visible_tle_set = {
            idx for idx, cos in zip(tle_indices, cos_angles)
            if cos >= fov_half_diag_pad_cos
        }
        return visible_tle_set, len(visible_tle_set)
    except Exception:
        logger.exception('Batch SGP4 FOV filter failed; falling back to per-target propagation.')
        return None, 0


def _positive_int_setting(sim, name, default):
    value = sim.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError('sim.{} must be a positive integer.'.format(name))
    return int(value)


def _brightness_sampling_settings(sim):
    sampling = sim.get('brightness_sampling', {})
    if not isinstance(sampling, dict):
        raise ValueError('sim.brightness_sampling must be an object.')
    if set(sampling) - {'mode', 'max_interval_seconds', 'tolerance_mag'}:
        raise ValueError('Unknown sim.brightness_sampling setting.')
    result = {'mode': 'exact', 'max_interval_seconds': 1.0, 'tolerance_mag': 1e-4, **sampling}
    if result['mode'] not in ('exact', 'adaptive'):
        raise ValueError('sim.brightness_sampling.mode must be exact or adaptive.')
    for name in ('max_interval_seconds', 'tolerance_mag'):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not np.isfinite(value) or value <= 0:
            raise ValueError('sim.brightness_sampling.{} must be positive and finite.'.format(name))
    return result


def _apply_photometry(counts, edges, observer, target, model, utc, zeropoint,
                      chunk_size=256, earth_shadow=False, sampling=None):
    """Evaluate physical brightness and shadow with bounded Skyfield Time vectors.

    ``edges`` includes duplicate boundaries for zero-flux annotation controls.
    Callable brightness pipelines are evaluated by the caller on their full
    arrays; only physical models and shadow calculations are chunked here.
    """
    result = np.array(counts, dtype=float, copy=True)
    if (model is not None and sampling is not None and sampling['mode'] == 'adaptive'
            and model.get('mode') == 'lambertian_sphere'
            and not any(np.ndim(model.get(key, 0)) > 0 for key in ('distance', 'phase_angle'))):
        def evaluate(offsets):
            values = np.empty(len(offsets), dtype=float)
            for start in range(0, len(offsets), chunk_size):
                stop = min(start + chunk_size, len(offsets))
                t = time.utc_from_list(utc, offsets[start:stop])
                values[start:stop] = model_to_mv(observer, target, model, t)
            return values

        magnitudes = interpolate_magnitudes(
            evaluate, _avg_t(edges), sampling['max_interval_seconds'], sampling['tolerance_mag'])
        result = mv_to_pe(zeropoint, magnitudes) * _delta_t(edges)
        # Shadow is still applied at every original sample time below.
        model = None
    if model is None and not earth_shadow:
        return result
    for start in range(0, len(result), chunk_size):
        stop = min(start + chunk_size, len(result))
        boundaries = edges[start:stop + 1]
        t = time.utc_from_list(utc, _avg_t(boundaries))
        if model is not None:
            chunk_model = dict(model)
            # Explicit range/phase series must follow the same sample slices.
            for key in ('distance', 'phase_angle'):
                if key in model and np.ndim(model[key]) > 0:
                    chunk_model[key] = np.broadcast_to(model[key], (len(result),))[start:stop]
            result[start:stop] = mv_to_pe(
                zeropoint, model_to_mv(observer, target, chunk_model, t)) * _delta_t(boundaries)
        if earth_shadow:
            result[start:stop] *= earth_shadow_umbra_mask(target, t)
    return result


def _gen_objects(ssp, render_mode,
                 obs, obs_cache, batch_cache,
                 tc_start, tc_end, t_start, t_end, tt,
                 observer, track, track_az, track_el, track_ra, track_dec,
                 zeropoint, s_osf,
                 h_fpa_os, w_fpa_os,
                 h_pad_os, w_pad_os,
                 h_pad_os_div2, w_pad_os_div2,
                 h_fpa_pad_os, w_fpa_pad_os,
                 y_fov, x_fov,
                 y_to_pix, x_to_pix,
                 star_rot, track_mode, track_apparent=True, distortion=None):
    """Generate object pixels. TODO move to submodule
    """
    obs_model = []
    obs_os_pix = []
    orrr = np.array([], dtype=np.int32)
    occc = np.array([], dtype=np.int32)
    oppp = np.array([], dtype=np.float32)
    ts_start = time.utc_from_list(tt, t_start)
    ts_mid = time.utc_from_list(tt, t_start + 0.5 * (t_end - t_start))
    ts_end = time.utc_from_list(tt, t_end)
    max_track_samples = _positive_int_setting(ssp['sim'], 'max_track_samples', MAX_TRACK_SAMPLES)
    photometry_chunk_size = _positive_int_setting(ssp['sim'], 'photometry_chunk_size', 256)
    brightness_sampling = _brightness_sampling_settings(ssp['sim'])

    enable_deflection = ssp['sim']['enable_deflection']
    enable_light_transit = ssp['sim']['enable_light_transit']
    enable_stellar_aberration = ssp['sim']['enable_stellar_aberration']
    enable_fov_filter = ssp['sim'].get('enable_fov_filter', False) and distortion is None
    fov_filter_radius = ssp['sim'].get('fov_filter_radius')

    track_deflection = enable_deflection if track_apparent is True else False
    track_aberration = enable_light_transit if track_apparent is True else False

    az_arr = None
    el_arr = None
    ra_arr = None
    dec_arr = None
    ra_c = None
    dec_c = None
    fov_half_diag_pad_cos = None

    if track_mode == 'fixed':
        az_arr, el_arr = _calculate_az_el(tc_start, tc_end, [ts_start, ts_mid, ts_end], track_az, track_el)
        if enable_fov_filter:
            ra_c, dec_c, _, _, _, _ = get_los_azel(
                observer,
                az_arr[1],
                el_arr[1],
                ts_mid,
                deflection=track_deflection,
                aberration=track_aberration,
                stellar_aberration=enable_stellar_aberration,
            )
    elif track_mode == 'radec':
        ra_arr, dec_arr = _calculate_apparent_ra_dec(
            tc_start,
            tc_end,
            [ts_start, ts_mid, ts_end],
            track_ra,
            track_dec,
            observer,
            deflection=track_deflection,
            aberration=track_aberration,
            stellar_aberration=False,
        )
        if enable_fov_filter:
            ra_c = float(ra_arr[1])
            dec_c = float(dec_arr[1])
    elif enable_fov_filter:
        ra_c, dec_c, _, _, _, _ = get_los(
            observer,
            track,
            ts_mid,
            deflection=track_deflection,
            aberration=track_aberration,
            stellar_aberration=enable_stellar_aberration,
        )

    if enable_fov_filter:
        if fov_filter_radius is not None:
            fov_half_diag_pad = fov_filter_radius
        else:
            y_ifov_os = y_fov / h_fpa_os
            x_ifov_os = x_fov / w_fpa_os
            y_fov_pad = y_fov + h_pad_os * y_ifov_os
            x_fov_pad = x_fov + w_pad_os * x_ifov_os
            fov_half_diag_pad = 0.5 * math.sqrt(y_fov_pad ** 2 + x_fov_pad ** 2)

        # Convert angle threshold to cosine for efficient comparison
        fov_half_diag_pad_cos = math.cos(math.radians(fov_half_diag_pad))
    else:
        fov_half_diag_pad = None
        fov_half_diag_pad_cos = None
        ra_c = dec_c = None

    obj_profiler = Profiler.from_sim(ssp['sim'], logger, prefix='Object profile')
    total_start = obj_profiler.start('total')
    num_active = num_visible = num_tracks = 0

    has_events = False
    active_flags = [True] * len(obs)
    updated_flags = [False] * len(obs)

    with obj_profiler.time('events'):
        for i, o in enumerate(obs):
            updated = False
            active = True
            if 'events' in o:
                has_events = True
                if 'create' in o['events']:
                    ts_start_ob = time.utc_from_list_or_scalar(o['events']['create'], default_t=tt)
                    if ts_end.tt <= ts_start_ob.tt:
                        active = False
                if active and 'delete' in o['events']:
                    ts_end_ob = time.utc_from_list_or_scalar(o['events']['delete'], default_t=tt)
                    if ts_end.tt >= ts_end_ob.tt:
                        active = False
                if active and 'update' in o['events']:
                    for eu in o['events']['update']:
                        ts_start_ob = time.utc_from_list_or_scalar(eu['time'], default_t=tt)
                        if ts_end.tt >= ts_start_ob.tt:
                            merge_dicts(o, eu['values'])
                            updated = True

            active_flags[i] = active
            updated_flags[i] = updated
            if active:
                num_active += 1

    visible_tle_set = None
    if enable_fov_filter and ra_c is not None and dec_c is not None and observer is not None:
        with obj_profiler.time('batch'):
            visible_tle_set, batch_visible = _batch_sgp4_fov_filter(
                obs,
                obs_cache,
                active_flags,
                updated_flags,
                has_events,
                batch_cache,
                ts_mid,
                observer,
                ra_c,
                dec_c,
                fov_half_diag_pad_cos,
            )
            num_visible += batch_visible

    if visible_tle_set is not None:
        process_indices = [
            i for i, active in enumerate(active_flags)
            if active and (obs[i]['mode'] != 'tle' or i in visible_tle_set)
        ]
    else:
        process_indices = [i for i, active in enumerate(active_flags) if active]

    num_processed = len(process_indices)
    loop_start = obj_profiler.start('loop')
    for i in process_indices:
        o = obs[i]
        updated = updated_flags[i]
        target = None

        try:
            if 'mv' in o:
                ope = mv_to_pe(zeropoint, o['mv']) if not callable(o['mv']) else 0.0
                pe_func = (lambda x, t: x) if not callable(o['mv']) else (lambda x, t: mv_to_pe(zeropoint, o['mv'](x, t)) * _delta_t(t))
            elif 'pe' in o:
                ope = o['pe'] if not callable(o['pe']) else 0.0
                pe_func = (lambda x, t: x) if not callable(o['pe']) else (lambda x, t: o['pe'](x, t) * _delta_t(t))
            else:
                ope = 0.0
                pe_func = (lambda x, t: x)

            if o['mode'] == 'line':
                ovrc = [o['velocity'][0] / y_to_pix * s_osf, o['velocity'][1] / x_to_pix * s_osf]
                epoch = o['epoch'] if 'epoch' in o else 0
                (orr, occ, opp, ott) = gen_line(h_fpa_os, w_fpa_os, o['origin'], ovrc, ope, t_start + epoch, t_end + epoch, max_samples=max_track_samples)
            elif o['mode'] == 'line-polar':
                o_vel_angle = o['velocity'][0] * math.pi / 180
                ovrc = [o['velocity'][1] * math.sin(o_vel_angle), o['velocity'][1] * math.cos(o_vel_angle)]
                ovrc = [ovrc[0] / y_to_pix * s_osf, ovrc[1] / x_to_pix * s_osf]
                epoch = o['epoch'] if 'epoch' in o else 0
                (orr, occ, opp, ott) = gen_line(h_fpa_os, w_fpa_os, o['origin'], ovrc, ope, t_start + epoch, t_end + epoch, max_samples=max_track_samples)
            elif o['mode'] == 'tle' or o['mode'] == 'twobody' or o['mode'] == 'gc' or o['mode'] == 'ephemeris' or o['mode'] == 'observation':
                if obs_cache[i] is None or updated:
                    if o['mode'] == 'tle':
                        if 'tle' in o:
                            tle1, tle2 = o['tle'][0], o['tle'][1]
                        else:
                            tle1, tle2 = o['tle1'], o['tle2']
                        satrec = create_satrec(tle1, tle2)
                        obs_cache[i] = [create_sgp4_from_satrec(satrec, o.get('name')), satrec]
                        if 'id' not in o:
                            o['id'] = tle1[2:7]

                    elif o['mode'] == 'gc':
                        ts_epoch = time.utc_from_list_or_scalar(o['epoch'], default_t=tt)
                        if 'az' in o:
                            obs_cache[i] = [GreatCircle(o['az'], o['el'], o['heading'], o['velocity'], ts_epoch, observer)]
                        else:
                            obs_cache[i] = [GreatCircle(o['ra'], o['dec'], o['heading'], o['velocity'], ts_epoch, None)]
                    elif o['mode'] == 'ephemeris':
                        ts_epoch = time.utc_from_list_or_scalar(o['epoch'], default_t=tt)
                        obs_cache[i] = [create_ephemeris_object(o['positions'], o['velocities'], o['seconds_from_epoch'], ts_epoch)]
                    elif o['mode'] == 'observation':
                        obs_cache[i] = [create_observation(o['ra'], o['dec'], time.utc_from_list(o['time']), observer, track, o.get('range', None))]
                    else:
                        ts_epoch = time.utc_from_list_or_scalar(o['epoch'], default_t=tt)
                        obs_cache[i] = [create_twobody(np.array(o['position']) * u.km, np.array(o['velocity']) * u.km / u.s, ts_epoch)]

                o_offset = [0.0, 0.0]
                if 'offset' in o:
                    o_offset = [o['offset'][0] * h_fpa_os, o['offset'][1] * w_fpa_os]

                target = obs_cache[i][0]
                if enable_fov_filter and not (visible_tle_set is not None and o['mode'] == 'tle'):
                    # Determine the center line-of-sight of the sensor at mid-exposure
                    # Skip propagation if target is outside the padded field of view
                    # Use cosine comparison for efficiency (cos decreases as angle increases)
                    with obj_profiler.time('fov', accumulate=True):
                        cos_ang = optimized_angle_from_los_cosine(observer, target, ra_c, dec_c, ts_mid)
                    if cos_ang < fov_half_diag_pad_cos:
                        continue

                with obj_profiler.time('gen_track', accumulate=True):
                    [rr0, rr1, rr2], [cc0, cc1, cc2], _, _, _ = gen_track(
                        h_fpa_os,
                        w_fpa_os,
                        y_fov,
                        x_fov,
                        observer,
                        track,
                        [target],
                        [ope],
                        tc_start,
                        [ts_start, ts_mid, ts_end],
                        star_rot,
                        1,
                        track_mode,
                        offset=o_offset,
                        flipud=ssp['fpa']['flip_up_down'],
                        fliplr=ssp['fpa']['flip_left_right'],
                        az=az_arr,
                        el=el_arr,
                        ra=ra_arr,
                        dec=dec_arr,
                        deflection=enable_deflection,
                        aberration=enable_light_transit,
                        track_apparent=track_apparent,  # enable apparent correction in pointing
                        stellar_aberration=False,  # disable stellar aberration for target
                    )
                num_tracks += 1

                if len(rr0) > 0 and not math.isnan(rr0[0]) and not math.isnan(cc0[0]) and not math.isnan(rr2[0]) and not math.isnan(cc2[0]):

                    if distortion is None and (rr0[0] < -h_pad_os and rr2[0] < -h_pad_os):
                        continue
                    elif distortion is None and (rr0[0] > h_fpa_pad_os and rr2[0] > h_fpa_pad_os):
                        continue
                    elif distortion is None and (cc0[0] < -w_pad_os and cc2[0] < -w_pad_os):
                        continue
                    elif distortion is None and (cc0[0] > w_fpa_pad_os and cc2[0] > w_fpa_pad_os):
                        continue

                    if ssp['sim']['num_target_samples'] == 2:
                        (orr, occ, opp, ott) = gen_line_from_endpoints(rr0[0], cc0[0], rr2[0], cc2[0], ope, t_start, t_end, max_samples=max_track_samples)
                    else:
                        (orr, occ, opp, ott) = gen_curve_from_points(rr0[0], cc0[0], rr1[0], cc1[0], rr2[0], cc2[0], ope, t_start, t_end, max_samples=max_track_samples)
                else:
                    continue
            elif o['mode'] == 'none':
                continue
            else:
                raise ValueError('Unsupported target mode: {}'.format(o['mode']))

            celestial_target = o['mode'] in ('tle', 'twobody', 'gc', 'ephemeris', 'observation')
            if distortion is not None and (celestial_target or distortion.image_plane == 'ideal'):
                controls = [0, len(orr) // 2, -1] if ssp['sim']['num_target_samples'] != 2 and celestial_target else [0, -1]

                def mapping(rr, cc):
                    return distortion.map_oversampled(rr, cc, s_osf, celestial=celestial_target)

                orr, occ, opp, ott = sample_distorted_track(
                    np.asarray(orr)[controls], np.asarray(occ)[controls], ope, ott[0], ott[-1],
                    mapping, max_samples=max_track_samples)

            object_name = o.get('name', '')
            object_id = o.get('id', '')

            # non-sprite based brightness models
            has_brightness_model = 'model' in o and not callable(o['model']) and 'mode' in o['model'] and o['model']['mode'] != 'sprite'
            if not has_brightness_model:
                opp = pe_func(opp, ott)
            opp = _apply_photometry(
                opp, ott, observer, target, o['model'] if has_brightness_model else None,
                tt, zeropoint, chunk_size=photometry_chunk_size,
                earth_shadow=target is not None and ssp['sim'].get('enable_earth_shadow', False),
                sampling=brightness_sampling)
            if not np.all(np.isfinite(opp)) or np.any(opp < 0):
                raise ValueError('Target brightness must produce finite, nonnegative photoelectrons.')

            avg_pe = np.sum(opp) / (t_end - t_start)
            avg_mv = pe_to_mv(zeropoint, avg_pe)

            logger.debug('Average brightness for target: {:.2f} mv, {:.2f} pix.'.format(avg_mv, len(opp) / s_osf))

            if obs_cache[i] is not None:
                ra_mid, dec_mid, _ = get_analytical_los(
                    observer,
                    target,
                    ts_mid,
                    frame=ssp['sim']['analytical_obs_frame']
                )
                ra_true, dec_true, _, _, _, _ = get_los(
                    observer,
                    target,
                    ts_mid,
                    deflection=False,
                    aberration=False,
                    stellar_aberration=False,
                )
                ra_mid = float(ra_mid)
                dec_mid = float(dec_mid)
                ra_true = float(ra_true)
                dec_true = float(dec_true)
                if not np.all(np.isfinite([ra_mid, dec_mid, ra_true, dec_true])):
                    raise ValueError('Target line of sight must be finite.')
            else:
                ra_mid = None
                dec_mid = None
                ra_true = None
                dec_true = None
            # Trajectory generators retain exact start/mid/end control points with
            # zero duration and zero flux for annotations. Keep those points in
            # obs_os_pix below, but do not send them through the renderers. This is
            # numerically identical and prevents the annotation controls from
            # adding work for large target catalogs.
            render_mask = np.isfinite(opp) & (np.asarray(opp) != 0.0)
            orr_render = np.asarray(orr)[render_mask]
            occ_render = np.asarray(occ)[render_mask]
            opp_render = np.asarray(opp)[render_mask]

            # TODO generalize `model`
            # sprint based brightness models
            if 'model' in o and not has_brightness_model:
                if render_mode != 'piecewise':
                    if callable(o['model']):
                        fpa_os_w_targets = tf.zeros([h_fpa_pad_os, w_fpa_pad_os], tf.float32)
                        patch = o['model'](x=None, t=ott[0])
                        fpa_os_w_targets = add_patch(fpa_os_w_targets, orr_render, occ_render, opp_render, patch, h_pad_os_div2, w_pad_os_div2)
                        obs_model.append(fpa_os_w_targets)
                        # TODO support sub-sample patching
                    elif o['model']['mode'] == 'sprite':
                        patch = load_sprite_from_file(filename=o['model']['filename']) if 'mode' in o['model'] else o['model']
                        fpa_os_clear = tf.zeros([h_fpa_pad_os, w_fpa_pad_os], tf.float32)
                        fpa_os_w_targets = add_patch(fpa_os_clear, orr_render, occ_render, opp_render, patch, h_pad_os_div2, w_pad_os_div2)
                        obs_model.append(fpa_os_w_targets)
                else:
                    logger.warning('Sprite models not supported for piecewise rendering.')
            else:
                orrr = np.concatenate((orrr, orr_render))
                occc = np.concatenate((occc, occ_render))
                oppp = np.concatenate((oppp, opp_render))

            entry = {
                'rr': orr,
                'cc': occ,
                'pp': opp,
                'rrr': oversampled_to_detector(orr, s_osf),
                'rcc': oversampled_to_detector(occ, s_osf),
                'mv': avg_mv,
                'pe': avg_pe,
                'id': i + 1,  # 0 is reserved for the background for segmentation
                'object_name': object_name,
                'object_id': object_id,
            }
            if ra_mid is not None and dec_mid is not None:
                entry['ra_obs'] = ra_mid
                entry['dec_obs'] = dec_mid
                entry['obs_frame'] = ssp['sim']['analytical_obs_frame']
                entry['ra'] = ra_true
                entry['dec'] = dec_true

            obs_os_pix.append(entry)
        except Exception as exc:
            # Exporters also consume this cache after the frame loop. Do not
            # leave a rejected orbit there to fail the collect during export.
            obs_cache[i] = None
            logger.warning('Skipping target %s (%s): %s', o.get('name', i), o.get('mode'), exc,
                           exc_info=True)
            continue

    obj_profiler.stop('loop', loop_start)
    obj_profiler.stop('total', total_start)
    obj_profiler.set_metric('active', num_active)
    obj_profiler.set_metric('processed', num_processed)
    obj_profiler.set_metric('visible', num_visible)
    obj_profiler.set_metric('tracks', num_tracks)
    obj_profiler.log(
        order_times=['total', 'events', 'batch', 'loop', 'fov', 'gen_track'],
        order_metrics=['active', 'processed', 'visible', 'tracks'],
    )

    return orrr, occc, oppp, obs_os_pix, obs_model


def _calculate_az_el(tc_start, tc_end, t_curr, track_az, track_el):
    tt = [t.tt for t in t_curr]
    az = interp_degrees(tt, tc_start.tt, tc_end.tt, track_az[0], track_az[1])
    el = interp_degrees(tt, tc_start.tt, tc_end.tt, track_el[0], track_el[1], normalize_360=False)

    return az, el


def _coerce_track_series(values):
    if values is None:
        return None
    if isinstance(values, np.ndarray):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        return [float(v) for v in values]
    return [float(values)]


def _unwrap_degrees_series(values):
    unwrapped = [values[0]]
    for v in values[1:]:
        unwrapped.append(unwrapped[-1] + diff_degrees(unwrapped[-1], v))
    return np.asarray(unwrapped, dtype=float)


def _interp_track_series(values, t_curr, t_start, t_end, is_angle=False):
    if len(values) == 1 or t_start.tt == t_end.tt:
        return np.asarray([values[0]] * len(t_curr), dtype=float)

    t_vals = np.asarray([t.tt for t in t_curr], dtype=float)

    if len(values) == 2:
        if is_angle:
            return interp_degrees(t_vals, t_start.tt, t_end.tt, values[0], values[1])
        return np.interp(t_vals, [t_start.tt, t_end.tt], [values[0], values[1]])

    frac = (t_vals - t_start.tt) / (t_end.tt - t_start.tt)
    frac = np.clip(frac, 0.0, 1.0)
    xx = np.linspace(0.0, 1.0, len(values))

    if is_angle:
        values = _unwrap_degrees_series(values)
        return np.interp(frac, xx, values) % 360.0

    return np.interp(frac, xx, values)


def _calculate_ra_dec(tc_start, tc_end, t_curr, track_ra, track_dec):
    ra_vals = _coerce_track_series(track_ra)
    dec_vals = _coerce_track_series(track_dec)

    if ra_vals is None or dec_vals is None:
        raise ValueError('track.ra and track.dec must be provided for radec tracking')

    if len(ra_vals) != len(dec_vals):
        if len(ra_vals) == 1:
            ra_vals = ra_vals * len(dec_vals)
        elif len(dec_vals) == 1:
            dec_vals = dec_vals * len(ra_vals)
        else:
            raise ValueError('track.ra and track.dec lengths must match for radec tracking')

    ra = _interp_track_series(ra_vals, t_curr, tc_start, tc_end, is_angle=True)
    dec = _interp_track_series(dec_vals, t_curr, tc_start, tc_end, is_angle=False)

    return ra, dec


def _calculate_apparent_ra_dec(tc_start, tc_end, t_curr, track_ra, track_dec, observer,
                               deflection=False, aberration=True, stellar_aberration=False):
    raw_ra, raw_dec = _calculate_ra_dec(tc_start, tc_end, t_curr, track_ra, track_dec)

    ra_vals = []
    dec_vals = []
    for r, d, t in zip(raw_ra, raw_dec, t_curr):
        ra_i, dec_i, _, _, _, _ = get_los_radec(
            observer,
            float(r),
            float(d),
            t,
            deflection=deflection,
            aberration=aberration,
            stellar_aberration=stellar_aberration,
        )
        ra_vals.append(ra_i)
        dec_vals.append(dec_i)

    return np.asarray(ra_vals, dtype=float), np.asarray(dec_vals, dtype=float)


def _plan_cloud_motion(ssp, num_frames, t_frame, t_exposure, tt, ts_collect_start, ts_collect_end,
                       s_osf, star_tran_os, track_mode, observer, track, star_rot, track_az, track_el,
                       track_apparent, track_ra, track_dec,
                       h_fpa_pad_os, w_fpa_pad_os, y_fov_pad, x_fov_pad, y_fov, x_fov, y_ifov, x_ifov,
                       cloud_layer_configs=(), cloud_geometry=None):
    frame_offsets = []
    min_y = 0.0
    max_y = 0.0
    min_x = 0.0
    max_x = 0.0
    cloud_layer_configs = tuple(cloud_layer_configs or ())

    for frame_num in range(num_frames):
        t_start = frame_num * t_frame
        t_mid_s = t_start + 0.5 * t_exposure
        ts_start = time.utc_from_list(tt, t_start)
        ts_mid = time.utc_from_list(tt, t_mid_s)

        if track_mode is None:
            gimbal_offset = [
                float(star_tran_os[0]) * t_mid_s / float(s_osf),
                float(star_tran_os[1]) * t_mid_s / float(s_osf),
            ]
        else:
            frame_track_mode, offset_end = _cloud_motion_track_mode_and_time(
                track_mode,
                frame_num,
                num_frames,
                ts_start,
                ts_mid,
            )
            elapsed_s = float((offset_end - ts_collect_start) * 86400.0)
            if elapsed_s <= 0.0:
                gimbal_offset = [0.0, 0.0]
            else:
                _, _, cloud_tran_os, _ = _calculate_star_position_and_motion(
                    ssp,
                    {},
                    ts_collect_start,
                    ts_collect_end,
                    ts_collect_start,
                    offset_end,
                    elapsed_s,
                    h_fpa_pad_os,
                    w_fpa_pad_os,
                    y_fov_pad,
                    x_fov_pad,
                    y_fov,
                    x_fov,
                    y_ifov,
                    x_ifov,
                    observer,
                    track,
                    star_rot,
                    frame_track_mode,
                    track_az,
                    track_el,
                    track_apparent=track_apparent,
                    track_ra=track_ra,
                    track_dec=track_dec,
                )
                gimbal_offset = [
                    float(cloud_tran_os[0]) * elapsed_s / float(s_osf),
                    float(cloud_tran_os[1]) * elapsed_s / float(s_osf),
                ]

        layer_wind_offsets = _cloud_wind_offsets_px(cloud_layer_configs, cloud_geometry, t_mid_s)
        layer_total_offsets = [
            [gimbal_offset[0] + wind_offset[0], gimbal_offset[1] + wind_offset[1]]
            for wind_offset in layer_wind_offsets
        ]
        if layer_total_offsets:
            pad_offsets = layer_total_offsets
            wind_offset = layer_wind_offsets[0]
            total_offset = layer_total_offsets[0]
        else:
            wind_offset = [0.0, 0.0]
            total_offset = [gimbal_offset[0], gimbal_offset[1]]
            pad_offsets = [total_offset]

        for offset in pad_offsets:
            min_y = min(min_y, offset[0])
            max_y = max(max_y, offset[0])
            min_x = min(min_x, offset[1])
            max_x = max(max_x, offset[1])
        frame_offsets.append({
            'gimbal_offset_px': gimbal_offset,
            'wind_offset_px': wind_offset,
            'total_offset_px': total_offset,
            'layer_wind_offsets_px': layer_wind_offsets,
            'layer_total_offsets_px': layer_total_offsets,
        })

    pad_y = _cloud_side_pad_px(max_y)
    pad_x = _cloud_side_pad_px(max_x)
    pad_after_y = _cloud_side_pad_px(-min_y)
    pad_after_x = _cloud_side_pad_px(-min_x)
    source_shape_px = _cloud_source_shape_px(cloud_geometry, [pad_y, pad_x], [pad_after_y, pad_after_x])
    _log_cloud_motion_debug(
        cloud_layer_configs,
        cloud_geometry,
        frame_offsets,
        [pad_y, pad_x],
        [pad_after_y, pad_after_x],
        source_shape_px,
        [[min_y, max_y], [min_x, max_x]],
        t_frame,
    )
    _validate_cloud_source_size(source_shape_px)

    return {
        'pad_px': [pad_y, pad_x],
        'pad_after_px': [pad_after_y, pad_after_x],
        'source_shape_px': source_shape_px,
        'offset_range_px': [[min_y, max_y], [min_x, max_x]],
        'frames': frame_offsets,
    }


def _cloud_side_pad_px(distance_px):
    return int(math.ceil(float(distance_px)) + 2) if distance_px > _CLOUD_PAD_EPSILON_PX else 0


def _cloud_source_shape_px(geometry, pad_px, pad_after_px):
    if geometry is None:
        return None
    return [
        int(geometry.height_px) + int(pad_px[0]) + int(pad_after_px[0]),
        int(geometry.width_px) + int(pad_px[1]) + int(pad_after_px[1]),
    ]


def _validate_cloud_source_size(source_shape_px):
    if source_shape_px is None:
        return

    source_h = int(source_shape_px[0])
    source_w = int(source_shape_px[1])
    source_pixels = source_h * source_w
    if source_pixels <= _MAX_CLOUD_SOURCE_PIXELS:
        return

    raise ValueError(
        'Cloud motion requires a padded source field of {}x{} pixels ({:,} pixels), '
        'which exceeds the internal limit of {:,} pixels. Reduce cloud wind_speed, '
        'exposure duration, number of frames, or image resolution. This usually '
        'happens when physical wind projects to tens of thousands of pixels at the '
        'current FPA IFOV and cloud range.'.format(
            source_h,
            source_w,
            source_pixels,
            _MAX_CLOUD_SOURCE_PIXELS,
        )
    )


def _log_cloud_motion_debug(layer_configs, geometry, frame_offsets, pad_px, pad_after_px, source_shape_px,
                            offset_range_px, t_frame):
    if not logger.isEnabledFor(logging.DEBUG) or geometry is None:
        return

    source_pixels = int(source_shape_px[0]) * int(source_shape_px[1])
    logger.debug(
        'Cloud motion map: fpa={}x{} px, source={}x{} px ({:,} pixels), '
        'pad_before={}, pad_after={}, meters_per_pixel=(row {:.6g}, col {:.6g}), '
        'offset_range_px=(row [{:.3f}, {:.3f}], col [{:.3f}, {:.3f}]).'.format(
            int(geometry.height_px),
            int(geometry.width_px),
            int(source_shape_px[0]),
            int(source_shape_px[1]),
            source_pixels,
            [int(pad_px[0]), int(pad_px[1])],
            [int(pad_after_px[0]), int(pad_after_px[1])],
            geometry.y_meters_per_pixel,
            geometry.x_meters_per_pixel,
            float(offset_range_px[0][0]),
            float(offset_range_px[0][1]),
            float(offset_range_px[1][0]),
            float(offset_range_px[1][1]),
        )
    )

    if frame_offsets:
        gimbal_offsets = [frame['gimbal_offset_px'] for frame in frame_offsets]
        gimbal_range = _cloud_offset_range(gimbal_offsets)
        gimbal_duration_s = max(float(len(gimbal_offsets) - 1) * float(t_frame), 0.0)
        if gimbal_duration_s > 0.0:
            gimbal_speed = [
                float(gimbal_offsets[-1][0] - gimbal_offsets[0][0]) / gimbal_duration_s,
                float(gimbal_offsets[-1][1] - gimbal_offsets[0][1]) / gimbal_duration_s,
            ]
        else:
            gimbal_speed = [0.0, 0.0]
        logger.debug(
            'Cloud gimbal motion: average_speed_px_per_s=(row {:.3f}, col {:.3f}), '
            'gimbal_offset_range_px=(row [{:.3f}, {:.3f}], col [{:.3f}, {:.3f}]).'.format(
                gimbal_speed[0],
                gimbal_speed[1],
                gimbal_range[0][0],
                gimbal_range[0][1],
                gimbal_range[1][0],
                gimbal_range[1][1],
            )
        )

    wind_px_per_s = _cloud_wind_offsets_px(layer_configs, geometry, 1.0)
    for index, (layer, wind_px_s) in enumerate(zip(layer_configs, wind_px_per_s)):
        layer_offsets = [
            frame['layer_total_offsets_px'][index]
            for frame in frame_offsets
            if index < len(frame.get('layer_total_offsets_px', ()))
        ]
        layer_range = _cloud_offset_range(layer_offsets) if layer_offsets else [[0.0, 0.0], [0.0, 0.0]]
        logger.debug(
            'Cloud layer {} {} wind: {:.3f} m/s at {:.3f} deg = '
            'row {:.3f} px/s, col {:.3f} px/s, magnitude {:.3f} px/s; '
            'total_offset_range_px=(row [{:.3f}, {:.3f}], col [{:.3f}, {:.3f}]).'.format(
                index,
                layer.name,
                float(layer.wind_speed),
                float(layer.wind_direction),
                float(wind_px_s[0]),
                float(wind_px_s[1]),
                math.hypot(float(wind_px_s[0]), float(wind_px_s[1])),
                layer_range[0][0],
                layer_range[0][1],
                layer_range[1][0],
                layer_range[1][1],
            )
        )


def _cloud_offset_range(offsets):
    if not offsets:
        return [[0.0, 0.0], [0.0, 0.0]]
    rows = [float(offset[0]) for offset in offsets]
    cols = [float(offset[1]) for offset in offsets]
    return [[min(rows), max(rows)], [min(cols), max(cols)]]


def _cloud_wind_offsets_px(layer_configs, geometry, elapsed_s):
    if not layer_configs:
        return []
    if geometry is None:
        return [[0.0, 0.0] for _ in layer_configs]

    offsets = []
    for layer in layer_configs:
        speed = float(layer.wind_speed)
        if speed == 0.0:
            offsets.append([0.0, 0.0])
            continue
        range_scale = float(layer.cloud_range) * 1000.0 / float(geometry.cloud_range_m)
        y_meters_per_pixel = geometry.y_meters_per_pixel * range_scale
        x_meters_per_pixel = geometry.x_meters_per_pixel * range_scale
        direction_rad = math.radians(float(layer.wind_direction))
        offsets.append([
            speed * math.sin(direction_rad) * elapsed_s / y_meters_per_pixel,
            speed * math.cos(direction_rad) * elapsed_s / x_meters_per_pixel,
        ])
    return offsets


def _cloud_source_components(background_component_tfs, background_metadata=None):
    background_metadata = background_metadata or {}
    solar = None
    for key in ('background_twilight_pe', 'background_daytime_pe'):
        value = background_component_tfs.get(key)
        if value is None:
            continue
        solar = value if solar is None else solar + value
    lunar = background_component_tfs.get('background_moon_pe')
    return {
        'artificial': background_component_tfs.get('background_skyglow_pe'),
        'lunar': None if lunar is None else {
            'pe': lunar,
            'metadata': background_metadata.get('moon', {}),
        },
        'solar': None if solar is None else {
            'pe': solar,
            'metadata': _cloud_solar_source_metadata(background_metadata),
        },
    }


def _cloud_solar_source_metadata(background_metadata):
    daytime = background_metadata.get('daytime') or {}
    twilight = background_metadata.get('twilight') or {}
    metadata = {}
    for source in (twilight, daytime):
        for key in ('sun_az', 'sun_el', 'sun_zenith', 'sun_sky_separation'):
            if key in source and source[key] is not None:
                metadata[key] = source[key]
    return metadata


def _cloud_motion_track_mode_and_time(track_mode, frame_num, total_frames, ts_start, ts_mid):
    frame_track_mode = _parse_track_mode(track_mode, frame_num, total_frames)
    if track_mode == 'rate-sidereal' and frame_num == total_frames - 1:
        return 'rate', ts_start
    return frame_track_mode, ts_mid


def _calculate_star_position_and_motion(ssp, astrometrics,
                                        ts_collect_start, ts_collect_end, t_start, t_end, t_exposure,
                                        h_fpa_pad_os, w_fpa_pad_os,
                                        y_fov_pad, x_fov_pad,
                                        y_fov, x_fov,
                                        y_ifov, x_ifov,
                                        observer, track, star_rot, track_mode, track_az, track_el,
                                        track_apparent=True, track_ra=None, track_dec=None):
    enable_deflection = ssp['sim']['enable_deflection']
    enable_light_transit = ssp['sim']['enable_light_transit']
    enable_stellar_aberration = ssp['sim']['enable_stellar_aberration']

    if not track_apparent:
        enable_deflection = False
        enable_light_transit = False

    az = None
    el = None
    ra_vals = None
    dec_vals = None

    if track_mode == 'rate':
        track_target = [track]
        star_ra0, star_dec0, _, _, _, _ = get_los(observer, track, t_start, deflection=enable_deflection, aberration=enable_light_transit, stellar_aberration=enable_stellar_aberration)
        star_ra1, star_dec1, _, _, _, _ = get_los(observer, track, t_end, deflection=enable_deflection, aberration=enable_light_transit, stellar_aberration=enable_stellar_aberration)
        ra0, dec0, dis0, az0, el0, los0 = get_los(observer, track, t_start, deflection=enable_deflection, aberration=enable_light_transit, stellar_aberration=False)
        ra1, dec1, dis1, az1, el1, los1 = get_los(observer, track, t_end, deflection=enable_deflection, aberration=enable_light_transit, stellar_aberration=False)
    elif track_mode == 'fixed':
        az, el = _calculate_az_el(ts_collect_start, ts_collect_end, [t_start, t_end], track_az, track_el)
        track_target = []
        star_ra0, star_dec0, _, _, _, _ = get_los_azel(observer, az[0], el[0], t_start, deflection=enable_deflection, aberration=enable_light_transit, stellar_aberration=enable_stellar_aberration)
        star_ra1, star_dec1, _, _, _, _ = get_los_azel(observer, az[1], el[1], t_end, deflection=enable_deflection, aberration=enable_light_transit, stellar_aberration=enable_stellar_aberration)
        ra0, dec0, dis0, az0, el0, los0 = get_los_azel(observer, az[0], el[0], t_start, deflection=enable_deflection, aberration=enable_light_transit, stellar_aberration=False)
        ra1, dec1, dis1, az1, el1, los1 = get_los_azel(observer, az[1], el[1], t_end, deflection=enable_deflection, aberration=enable_light_transit, stellar_aberration=False)
    elif track_mode == 'sidereal':
        track_target = [track]
        star_ra0, star_dec0, _, _, _, _ = get_los(observer, track, ts_collect_start, deflection=enable_deflection, aberration=enable_light_transit, stellar_aberration=enable_stellar_aberration)
        star_ra1, star_dec1, _, _, _, _ = get_los(observer, track, ts_collect_start, deflection=enable_deflection, aberration=enable_light_transit, stellar_aberration=enable_stellar_aberration)
        ra0, dec0, dis0, az0, el0, los0 = get_los(observer, track, ts_collect_start, deflection=enable_deflection, aberration=enable_light_transit, stellar_aberration=False)
        ra1, dec1, dis1, az1, el1, los1 = get_los(observer, track, ts_collect_start, deflection=enable_deflection, aberration=enable_light_transit, stellar_aberration=False)
    elif track_mode == 'radec':
        track_target = []
        raw_ra, raw_dec = _calculate_ra_dec(ts_collect_start, ts_collect_end, [t_start, t_end], track_ra, track_dec)
        ra0, dec0, dis0, az0, el0, _ = get_los_radec(
            observer,
            float(raw_ra[0]),
            float(raw_dec[0]),
            t_start,
            deflection=enable_deflection,
            aberration=enable_light_transit,
            stellar_aberration=False,
        )
        ra1, dec1, dis1, az1, el1, _ = get_los_radec(
            observer,
            float(raw_ra[1]),
            float(raw_dec[1]),
            t_end,
            deflection=enable_deflection,
            aberration=enable_light_transit,
            stellar_aberration=False,
        )
        if enable_stellar_aberration:
            star_ra0, star_dec0, _, _, _, _ = get_los_radec(
                observer,
                float(raw_ra[0]),
                float(raw_dec[0]),
                t_start,
                deflection=enable_deflection,
                aberration=enable_light_transit,
                stellar_aberration=True,
            )
            star_ra1, star_dec1, _, _, _, _ = get_los_radec(
                observer,
                float(raw_ra[1]),
                float(raw_dec[1]),
                t_end,
                deflection=enable_deflection,
                aberration=enable_light_transit,
                stellar_aberration=True,
            )
        else:
            star_ra0, star_dec0 = ra0, dec0
            star_ra1, star_dec1 = ra1, dec1
        ra_vals = np.array([ra0, ra1], dtype=float)
        dec_vals = np.array([dec0, dec1], dtype=float)
    else:
        logger.error('Unknown track mode: {}.'.format(track_mode))

    [rr0, rr1], [cc0, cc1], drr, dcc, _ = gen_track(
        h_fpa_pad_os,
        w_fpa_pad_os,
        y_fov_pad,
        x_fov_pad,
        observer,
        track,
        track_target,
        [0],
        ts_collect_start,
        [t_start, t_end],
        star_rot,
        1,
        track_mode,
        flipud=ssp['fpa']['flip_up_down'],
        fliplr=ssp['fpa']['flip_left_right'],
        az=az if track_mode == 'fixed' else None,
        el=el if track_mode == 'fixed' else None,
        ra=ra_vals if track_mode == 'radec' else None,
        dec=dec_vals if track_mode == 'radec' else None,
        deflection=enable_deflection,
        aberration=enable_light_transit,
        track_apparent=track_apparent,
        stellar_aberration=False,
    )
    star_tran_os = [-drr, -dcc]  # stars move in the opposite direction of target
    star_rot_rate = 0  # TODO

    astrometrics['ra'] = mean_degrees(ra0, ra1)
    astrometrics['dec'] = (dec0 + dec1) / 2
    astrometrics['ra_apparent'] = mean_degrees(star_ra0, star_ra1)
    astrometrics['dec_apparent'] = (star_dec0 + star_dec1) / 2
    astrometrics['range'] = (dis0 + dis1) / 2
    astrometrics['roll'] = star_rot
    astrometrics['ra_rate'] = diff_degrees(star_ra1, star_ra0) / t_exposure * 3600
    astrometrics['dec_rate'] = (star_dec1 - star_dec0) / t_exposure * 3600
    astrometrics['az'] = mean_degrees(az0, az1)
    astrometrics['el'] = (el0 + el1) / 2
    astrometrics['time'] = time.mid(t_start, t_end).utc_datetime()
    astrometrics['x_ifov'] = x_ifov
    astrometrics['y_ifov'] = y_ifov
    astrometrics['x_fov'] = x_fov
    astrometrics['y_fov'] = y_fov

    logger.debug('Boresight RA, Dec, Roll, Az, El: {}, {}, {}, {}, {}.'.format(astrometrics['ra'], astrometrics['dec'], astrometrics['roll'], astrometrics['az'], astrometrics['el']))

    return star_ra0, star_dec0, star_tran_os, star_rot_rate


def _parse_track_mode(track_mode, frame_num, total_frames):
    if track_mode is not None and track_mode == 'rate-sidereal':
        if frame_num < total_frames - 1:  # TODO make this more general, only supports last frame
            return 'rate'
        else:
            return 'sidereal'

    return track_mode


def _parse_start_track_time(track_mode, frame_num, total_frames, ts_collect_start, ts_start):
    if track_mode is not None and track_mode == 'rate-sidereal':
        if frame_num < total_frames - 1:  # TODO make this more general, only supports last frame
            return ts_collect_start
        else:
            return ts_start
    return ts_collect_start
