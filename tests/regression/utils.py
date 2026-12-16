"""Utility functions that can be accessed in tests via the utils fixture below. """

from typing import Iterator
from tifffile import imread
from pathlib import Path
from glob import glob
from suite2p.io import BinaryFile
from suite2p.parameters import default_settings, convert_settings_orig

import numpy as np
import json
import copy
import torch


def get_list_of_data(outputs_to_check, output_dir) -> Iterator[np.ndarray]:
    """Gets list of output data from output_directory."""
    for output in outputs_to_check:
        data_path = output_dir.joinpath(f"{output}")
        if 'reg_tif' in output:
            yield np.concatenate([imread(tif) for tif in glob(str(data_path.joinpath("*.tif")))])
        else:
            yield np.load(str(data_path) + ".npy", allow_pickle=True)


def find_output_mismatches(output_name_list, data_list_one, data_list_two, rtol=1e-3, atol=5e-2,
                           max_bad_roi_frac=0.03, min_bad_rois=5):
    """Compare ground-truth outputs (data_list_one) to test outputs (data_list_two).

    Returns a list of human-readable descriptions of every output that fails
    (empty if all pass). ROI detection can assign a few boundary pixels
    differently across CPUs/platforms, so a small number of ROIs is allowed to
    differ: fewer than max(min_bad_rois, max_bad_roi_frac * n_rois).
    """
    mismatches = []
    for output, gt, test in zip(output_name_list, data_list_one, data_list_two):
        if output == 'redcell':
            continue
        if len(gt) != len(test):
            mismatches.append(f"{output}: number of ROIs differs (expected {len(gt)}, got {len(test)})")
            continue
        allowed = max(min_bad_rois, int(np.ceil(max_bad_roi_frac * len(gt))))
        if output == 'stat':
            bad = [(n, k) for n, (gt_dict, test_dict) in enumerate(zip(gt, test))
                   for k in ('ypix', 'xpix', 'lam')
                   if k in gt_dict and not (np.shape(gt_dict[k]) == np.shape(test_dict[k])
                                            and np.allclose(gt_dict[k], test_dict[k], rtol=1e-4, atol=5e-2))]
            bad_rois = sorted({n for n, _ in bad})
            if len(bad_rois) >= allowed:
                mismatches.append(f"stat: {len(bad_rois)} ROIs have different masks (allowed < {allowed}), "
                                  f"first few: {bad_rois[:5]}")
        elif output == 'iscell':
            n_diff = int((gt[:, 0] != test[:, 0]).sum())
            if n_diff >= allowed:
                mismatches.append(f"iscell: {n_diff} ROIs classified differently (allowed < {allowed})")
        else:
            if gt.shape != test.shape:
                mismatches.append(f"{output}: shape differs (expected {gt.shape}, got {test.shape})")
                continue
            diff = np.abs(gt.astype(np.float64) - test.astype(np.float64))
            bad = diff > atol + rtol * np.abs(gt)
            rows = np.unique(np.nonzero(bad)[0]) if bad.ndim > 1 else np.array([])
            # 2D traces (ROIs x time): allow a few ROIs to differ; otherwise require all values close
            failed = len(rows) >= allowed if bad.ndim > 1 else bad.any()
            if failed:
                worst = np.unravel_index(np.argmax(diff), diff.shape)
                mismatches.append(
                    f"{output}: {int(bad.sum())}/{bad.size} values outside tolerance "
                    f"(rtol={rtol}, atol={atol}) in {len(rows)} ROIs (allowed < {allowed}); max abs diff "
                    f"{diff[worst]:.4g} at {tuple(int(w) for w in worst)} "
                    f"(expected {gt[worst]:.6g}, got {test[worst]:.6g})")
    return mismatches


class FullPipelineTestUtils:
    """
    Utility functions specific to test_full_pipeline.py. Mostly contains settings initialization
    functions that can be used by both test_full_pipeline.py and generate_test_data.py.
    This is to ensure both the generation script and the tests use the same settings.
    """
    @staticmethod
    def initialize_settings_test1plane_1chan_with_batches(db, settings):
        db.update({
            "file_list": ["input_1500.tif"], 
            "input_format": "tif",
            "nplanes": 1, 
            "nchannels": 1,
            'keep_movie_raw': True,
        })
        settings["run"]['do_regmetrics'] = True
        settings["io"]['save_NWB'] = True
        settings["io"]["save_mat"] = True
        settings["io"]["delete_bin"] = True
        return db, settings

    @staticmethod
    def initialize_settings_test_1plane_2chan_sourcery(db, settings):
        db.update({
            'nchannels': 2,
            'file_list': ['input.tif'],
            'keep_movie_raw': True
        })
        settings["detection"]["sparsery_settings"]["spatial_scale"] = 0
        return db, settings

    @staticmethod
    def initialize_settings_test2plane_2chan_with_batches(db, settings):
        db.update({
            'file_list': ['input_1500.tif'],
            'batch_size': 200,
            'nplanes': 2,
            'nchannels': 2,
        })
        settings["registration"]["reg_tif"] = True
        settings["registration"]["reg_tif_chan2"] = True
        settings["io"]["save_mat"] = True
        settings["io"]["delete_bin"] = True
        return db, settings 

    @staticmethod
    def initialize_settings_test_mesoscan_2plane_2z(db, settings):
        mesoscan_dir = Path(db['data_path'][0]).joinpath('mesoscan')
        mesoscan_dir = Path(db['data_path'][0]).joinpath('mesoscan')
        with open(mesoscan_dir.joinpath('ops.json')) as f:
            meso_settings = json.load(f)
        db, settings, settings_in = convert_settings_orig(meso_settings, settings=settings)
        db['data_path'] = [mesoscan_dir]
        db['save_path0'] = str(mesoscan_dir)
        db['nplanes'] = 2
        settings["io"]["delete_bin"] = True
        return db, settings

    @staticmethod
    def initialize_settings_bruker(db, settings):
        bruker_dir = Path(db['data_path'][0]).joinpath('bruker')
        db['data_path'] = [bruker_dir]
        db.update({
            'input_format': 'bruker',
            'nplanes': 1,
            'nchannels': 2,
        })
        # Adjust detection parameters for bruker data (keep ROI count very low for fast NWB test)
        settings["detection"]["threshold_scaling"] = 0.3  # Moderately lower threshold
        settings["detection"]["max_iterations"] = 30
        settings["detection"]["sparsery_settings"]["spatial_scale"] = 0  # Auto-detect scale
        settings["detection"]["sparsery_settings"]["max_ROIs"] = 15  # Limit to 15 ROIs for fast test
        settings["io"]["save_mat"] = True
        settings["io"]["delete_bin"] = True
        return db, settings

class DetectionTestUtils:
    @staticmethod
    def prepare(op, input_file_name_list, dimensions):
        """
        Prepares for detection by filling out necessary settings parameters. Removes dependence on
        other modules. Creates pre_registered binary file.
        """
        # Set appropriate settings parameters
        detection_defaults = default_settings()['detection']
        op.update({
            'Lx': dimensions[0],
            'Ly': dimensions[1],
            'nframes': 500 // op['nplanes'] // op['nchannels'],
            'frames_per_file': 500 // op['nplanes'] // op['nchannels'],
            'xrange': [2, 402],
            'yrange': [2, 358],
            **detection_defaults,
            # Override detection thresholds for test data
            'threshold_scaling': 0.5,  # Lower threshold to find more ROIs
            'sparsery_settings': {
                **detection_defaults['sparsery_settings'],
                'spatial_scale': 0,  # Let algorithm auto-determine scale
                'max_ROIs': 5000,
            }
        })
        settings = []
        for plane in range(op['nplanes']):
            curr_op = op.copy()
            plane_dir = Path(op['save_path0']).joinpath(f'suite2p/plane{plane}')
            plane_dir.mkdir(exist_ok=True, parents=True)
            bin_path = str(plane_dir.joinpath('data.bin'))
            BinaryFile.convert_numpy_file_to_suite2p_binary(str(input_file_name_list[plane][0]), bin_path)
            curr_op['meanImg'] = np.reshape(
                np.load(str(input_file_name_list[plane][0])), (-1, op['Ly'], op['Lx'])
            ).mean(axis=0)
            curr_op['reg_file'] = bin_path
            if plane == 1: # Second plane result has different crop.
                curr_op['xrange'] = [1, 403]
                curr_op['yrange'] = [1, 359]
            if curr_op['nchannels'] == 2:
                bin2_path = str(plane_dir.joinpath('data_chan2.bin'))
                BinaryFile.convert_numpy_file_to_suite2p_binary(str(input_file_name_list[plane][1]), bin2_path)
                curr_op['reg_file_chan2'] = bin2_path
            curr_op['save_path'] = plane_dir
            curr_op['settings_path'] = plane_dir.joinpath('settings.npy')
            settings.append(curr_op)
        return settings

class ExtractionTestUtils:
    @staticmethod
    def prepare(op, input_file_name_list, dimensions):
        """
        Prepares for extraction by filling out necessary settings parameters. Removes dependence on
        other modules. Creates pre_registered binary file.
        """
        # Get extraction settings from default_settings
        extraction_defaults = default_settings()['extraction']

        op.update({
            'Lx': dimensions[0],
            'Ly': dimensions[1],
            'nframes': 500 // op['nplanes'] // op['nchannels'],
            'frames_per_file': 500 // op['nplanes'] // op['nchannels'],
            'xrange': [2, 402],
            'yrange': [2, 358],
            **extraction_defaults,
        })

        settings = []
        for plane in range(op['nplanes']):
            curr_op = op.copy()
            plane_dir = Path(op['save_path0']).joinpath(f'suite2p/plane{plane}')
            plane_dir.mkdir(exist_ok=True, parents=True)
            bin_path = str(plane_dir.joinpath('data.bin'))
            BinaryFile.convert_numpy_file_to_suite2p_binary(str(input_file_name_list[plane][0]), bin_path)
            curr_op['meanImg'] = np.reshape(
                np.load(str(input_file_name_list[plane][0])), (-1, op['Ly'], op['Lx'])
            ).mean(axis=0)
            curr_op['reg_file'] = bin_path
            if plane == 1: # Second plane result has different crop.
                curr_op['xrange'], curr_op['yrange'] = [[1, 403], [1, 359]]
            if curr_op['nchannels'] == 2:
                bin2_path = str(plane_dir.joinpath('data_chan2.bin'))
                BinaryFile.convert_numpy_file_to_suite2p_binary(str(input_file_name_list[plane][1]), bin2_path)
                curr_op['reg_file_chan2'] = bin2_path
            curr_op['save_path'] = plane_dir
            curr_op['settings_path'] = plane_dir.joinpath('settings.npy')
            settings.append(curr_op)
        return settings


class RegistrationTestUtils:
    """
    Utility functions specific to test_registration_pipeline.py. Also used by
    scripts/generate_test_data.py so that the test and its reference use the same settings.
    """
    @staticmethod
    def initialize_settings_bidi(settings):
        """Registration settings for the bidiphase test: bidiphase estimated and
        corrected, rigid registration only (identical on CPU and GPU, unlike nonrigid)."""
        reg_settings = copy.deepcopy(settings["registration"])
        reg_settings["do_bidiphase"] = True
        reg_settings["nonrigid"] = False
        return reg_settings

    @staticmethod
    def run_registration(input_path, tmp_path, reg_settings, device):
        """
        Writes the input tiff (halved to fit int16) to a binary file, registers it in place
        with registration_wrapper and returns the registered frames and registration outputs.
        """
        from suite2p.registration import registration_wrapper
        data = (imread(str(input_path)) // 2).astype(np.int16)
        n_frames, Ly, Lx = data.shape
        reg_file = str(Path(tmp_path).joinpath("data.bin"))
        with BinaryFile(Ly=Ly, Lx=Lx, filename=reg_file, n_frames=n_frames, write=True) as f_reg:
            f_reg[:] = data
            reg_outputs = registration_wrapper(f_reg, settings=reg_settings,
                                               device=torch.device(device))
            registered = np.array(f_reg[:])
        return registered, reg_outputs
