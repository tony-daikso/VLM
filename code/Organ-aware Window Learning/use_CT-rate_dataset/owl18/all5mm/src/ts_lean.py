"""all5mm: in-process replacement for totalsegmentator.nnunet.nnUNetv2_predict (TotalSegmentator 2.18 / nnU-Net 2.8.1).

TotalSegmentator's own pipeline is kept unchanged (canonical, change_spacing to 3 mm, tmp-dir NIfTI s01_0000.nii.gz,
resampling back, undo_canonical, label handling).  Only the nnU-Net call is replaced: TS builds a NEW nnUNetPredictor and
calls predict_from_files() for every case, which spawns preprocessing / export worker processes each time (~7 s of pure
overhead per case on nano5, GPU idle).  Here the predictor (same constructor arguments as TS: tile_step_size=step_size,
use_gaussian=True, use_mirroring=not tta, perform_everything_on_device=True, same folds / checkpoint_final.pth) is built once
and cached; the single file is read with the plans' image reader (NibabelIOWithReorient), predicted with
predict_single_npy_array (same DefaultPreprocessor run_case_npy + sliding window + convert_predicted_logits_to_segmentation_
with_correct_shape that predict_from_files uses) and written with the same writer to <dir_out>/s01.nii.gz.
Checked against the stock API on the benchmark cases (a5_tscmp.py)."""
import os
from pathlib import Path

import torch

_CACHE = {}


def install():
    import totalsegmentator.nnunet as tsn
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.file_path_utilities import get_output_folder

    def nnUNetv2_predict(dir_in, dir_out, task_id, model="3d_fullres", folds=None, trainer="nnUNetTrainer", tta=False,
                         num_threads_preprocessing=3, num_threads_nifti_save=2, plans="nnUNetPlans", device="cuda",
                         quiet=False, step_size=0.5, save_probabilities_path=None, use_cropped_logits_resampling=False):
        assert save_probabilities_path is None and not use_cropped_logits_resampling
        model_folder = get_output_folder(task_id, trainer, plans, model)
        if device == "cuda":
            torch.set_num_threads(1)
            device = torch.device("cuda")
        key = (model_folder, tuple(folds) if folds is not None else None, step_size, bool(tta), str(device))
        if key not in _CACHE:
            pr = nnUNetPredictor(tile_step_size=step_size, use_gaussian=True, use_mirroring=bool(tta),
                                 perform_everything_on_device=True, device=device, verbose=False,
                                 verbose_preprocessing=False, allow_tqdm=False)
            pr.initialize_from_trained_model_folder(model_folder, use_folds=folds, checkpoint_name="checkpoint_final.pth")
            _CACHE[key] = pr
        pr = _CACHE[key]
        files = sorted(f for f in os.listdir(dir_in) if f.endswith("_0000.nii.gz"))
        for f in files:
            case = f[: -len("_0000.nii.gz")]
            rw = pr.plans_manager.image_reader_writer_class()
            img, props = rw.read_images([str(Path(dir_in) / f)])
            seg = pr.predict_single_npy_array(img, props, None, None, False)
            rw.write_seg(seg, str(Path(dir_out) / f"{case}{pr.dataset_json['file_ending']}"), props)

    tsn.nnUNetv2_predict = nnUNetv2_predict
