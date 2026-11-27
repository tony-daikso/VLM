"""GPU version of nnU-Net DefaultPreprocessor.run_case_npy for images (no seg) with the Dataset913 plans.

crop_to_nonzero + CTNormalization on CPU (cheap), resampling 1.5 mm -> plan spacing on the GPU: skimage.resize (order 3,
mode edge, no anti-aliasing, clip to the input range) is separable, so each axis is an exact (n_out x n_in) matrix built by
skimage on an identity matrix, applied in float64 on cuda (s2_build.py --check: preprocessed data bit-identical to the CPU
preprocessor on 4/5 test cases, max |diff| 9e-10 on the 5th, far below the fp16 input step of the network).
Moves the ~10 s/case CPU bottleneck of nenc_extract / s1_thin onto the (otherwise idle) GPU.
"""
from functools import lru_cache

import numpy as np

RS = 1.5


@lru_cache(maxsize=512)
def axis_mat(n_in, n_out, order):
    import torch
    from skimage.transform import resize
    A = resize(np.eye(n_in), (n_out, n_in), order=order, mode="edge", anti_aliasing=False, clip=False)
    return torch.from_numpy(np.ascontiguousarray(A)).cuda()


def apply3(vol, new_shape, order):
    import torch
    a, b, c = (axis_mat(int(i), int(o), order) for i, o in zip(vol.shape, new_shape))
    out = torch.einsum("az,zyx->ayx", a, vol)
    out = torch.einsum("by,ayx->abx", b, out)
    return torch.einsum("cx,abx->abc", c, out)


def resize_data(x, new_shape):
    import torch
    v = torch.from_numpy(x.astype(np.float64)).cuda()
    return apply3(v, new_shape, 3).clamp_(float(x.min()), float(x.max())).float().cpu().numpy()


def run_case_npy_gpu(x15, pm, cm, pp):
    """x15 (z,y,x) on the 1.5 mm C grid -> (data (1,...) float32, props) exactly like pp.run_case_npy(x[None], None, ...)."""
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
    from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape
    data = np.ascontiguousarray(x15[None].astype(np.float32))
    props = {"spacing": [RS] * 3, "shape_before_cropping": data.shape[1:]}
    data, seg, bbox = crop_to_nonzero(data, None)
    props["bbox_used_for_cropping"] = bbox
    props["shape_after_cropping_and_before_resampling"] = data.shape[1:]
    new_shape = compute_new_shape(data.shape[1:], [RS] * 3, cm.spacing)
    data = pp._normalize(data, seg, cm, pm.foreground_intensity_properties_per_channel)
    return resize_data(data[0], new_shape)[None].astype(np.float32), props
