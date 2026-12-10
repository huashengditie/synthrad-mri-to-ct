"""Voxel-wise ensemble of saved predictions (no training, no GPU). NIfTI version of the v4 ensemble.py.

Usage:
  python mri2ct/ensemble.py --members DIR1 DIR2 ... --out OUT_DIR [--agg mean|median] [--weights 1 1]
Each member dir holds <case>.nii.gz (int16 HU, affine of the real CT). Averaging is done in float32; the result is
rounded to int16 exactly like infer.py does.
"""
import argparse
import os

import nibabel as nib
import numpy as np


def aggregate(arrs, weights=None, agg="mean"):
    st = np.stack([a.astype(np.float32) for a in arrs])
    if agg == "median":
        out = np.median(st, axis=0)
    else:
        w = np.ones(len(arrs), np.float32) if weights is None else np.asarray(weights, np.float32)
        out = np.tensordot(w / w.sum(), st, axes=1)
    return np.round(out).astype(np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--agg", choices=["mean", "median"], default="mean")
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    a = ap.parse_args()
    assert len(a.members) >= 2, "need at least 2 members"
    if a.weights:
        assert len(a.weights) == len(a.members), "weights must match members"
    ext = ".nii.gz"
    cases = sorted(f[:-len(ext)] for f in os.listdir(a.members[0]) if f.endswith(ext))
    for m in a.members:
        have = sorted(f[:-len(ext)] for f in os.listdir(m) if f.endswith(ext))
        assert have == cases, f"{m}: case list differs from {a.members[0]}"
    os.makedirs(a.out, exist_ok=True)
    for c in cases:
        imgs = [nib.load(os.path.join(m, f"{c}{ext}")) for m in a.members]
        ref = imgs[0]
        for im in imgs[1:]:
            assert im.shape == ref.shape and np.allclose(im.affine, ref.affine, rtol=0, atol=1e-4), f"{c}: geometry differs between members"
        arr = aggregate([np.asarray(im.dataobj) for im in imgs], a.weights, a.agg)       # stored axis order, same for all
        out = nib.Nifti1Image(arr, ref.affine); out.set_data_dtype(np.int16)
        nib.save(out, os.path.join(a.out, f"{c}{ext}"))
    print(f"ensemble ({a.agg}) of {len(a.members)} members, {len(cases)} cases -> {a.out}")


if __name__ == "__main__":
    main()
