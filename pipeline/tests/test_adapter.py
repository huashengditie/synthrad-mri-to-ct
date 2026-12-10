"""Checks of the NIfTI adaptation on real patients (the 3 probe pairs), CPU only.
  python -I tests/test_adapter.py <probe_dir> <notebook.ipynb>
Each check prints PASS or raises."""
import json
import math
import os
import sys
import tempfile

import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "mri2ct"))
probe, nbpath = sys.argv[1], sys.argv[2]

import common  # noqa: E402
import score_nb04 as S  # noqa: E402
from common import BODY_THR, mr_to_norm, pad_to_multiple, read_case, write_like  # noqa: E402

IDS = ["1HNA006", "1HNC020", "1HND076"]


def ok(msg):
    print("PASS", msg)


# 1 --- reader: layout, mask, orientation
for pid in IDS:
    d = read_case(probe, pid)
    img = nib.load(f"{probe}/{pid}_MRI.nii.gz")
    x, y, z = img.shape
    assert d["mr"].shape == d["ct"].shape == d["mask"].shape == (z, y, x), d["mr"].shape
    assert nib.aff2axcodes(img.affine)[0] in ("L", "R") and d["mr"].shape[-1] == 576
    raw = img.get_fdata(dtype=np.float32)
    assert np.array_equal(d["mask"], np.transpose(raw > -2.999, (2, 1, 0)).astype(np.uint8))
    assert d["mr"].min() == -3.0 and d["mask"].any()
ok("reader: (Z,Y,X)=(N,352,576), LR axis last, mask == MRI > -2.999, background -3")

# 2 --- v4 MRI normalisation is affine invariant -> identical for z-scored and (hypothetical) raw intensities
d = read_case(probe, IDS[0])
a, _ = mr_to_norm(d["mr"], d["mask"])
b, _ = mr_to_norm(d["mr"] * 137.0 + 2000.0, d["mask"])
assert np.abs(a - b).max() < 1e-4 and a.min() >= -1 and a.max() <= 1
ok(f"mr_to_norm affine-invariant (max diff {np.abs(a - b).max():.1e}); output range [{a.min():.2f}, {a.max():.2f}], background {a[d['mask'] == 0].mean():.3f}")

# 3 --- padding geometry for the native grid
p, hw = pad_to_multiple(a[:3], 256, -1.0)
assert p.shape == (3, 512, 768) and hw == (352, 576) and np.array_equal(common.crop_back(p, hw), a[:3])
ok("pad_to_multiple: 352x576 -> 512x768 and exact crop back")

# 4 --- scorer builds the same arrays as notebook 04's 3D export (code copied from the notebook cell)
nb = json.load(open(nbpath))
src13 = "".join(next(c["source"] for c in nb["cells"] if c["cell_type"] == "code" and "def crop_box" in "".join(c["source"])))
assert "CROP_MARGIN, CROP_MULTIPLE = 16, 32" in src13
for pid in IDS:
    mri_img, ct_img = nib.load(f"{probe}/{pid}_MRI.nii.gz"), nib.load(f"{probe}/{pid}_CT.nii.gz")
    m = mri_img.get_fdata(dtype=np.float32); c = ct_img.get_fdata(dtype=np.float32)
    body = m > (-3.0 + 1e-3)
    x0, x1, y0, y1 = S.crop_box(body.any(axis=2), m.shape[:2])
    tr = lambda arr: np.ascontiguousarray(np.transpose(arr[x0:x1, y0:y1], (2, 0, 1)))                       # notebook: tr
    ct_nb = tr(np.round(np.clip(c, -1024.0, 3000.0))).astype(np.int16)                                      # notebook: ct_c
    with tempfile.TemporaryDirectory() as t:
        d = read_case(probe, pid)
        write_like(np.clip(d["ct"], -1024, 3000).round().astype(np.int16), d["ct_img"], f"{t}/{pid}.nii.gz")   # perfect prediction, written like infer.py
        gt, mask, pred = S.reference_arrays(f"{probe}/{pid}_MRI.nii.gz", f"{probe}/{pid}_CT.nii.gz", f"{t}/{pid}.nii.gz")
    assert np.array_equal(gt, ct_nb.astype(np.float32)) and np.array_equal(mask, tr(body))
    assert np.array_equal(pred, gt), "write_like -> scorer axis order mismatch"
    r = S.metrics(gt, pred, mask)
    assert r["mae_hu"] == 0 and r["ssim"] > 0.999999, r
ok("scorer: reference CT / mask / crop identical to the notebook export; perfect prediction written by write_like scores MAE 0, SSIM 1")

# 5 --- scorer metric functions are the notebook's (exec the notebook source and compare numerically)
ns = {"np": np, "math": math, "structural_similarity": S.structural_similarity, "CT_HU_MIN": -1024.0, "CT_HU_MAX": 3000.0}
cell16 = "".join(next(c["source"] for c in nb["cells"] if c["cell_type"] == "code" and "EVAL_TISSUE =" in "".join(c["source"])))
cell21 = "".join(next(c["source"] for c in nb["cells"] if c["cell_type"] == "code" and "def masked_ssim" in "".join(c["source"])))
ns["DATA_RANGE"] = 4024.0
exec("EVAL_TISSUE = {'air': (-np.inf, -200), 'soft': (-200, 250), 'bone': (250, np.inf)}", ns)
exec(cell21[cell21.index("def masked_ssim"):cell21.index("def save_nifti")], ns)
rng = np.random.default_rng(1)
gt, mask, pred = S.reference_arrays(f"{probe}/{IDS[1]}_MRI.nii.gz", f"{probe}/{IDS[1]}_CT.nii.gz", None) if False else (None, None, None)
d = read_case(probe, IDS[1])
with tempfile.TemporaryDirectory() as t:
    noisy = np.clip(d["ct"] + rng.normal(0, 60, d["ct"].shape) + 25, -1024, 3000).round().astype(np.int16)
    write_like(noisy, d["ct_img"], f"{t}/p.nii.gz")
    gt, mask, pred = S.reference_arrays(f"{probe}/{IDS[1]}_MRI.nii.gz", f"{probe}/{IDS[1]}_CT.nii.gz", f"{t}/p.nii.gz")
mine, theirs = S.metrics(gt, pred, mask), ns["metrics"](gt, pred, mask)
for k in theirs:
    assert math.isclose(mine[k], theirs[k], rel_tol=1e-9, abs_tol=1e-9), (k, mine[k], theirs[k])
ok(f"metrics identical to the notebook's functions (MAE {mine['mae_hu']:.3f}, SSIM {mine['ssim']:.4f}, bone {mine['mae_bone_hu']:.2f})")

# 6 --- window effect: what clipping the CT at 2000 HU (v4) instead of 3000 HU costs by itself
for pid in IDS:
    d = read_case(probe, pid)
    g = np.round(np.clip(d["ct"], -1024, 3000))[d["mask"] > 0]
    floor = np.abs(np.clip(g, -1024, 2000) - g).mean()
    print(f"     {pid}: MAE floor of a perfect prediction clipped at 2000 HU = {floor:.4f} HU ({(g > 2000).sum()} body voxels > 2000 HU)")
ok("clip-2000 floor measured (printed above)")

# 7 --- cache signature depends on the HU window and the slice threshold
import hashlib  # noqa: E402
with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
    f.write("patient_id,centre,split\nA,A,train\n")
sig = common.preprocess_signature("native_crop", f.name)
assert len(sig) == 16
ok(f"preprocess signature {sig} (HU_MAX={common.HU_MAX}, MIN_MASK_FRAC={common.MIN_MASK_FRAC})")
print("ALL ADAPTER CHECKS PASSED")
