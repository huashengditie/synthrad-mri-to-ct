"""Score saved synthetic CTs with the scoring of the reference notebook (04), so v4 numbers are directly comparable.

Everything numerical below is copied from notebook 04 (cells "Evaluation and reporting" and "3D export"):
  * reference CT   = round(clip(CT, -1024, 3000)) as int16, evaluated as float32           (notebook: ct_c)
  * scoring region = MRI > -3 + 1e-3  (the body)                                           (notebook: BODY_THR)
  * crop           = body bounding box + 16 voxels, rounded up to a multiple of 32          (notebook: crop_box)
  * metrics        = MAE, ME, RMSE, PSNR (data range 4024 HU), masked SSIM (per axial slice, skimage, SSIM map averaged
                     over body voxels, outside voxels set to -1024), tissue MAE with the notebook's HU classes
                     air < -200 <= soft < 250 <= bone
The prediction is read from <pred_dir>/<id>.nii.gz (int16 HU, written by infer.py / ensemble.py / blend.py) and treated
like the notebook's `unit_to_ct(u)` (float32, clipped to [-1024, 3000]).

Output columns equal runs/<model>/eval_test.csv of the notebook:
  patient_id, group, inference_s, mae_hu, me_hu, rmse_hu, psnr_db, ssim, mae_air_hu, mae_soft_hu, mae_bone_hu

  python mri2ct/score_nb04.py --pred_dir results/predictions/b03/unet --split_csv splits/split_nb04.csv \
      --data_dir <SynthRAD2025> --out results/scores/b03_test.csv [--split test] [--timing a/timing.csv b/timing.csv]
"""
import argparse
import math
import os

import nibabel as nib
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity
from tqdm import tqdm

from common import BODY_THR, case_paths

# ---------------------------------------------------------------- copied from notebook 04
CT_HU_MIN, CT_HU_MAX = -1024.0, 3000.0
DATA_RANGE = CT_HU_MAX - CT_HU_MIN
EVAL_TISSUE = {'air': (-np.inf, -200), 'soft': (-200, 250), 'bone': (250, np.inf)}
CROP_MARGIN, CROP_MULTIPLE = 16, 32


def crop_box(mask_xy, shape_xy):
    """Body bounding box + margin, enlarged to a multiple of CROP_MULTIPLE and kept inside the image."""
    box = []
    for ax, n in enumerate(shape_xy):
        idx = np.where(mask_xy.any(axis=1 - ax))[0]
        lo, hi = max(int(idx.min()) - CROP_MARGIN, 0), min(int(idx.max()) + 1 + CROP_MARGIN, n)
        size = min(int(math.ceil((hi - lo)/CROP_MULTIPLE)*CROP_MULTIPLE), n)
        lo = min(max(lo - (size - (hi - lo))//2, 0), n - size)
        box += [lo, lo + size]
    return box   # [x0, x1, y0, y1]


def masked_ssim(gt, pred, mask):
    g, p = np.where(mask, gt, CT_HU_MIN), np.where(mask, pred, CT_HU_MIN)
    tot = cnt = 0.0
    for z in range(gt.shape[0]):
        mz = mask[z]
        if mz.any():
            _, smap = structural_similarity(g[z], p[z], data_range=DATA_RANGE, full=True)
            tot += smap[mz].sum(); cnt += mz.sum()
    return tot/cnt


def metrics(gt, pred, mask):
    d = pred[mask] - gt[mask]; mse = float(np.mean(d**2))
    r = dict(mae_hu=float(np.mean(np.abs(d))), me_hu=float(np.mean(d)), rmse_hu=math.sqrt(mse),
             psnr_db=10*math.log10(DATA_RANGE**2/max(mse, 1e-8)), ssim=float(masked_ssim(gt, pred, mask)))
    for t, (lo, hi) in EVAL_TISSUE.items():
        sel = mask & (gt >= lo) & (gt < hi)
        r[f'mae_{t}_hu'] = float(np.mean(np.abs(pred[sel] - gt[sel]))) if sel.any() else np.nan
    return r
# ---------------------------------------------------------------- end of copied code


def reference_arrays(mri_path, ct_path, pred_path):
    """The (z, x, y) body-cropped reference CT, body mask and prediction exactly as notebook 04 builds them."""
    mri_img, ct_img = nib.load(mri_path), nib.load(ct_path)
    m = mri_img.get_fdata(dtype=np.float32); c = ct_img.get_fdata(dtype=np.float32)
    p_img = nib.load(pred_path)
    if p_img.shape != ct_img.shape or not np.allclose(p_img.affine, ct_img.affine, rtol=0, atol=1e-4):
        raise ValueError(f"{pred_path}: prediction grid differs from the CT grid")
    p = np.asarray(p_img.dataobj).astype(np.float32)
    body = m > BODY_THR
    x0, x1, y0, y1 = crop_box(body.any(axis=2), m.shape[:2])
    assert body[x0:x1, y0:y1].sum() == body.sum(), 'body mask not fully inside crop'
    tr = lambda a: np.ascontiguousarray(np.transpose(a[x0:x1, y0:y1], (2, 0, 1)))
    gt = tr(np.round(np.clip(c, CT_HU_MIN, CT_HU_MAX))).astype(np.int16).astype(np.float32)
    return gt, tr(body), np.clip(tr(p), CT_HU_MIN, CT_HU_MAX).astype(np.float32)


def read_timing(paths):
    """Sum of the per-patient model times of the given timing.csv files (an ensemble pays for all its members)."""
    tot = None
    for f in paths or []:
        t = pd.read_csv(f).set_index("patient_id").inference_s
        tot = t if tot is None else tot.add(t, fill_value=np.nan)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--split_csv", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--timing", nargs="*", default=None)
    a = ap.parse_args()
    sp = pd.read_csv(a.split_csv)
    sp = sp[sp.split == a.split].sort_values("patient_id")
    timing = read_timing(a.timing)
    rows = []
    for r in tqdm(sp.itertuples(), total=len(sp), desc=f"score {a.pred_dir}"):
        p = case_paths(a.data_dir, r.patient_id)
        gt, mask, pred = reference_arrays(p["mr"], p["ct"], os.path.join(a.pred_dir, f"{r.patient_id}.nii.gz"))
        t = float(timing.get(r.patient_id, np.nan)) if timing is not None else np.nan
        rows.append(dict(patient_id=r.patient_id, group=r.group, inference_s=t, **metrics(gt, pred, mask)))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"[{a.split}] n={len(df)}  MAE {df.mae_hu.mean():.2f} ± {df.mae_hu.std():.2f} HU | bone {df.mae_bone_hu.mean():.2f} | "
          f"soft {df.mae_soft_hu.mean():.2f} | air {df.mae_air_hu.mean():.2f} | PSNR {df.psnr_db.mean():.2f} dB | "
          f"SSIM {df.ssim.mean():.4f}  -> {a.out}")


if __name__ == "__main__":
    main()
