"""Preprocess HN cases into 256x256 axial slices for training / validation / test.

Per case (spec §5):
  CT  : clip [-1024, HU_MAX] HU -> [-1, 1]   (HU_MAX = 2000 unless MRI2CT_HU_MAX is set)
  MRI : clip to 0.5-99.5 percentile inside body mask -> [-1, 1]
  slices: axial; pad to square (pad value -1 = air/background), resize to 256 (bilinear images,
          nearest mask). Train/val slices with mask coverage < 5% are dropped (counted).
          Test cases keep ALL slices (inference must cover the whole volume).
Output: data/slices/<case>.npz  with mr, ct (float16), mask (uint8), kept slice indices
        data/meta/<case>.json   original shape / spacing / origin / direction / MRI clip values
        data/preprocess_summary.csv  slices kept/dropped per case and split

float16 storage: max quantisation error in [-1,1] is 2^-11 ~ 0.0005 -> ~0.74 HU; this only
affects training inputs. Evaluation always uses the original int16 CT volumes.

Usage: python mri2ct/preprocess.py --data_dir <DATA_DIR> --split splits/split_seed42.csv --out data
       python mri2ct/preprocess.py ... --spatial_mode native_crop --out data_native_crop --only train,val
         (native_crop: original 1 mm grid kept, npz arrays are (K, H, W) at native size; see CACHE_INFO.json)
"""
import argparse
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from common import (HU_MAX, HU_MIN, IMG_SIZE, MIN_MASK_FRAC, ct_to_norm, file_sha256, mr_to_norm, norm_to_ct,
                    load_json, preprocess_signature, read_case, save_json, to_model_grid)


def process_case(data_dir, case_id, split, out_dir, spatial_mode="resize256", signature=None):
    c = read_case(data_dir, case_id)
    ct_n = ct_to_norm(c["ct"])
    mr_n, (mr_lo, mr_hi) = mr_to_norm(c["mr"], c["mask"])

    # round-trip check of the CT intensity mapping on the original grid
    hu_clip = np.clip(c["ct"], HU_MIN, HU_MAX)
    rt_err = float(np.abs(norm_to_ct(ct_n) - hu_clip).max())

    frac = c["mask"].reshape(c["mask"].shape[0], -1).mean(1)
    keep = np.arange(len(frac)) if split == "test" else np.where(frac >= MIN_MASK_FRAC)[0]

    if spatial_mode == "native_crop":
        # original 1 mm grid, no pad-to-square, no resize; same slice filter / normalisation as resize256
        mr_g, ct_g, mk_g = mr_n[keep], ct_n[keep], c["mask"][keep].astype(np.float32)
    else:
        mr_g = to_model_grid(mr_n[keep], "bilinear", -1.0)
        ct_g = to_model_grid(ct_n[keep], "bilinear", -1.0)
        mk_g = to_model_grid(c["mask"][keep].astype(np.float32), "nearest", 0.0)
    np.savez_compressed(os.path.join(out_dir, "slices", f"{case_id}.npz"),
             mr=mr_g.astype(np.float16), ct=ct_g.astype(np.float16),
             mask=mk_g.astype(np.uint8), slice_idx=keep.astype(np.int32))

    img = c["ct_img"]
    meta = {"case": case_id, "split": split, "shape_zyx": list(c["ct"].shape),
            "spacing_xyz": [float(v) for v in img.header.get_zooms()[:3]], "affine": img.affine.tolist(),
            "mr_clip": [mr_lo, mr_hi],
            "img_size": IMG_SIZE}
    if spatial_mode == "native_crop":
        meta.update({"img_size": None, "spatial_mode": spatial_mode, "preprocess_signature": signature})
    save_json(meta, os.path.join(out_dir, "meta", f"{case_id}.json"))
    return {"patient_id": case_id, "split": split, "n_slices": len(frac),
            "kept": len(keep), "dropped": len(frac) - len(keep),
            "ct_roundtrip_max_abs_err_hu": rt_err, "mr_p0.5": mr_lo, "mr_p99.5": mr_hi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", default="splits/split_seed42.csv")
    ap.add_argument("--out", default="data")
    ap.add_argument("--only", default=None, help="comma-separated splits to process, e.g. test")
    ap.add_argument("--spatial_mode", choices=["resize256", "native_crop"], default="resize256",
                    help="native_crop: keep the original 1 mm grid (no pad-to-square / resize); needs its own --out dir")
    ap.add_argument("--config", default=None, help="config file whose sha256 is recorded in CACHE_INFO.json")
    args = ap.parse_args()
    signature = None
    if args.spatial_mode == "native_crop":
        signature = preprocess_signature(args.spatial_mode, args.split)
        info_path = os.path.join(args.out, "CACHE_INFO.json")
        if os.path.exists(os.path.join(args.out, "slices")) and not os.path.exists(info_path):
            raise SystemExit(f"{args.out} already holds a cache without CACHE_INFO.json (an old resize256 cache?). "
                             "Refusing to mix; pick a new --out directory.")
        if os.path.exists(info_path):
            old = load_json(info_path)
            if old.get("preprocess_signature") != signature:
                raise SystemExit(f"{args.out}/CACHE_INFO.json has a different preprocess_signature; refusing to reuse it.")
    for sub in ("slices", "meta"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    if args.spatial_mode == "native_crop":
        import datetime
        save_json({"spatial_mode": args.spatial_mode, "preprocess_signature": signature,
                   "split_sha256": file_sha256(args.split),
                   "config_path": args.config, "config_sha256": file_sha256(args.config) if args.config else None,
                   "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "storage": "float16 (mr, ct), uint8 (mask)"},
                  info_path)
    sp = pd.read_csv(args.split)
    if args.only:
        sp = sp[sp.split.isin(args.only.split(","))]
    rows = [process_case(args.data_dir, r.patient_id, r.split, args.out, args.spatial_mode, signature)
            for r in tqdm(sp.itertuples(), total=len(sp))]
    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out, "preprocess_summary.csv")
    if args.only and os.path.exists(out_csv):  # merge with previous runs
        old = pd.read_csv(out_csv)
        df = pd.concat([old[~old.patient_id.isin(df.patient_id)], df]).sort_values("patient_id")
    df.to_csv(out_csv, index=False)
    print(df.groupby("split")[["n_slices", "kept", "dropped"]].sum())
    print("max CT round-trip |error| (HU):", df.ct_roundtrip_max_abs_err_hu.max())


if __name__ == "__main__":
    main()
