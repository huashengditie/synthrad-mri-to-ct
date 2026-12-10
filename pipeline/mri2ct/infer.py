"""Predict synthetic CT for every slice of every test patient and write HU volumes in the
original geometry (same size / spacing / origin / direction as the real CT).

Usage:
  python mri2ct/infer.py --config configs/synthrad_hn.yaml --model unet
  python mri2ct/infer.py --config configs/synthrad_hn.yaml --model pix2pix
  python mri2ct/infer.py --config configs/native_crop256.yaml --model unet     (spatial_mode native_crop: no resize)
  add --split val --checkpoint <ckpt> --out_dir <dir> to predict another split / checkpoint / folder.
Output: results/predictions/<model>/<case>.nii.gz  (int16 HU, affine of the real CT)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

import nibabel as nib

from common import (HU_MAX, HU_MIN, MIN_MASK_FRAC, PAD_MULT, crop_back, from_model_grid, get_device, get_spatial_mode,
                    mr_to_norm, norm_to_ct, pad_to_multiple, read_case, to_model_grid, write_like)
from models import UNetGenerator
from archs import build_generator
from slab import in_slices_of, slab_table


@torch.no_grad()
def predict_volume(gen, mr_vol, mask_vol, device, batch=32):
    mr_n, _ = mr_to_norm(mr_vol, mask_vol)
    grid = to_model_grid(mr_n, "bilinear", -1.0)                       # (Z, 256, 256)
    out = np.empty_like(grid)
    for i in range(0, len(grid), batch):
        x = torch.from_numpy(grid[i:i + batch])[:, None].to(device)
        out[i:i + batch] = gen(x)[:, 0].float().cpu().numpy()
    pred_n = from_model_grid(out, mr_vol.shape[1:])                      # back to (Z, H, W)
    return np.clip(norm_to_ct(pred_n), HU_MIN, HU_MAX)


@torch.no_grad()
def predict_volume_native(gen, mr_vol, mask_vol, device, batch=4, n_in=1, tta=False, fill_outside=False):
    """spatial_mode=native_crop: no resize. Pad each axial slice (bottom/right, -1) to a multiple of 256,
    predict, crop back to the original H x W. Output grid == input grid (checked).
    n_in > 1 (2.5D): the input of slice z is the n_in adjacent slices z-h..z+h (slab.py, same rule as training).
    tta=True: average the prediction with the prediction on the left-right flipped MRI (flipped back).
    fill_outside=True: voxels outside the body mask are set to HU_MIN (-1024)."""
    mr_n, _ = mr_to_norm(mr_vol, mask_vol)
    table = slab_table(mask_vol, n_in, MIN_MASK_FRAC) if n_in > 1 else None   # (Z, n_in) z indices

    def run(arr):
        padded, hw = pad_to_multiple(arr, PAD_MULT, -1.0)                # (Z, Hp, Wp)
        out = np.empty_like(padded)
        for i in range(0, len(padded), batch):
            if table is None:
                x = torch.from_numpy(np.ascontiguousarray(padded[i:i + batch]))[:, None].to(device)
            else:
                x = torch.from_numpy(np.ascontiguousarray(padded[table[i:i + batch]])).to(device)   # (b, n_in, Hp, Wp)
            out[i:i + batch] = gen(x)[:, 0].float().cpu().numpy()
        return crop_back(out, hw)

    pred_n = run(mr_n)
    if tta:
        pred_n = 0.5 * (pred_n + run(np.ascontiguousarray(mr_n[..., ::-1]))[..., ::-1])
    if pred_n.shape != mr_vol.shape:
        raise RuntimeError(f"native_crop output {pred_n.shape} != input {mr_vol.shape}")
    sct = np.clip(norm_to_ct(pred_n), HU_MIN, HU_MAX)
    if fill_outside:
        sct = np.where(mask_vol > 0, sct, HU_MIN).astype(sct.dtype)
    return sct


def check_geometry(path, ref_img):
    """Read the written volume back and compare size / spacing / origin / direction with the reference CT."""
    img = nib.load(path)
    ok = img.shape == ref_img.shape and np.allclose(img.affine, ref_img.affine, rtol=0, atol=1e-4)
    if not ok:
        raise RuntimeError(f"geometry mismatch for {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synthrad_hn.yaml")
    ap.add_argument("--model", choices=["unet", "pix2pix"], required=True)
    ap.add_argument("--checkpoint", default=None, help="default: checkpoints/<model>/best_gen.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out_dir", default=None, help="default: <paths.predictions>/<model>")
    ap.add_argument("--batch", type=int, default=None, help="slices per forward pass (native_crop default 4)")
    ap.add_argument("--tta", choices=["none", "flip"], default="none", help="flip = average with the left-right flipped prediction (native_crop only)")
    ap.add_argument("--fill_outside", action="store_true", help="set voxels outside the body mask to -1024 HU (native_crop only)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    device = get_device()
    ck = args.checkpoint or os.path.join(cfg["paths"]["checkpoints"], args.model, "best_gen.pt")
    state = torch.load(ck, map_location=device)
    mode = get_spatial_mode(cfg)
    ck_mode = get_spatial_mode(state.get("cfg") or {})
    if ck_mode != mode:
        raise SystemExit(f"checkpoint was trained with spatial_mode={ck_mode} but the config says {mode}")
    n_in, ck_n_in = in_slices_of(cfg), in_slices_of(state.get("cfg") or {})
    if ck_n_in != n_in:
        raise SystemExit(f"checkpoint was trained with model.in_slices={ck_n_in} but the config says {n_in}")
    if n_in > 1 and mode != "native_crop":
        raise SystemExit("model.in_slices > 1 (2.5D) is only implemented for spatial_mode: native_crop")
    gen = build_generator(cfg).to(device)
    gen.load_state_dict(state["gen"])
    gen.eval()
    print(f"loaded {ck} (epoch {state.get('epoch')}, val MAE {state.get('val_mae_hu', float('nan')):.2f} HU) on {device}")

    cases = pd.read_csv(cfg["paths"]["split"]).query("split == @args.split").patient_id.tolist()
    out_dir = args.out_dir or os.path.join(cfg["paths"]["predictions"], args.model)
    timing = []                                   # per-patient model time (no file IO), like inference_s of notebook 04
    for c in tqdm(cases):
        d = read_case(cfg["paths"]["raw_data"], c)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        if mode == "native_crop":
            sct = predict_volume_native(gen, d["mr"], d["mask"], device, args.batch or 4, n_in,
                                        tta=args.tta == "flip", fill_outside=args.fill_outside)
        else:
            if args.tta != "none" or args.fill_outside:
                raise SystemExit("--tta / --fill_outside are only implemented for spatial_mode: native_crop")
            sct = predict_volume(gen, d["mr"], d["mask"], device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timing.append({"patient_id": c, "inference_s": round(time.time() - t0, 3)})
        if sct.shape != d["ct"].shape:
            raise RuntimeError(f"{c}: prediction {sct.shape} != CT {d['ct'].shape}")
        path = os.path.join(out_dir, f"{c}.nii.gz")
        write_like(np.round(sct).astype(np.int16), d["ct_img"], path)
        if mode == "native_crop":
            check_geometry(path, d["ct_img"])
    pd.DataFrame(timing).to_csv(os.path.join(out_dir, "timing.csv"), index=False)
    print(f"wrote {len(cases)} volumes to {out_dir}")


if __name__ == "__main__":
    main()
