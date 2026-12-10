"""Train model A (U-Net, L1 only) or model B (Pix2Pix, adv + 100*L1) with the same generator.

Checkpoint selection: lowest validation MAE in HU inside the body mask (after inverting the
[-1,1] scaling), computed on the 256x256 validation slices. Early stopping on the same metric.

Usage:
  python mri2ct/train.py --config configs/synthrad_hn.yaml --model unet
  python mri2ct/train.py --config configs/synthrad_hn.yaml --model pix2pix
  smoke test: add  --smoke  (2 train + 1 val case, 1 epoch, small batch; times one epoch)
  isolated run: add  --run_id P1  -> everything goes to runs/P1/{checkpoints,logs,run_meta.json,config.yaml}
spatial_mode (config key, default resize256 = original behaviour): native_crop trains on random 256x256 crops
of the original 1 mm grid and validates on whole padded slices (see dataset.py / common.py).
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from common import HU_RANGE, file_sha256, get_device, get_spatial_mode, seed_everything, seed_worker
from dataset import ShapeBatchSampler, SliceDataset
from models import PatchGANDiscriminator, UNetGenerator, count_params, init_weights
from archs import build_generator
from slab import in_slices_of


@torch.no_grad()
def val_mae_hu(gen, loader, device):
    """Mean absolute error in HU inside the body mask over all validation voxels."""
    gen.eval()
    abs_sum, n_vox = 0.0, 0
    for mr, ct, mask, _, _ in loader:
        mr, ct, mask = mr.to(device), ct.to(device), mask.to(device)
        pred = gen(mr)
        err = (pred - ct).abs() * (HU_RANGE / 2.0)  # [-1,1] difference -> HU
        abs_sum += float((err * mask).sum())
        n_vox += float(mask.sum())
    gen.train()
    return abs_sum / max(n_vox, 1.0)


_BONE_THR = []


def bone_threshold():
    """300 HU in the [-1, 1] CT scaling (computed once)."""
    if not _BONE_THR:
        from common import ct_to_norm
        _BONE_THR.append(float(ct_to_norm(np.array([300.0]))[0]))
    return _BONE_THR[0]


def weighted_l1(pred, target, bone_weight):
    """L1 with weight `bone_weight` on voxels whose TARGET CT is > 300 HU (bone), 1 elsewhere; normalised by the mean weight
    so the loss scale stays comparable to plain L1."""
    w = 1.0 + (bone_weight - 1.0) * (target > bone_threshold()).float()
    return ((pred - target).abs() * w).mean() / w.mean()


class EMA:
    """Exponential moving average of the generator (parameters AND float buffers); used for validation and best_gen.pt."""

    def __init__(self, model, decay):
        import copy
        self.decay, self.n = decay, 0
        self.model = copy.deepcopy(model).eval()
        for q in self.model.parameters():
            q.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))  # warm-up: early steps track the live weights
        ms = model.state_dict()
        for k, v in self.model.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(ms[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(ms[k])


def _cmd(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True, timeout=20).strip()
    except Exception as e:  # noqa: BLE001 - metadata only, never fail the run
        return f"unavailable ({type(e).__name__})"


def write_run_meta(run_dir, args, cfg, mode, extra):
    os.makedirs(run_dir, exist_ok=True)
    shutil.copy(args.config, os.path.join(run_dir, "config.yaml"))
    meta = {"cmdline": " ".join(sys.argv), "cwd": os.getcwd(), "spatial_mode": mode,
            "git_commit": _cmd("git rev-parse HEAD"), "git_status_short": _cmd("git status --short | head -20"),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "nvidia_driver": _cmd("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "python": sys.version.split()[0], "host": _cmd("hostname"),
            "split_sha256": file_sha256(cfg["paths"]["split"]), "config_sha256": file_sha256(args.config),
            "started": time.strftime("%F %T")}
    meta.update(extra)
    json.dump(meta, open(os.path.join(run_dir, "run_meta.json"), "w"), indent=1)


def masked_l1(pred, target, mask):
    """L1 averaged over body voxels only (mask > 0). Used when train.loss_mask == "body"."""
    m = mask.float()
    return ((pred - target).abs() * m).sum() / m.sum().clamp(min=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synthrad_hn.yaml")
    ap.add_argument("--model", choices=["unet", "pix2pix"], required=True)
    ap.add_argument("--epochs", type=int, default=None, help="override config epochs")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--hours", type=float, default=None,
                    help="wall-clock budget for this model; stops before an epoch that would exceed it")
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--run_id", default=None,
                    help="write checkpoints/logs/metadata to runs/<run_id>/ instead of the config paths")
    ap.add_argument("--val_batch_size", type=int, default=None,
                    help="validation batch size only (default: train.val_batch_size or the training batch size)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    seed_everything(cfg["seed"])
    device = get_device()
    tr = cfg["train"]
    epochs = args.epochs or tr["epochs"]
    bs = args.batch_size or tr["batch_size"]
    run = f"{args.model}{'_smoke' if args.smoke else ''}"
    mode = get_spatial_mode(cfg)
    n_in = in_slices_of(cfg)  # model.in_slices: 1 = 2-D (default); 3, 5 = 2.5D (adjacent slices as input channels)
    if n_in > 1 and mode != "native_crop":
        raise SystemExit("model.in_slices > 1 (2.5D) is only implemented for spatial_mode: native_crop")
    if n_in > 1 and args.model != "unet":
        raise SystemExit("model.in_slices > 1 (2.5D) is only implemented for --model unet (L1 only, no discriminator)")
    ck_dir = os.path.join(cfg["paths"]["checkpoints"], run)
    log_dir = cfg["paths"]["logs"]
    run_dir = None
    if args.run_id:
        run_dir = os.path.join("runs", args.run_id)
        ck_dir, log_dir = os.path.join(run_dir, "checkpoints", run), os.path.join(run_dir, "logs")
    os.makedirs(ck_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    test_cases = pd.read_csv(cfg["paths"]["split"]).query("split == 'test'").patient_id.tolist()
    kw = dict(data_dir=cfg["paths"]["data"], split_csv=cfg["paths"]["split"], forbidden_cases=test_cases)
    if mode != "resize256":
        kw["spatial_mode"] = mode
    if n_in > 1:
        kw["in_slices"] = n_in
    train_ds = SliceDataset(split="train", augment=True, max_cases=2 if args.smoke else None, **kw)
    val_ds = SliceDataset(split="val", augment=False, max_cases=1 if args.smoke else None, **kw)
    g = torch.Generator().manual_seed(cfg["seed"])
    nw = 0 if args.smoke else tr["num_workers"]
    train_dl = DataLoader(train_ds, bs, shuffle=True, num_workers=nw, worker_init_fn=seed_worker,
                          generator=g, drop_last=True, pin_memory=device.type == "cuda")
    vbs = args.val_batch_size or tr.get("val_batch_size") or bs
    if mode == "native_crop":  # whole padded slices: batch by identical shape, smaller batch is allowed
        val_dl = DataLoader(val_ds, batch_sampler=ShapeBatchSampler(val_ds, vbs), num_workers=nw)
    else:
        val_dl = DataLoader(val_ds, bs, shuffle=False, num_workers=nw)

    gen = build_generator(cfg).to(device)
    gen.apply(init_weights)
    opt_g = torch.optim.Adam(gen.parameters(), lr=tr["lr"], betas=tuple(tr["betas"]))
    l1 = nn.L1Loss()
    loss_mask = tr.get("loss_mask", "none")          # "none" = historical L1 over the whole crop | "body" = L1 inside the body mask only
    if loss_mask not in ("none", "body"):
        raise SystemExit(f"unknown train.loss_mask {loss_mask!r} (use none | body)")
    bone_weight = float(tr.get("bone_weight", 1.0))   # 1 = plain L1 | >1 = extra weight on target voxels > 300 HU
    if bone_weight != 1.0 and loss_mask != "none":
        raise SystemExit("train.bone_weight != 1 cannot be combined with train.loss_mask: body (keep one factor per run)")
    lr_schedule = tr.get("lr_schedule", "none")        # none | cosine (per-epoch, T_max = epochs, eta_min = train.lr_min)
    if lr_schedule not in ("none", "cosine"):
        raise SystemExit(f"unknown train.lr_schedule {lr_schedule!r} (use none | cosine)")
    ema_decay = float(tr.get("ema_decay", 0.0))        # 0 = off
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs, eta_min=float(tr.get("lr_min", 1e-6)))
             if lr_schedule == "cosine" else None)
    ema = EMA(gen, ema_decay) if ema_decay > 0 else None
    disc = opt_d = None
    if args.model == "pix2pix":
        disc = PatchGANDiscriminator().to(device)
        disc.apply(init_weights)
        opt_d = torch.optim.Adam(disc.parameters(), lr=tr["lr"], betas=tuple(tr["betas"]))
        bce = nn.BCEWithLogitsLoss()
    use_amp = device.type == "cuda" and tr.get("amp", True)
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)

    info = {"run": run, "device": str(device), "seed": cfg["seed"], "batch_size": bs, "epochs": epochs,
            "train_slices": len(train_ds), "val_slices": len(val_ds), "train_cases": len(train_ds.cases),
            "val_cases": len(val_ds.cases), "gen_params": count_params(gen),
            "disc_params": count_params(disc) if disc else 0, "amp": use_amp}
    if mode == "native_crop":  # known confound: crops change how much background the L1 sees
        info["spatial_mode"] = mode
        info["mean_body_fraction_train_crops"] = train_ds.body_fraction()
        info["val_batch_size"] = vbs
    if n_in > 1:  # share of non-centre input slices that were substituted because the neighbour is not in the cache
        info["in_slices"] = n_in
        info["neighbour_substitution_rate_train"] = round(train_ds.substitution_rate(), 4)
        info["neighbour_substitution_rate_val"] = round(val_ds.substitution_rate(), 4)
    if loss_mask != "none":
        info["loss_mask"] = loss_mask
    if bone_weight != 1.0:
        info["bone_weight"] = bone_weight
    if sched is not None:
        info["lr_schedule"] = lr_schedule
    if ema is not None:
        info["ema_decay"] = ema_decay
    print(json.dumps(info), flush=True)
    json.dump(info, open(os.path.join(ck_dir, "run_info.json"), "w"), indent=1)
    if run_dir:
        write_run_meta(run_dir, args, cfg, mode, {"run_info": info})

    hist_path = os.path.join(log_dir, f"history_{run}.csv")
    fields = ["epoch", "train_l1", "train_g_adv", "train_d", "val_mae_hu", "epoch_sec", "best"]
    with open(hist_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    best, bad_epochs, lam = float("inf"), 0, tr["l1_lambda"]
    t_start, budget = time.time(), (args.hours or tr.get("hours_per_model") or 1e9) * 3600
    for ep in range(1, epochs + 1):
        t0 = time.time()
        s_l1 = s_adv = s_d = 0.0
        nb = 0
        for mr, ct, mask, _, _ in train_dl:
            mr, ct = mr.to(device, non_blocking=True), ct.to(device, non_blocking=True)
            if loss_mask == "body":
                mask = mask.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=use_amp):
                fake = gen(mr)
            if disc is not None:
                # --- discriminator step
                with torch.autocast(device.type, enabled=use_amp):
                    d_real = disc(mr, ct)
                    d_fake = disc(mr, fake.detach())
                    loss_d = 0.5 * (bce(d_real, torch.ones_like(d_real)) + bce(d_fake, torch.zeros_like(d_fake)))
                opt_d.zero_grad(set_to_none=True)
                scaler_d.scale(loss_d).backward()
                scaler_d.step(opt_d)
                scaler_d.update()
                s_d += loss_d.item()
            # --- generator step
            with torch.autocast(device.type, enabled=use_amp):
                if loss_mask != "none":
                    loss_l1 = masked_l1(fake.float(), ct, mask)
                elif bone_weight != 1.0:
                    loss_l1 = weighted_l1(fake.float(), ct, bone_weight)
                else:
                    loss_l1 = l1(fake.float(), ct)
                if disc is not None:
                    d_fake = disc(mr, fake)
                    loss_adv = bce(d_fake, torch.ones_like(d_fake))
                    loss_g = loss_adv + lam * loss_l1
                    s_adv += loss_adv.item()
                else:
                    loss_g = loss_l1
            opt_g.zero_grad(set_to_none=True)
            scaler_g.scale(loss_g).backward()
            scaler_g.step(opt_g)
            scaler_g.update()
            if ema is not None:
                ema.update(gen)
            s_l1 += loss_l1.item()
            nb += 1
        ev = ema.model if ema is not None else gen
        mae = val_mae_hu(ev, val_dl, device)
        dt = time.time() - t0
        is_best = mae < best
        if is_best:
            best, bad_epochs = mae, 0
            torch.save({"epoch": ep, "gen": ev.state_dict(), "val_mae_hu": mae, "cfg": cfg, "model": args.model},
                       os.path.join(ck_dir, "best_gen.pt"))
        else:
            bad_epochs += 1
        torch.save({"epoch": ep, "gen": gen.state_dict(), "ema": ema.model.state_dict() if ema else None,
                    "opt_g": opt_g.state_dict(),
                    "disc": disc.state_dict() if disc else None,
                    "opt_d": opt_d.state_dict() if opt_d else None, "best": best},
                   os.path.join(ck_dir, "last.pt"))
        if sched is not None:
            sched.step()
        row = [ep, s_l1 / max(nb, 1), s_adv / max(nb, 1), s_d / max(nb, 1), mae, round(dt, 1), int(is_best)]
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"epoch {ep}/{epochs}  L1 {row[1]:.4f}  adv {row[2]:.3f}  D {row[3]:.3f}  "
              f"val MAE {mae:.1f} HU  ({dt:.0f}s){'  *best*' if is_best else ''}", flush=True)
        elapsed = time.time() - t_start
        if elapsed + dt > budget:
            print(f"time budget reached after epoch {ep} ({elapsed / 3600:.2f} h)")
            break
        if bad_epochs >= tr["patience"]:
            print(f"early stopping at epoch {ep} (no val improvement for {tr['patience']} epochs)")
            break
    if device.type == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
    print(f"done. best val MAE {best:.2f} HU -> {os.path.join(ck_dir, 'best_gen.pt')}")


if __name__ == "__main__":
    main()
