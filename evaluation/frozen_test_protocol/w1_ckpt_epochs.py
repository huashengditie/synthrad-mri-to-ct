"""Read-only: print epoch counters stored in the w1 nnU-Net checkpoints (no file is modified)."""
import torch, os, sys, datetime
D = "/path/to/project/winner_nnsyn/w1/nnUNet_results/Dataset960_task1_mri2ct_HN/nnUNetTrainerMRCT_loss_masked_ep300__nnUNetResEncUNetLPlans__3d_fullres/fold_0"
for f in ("checkpoint_final.pth", "checkpoint_best.pth", "checkpoint_latest.pth"):
    p = os.path.join(D, f)
    c = torch.load(p, map_location="cpu", weights_only=False)
    lg = c.get("logging", {}) or {}
    ema = lg.get("ema_fg_dice") or lg.get("ema_mse") or []
    print(f, "mtime", datetime.datetime.fromtimestamp(os.path.getmtime(p)), "current_epoch", c.get("current_epoch"),
          "trainer", c.get("trainer_name"), "best_ema", c.get("_best_ema"), "logging_keys", list(lg)[:8],
          "n_logged_epochs", {k: len(v) for k, v in lg.items()} if lg else None, flush=True)
