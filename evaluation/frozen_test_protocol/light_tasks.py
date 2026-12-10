"""Tasks 1-4 (light, CSV/JSON only). Validation data only; reads existing files, writes under paper_v1."""
import json, shutil, os
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/path/to/project"
Q = f"{R}/work_v4/v6_hu2000_e80"
S = f"{R}/score_all_26nov"
O = f"{R}/paper_v1"
os.makedirs(f"{O}/logs", exist_ok=True)
out = {}

# ---- Task 1
sel = json.load(open(f"{Q}/results/blend/selection.json"))
s = sel["selected"]
row = [v for v in sel["val_table"].values() if json.loads(v["cand"]) == s]
out["task1"] = {"selected": s, "val_mae_selection_json": row[0]["mae"] if row else None,
                "n_candidates": len(sel["val_table"])}

# ---- Task 2
a = pd.read_csv(f"{S}/val_all/per_patient_kunet.csv")
b = pd.read_csv(f"{S}/val_all/per_patient_unetpp5_1slice.csv")
m = a.merge(b, on=["id", "centre"], suffixes=("_k", "_d1"))
assert len(m) == 34, len(m)
rows = []
for k in ["mae", "mae_bone", "bone_hd95_mm"]:
    x = m[[f"{k}_k", f"{k}_d1"]].dropna()
    d = (x[f"{k}_d1"] - x[f"{k}_k"]).to_numpy()
    rng = np.random.default_rng(0)
    bm = d[rng.integers(0, len(d), (10000, len(d)))].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    p = stats.wilcoxon(d, alternative="two-sided").pvalue
    rows.append({"metric": k, "n": len(d), "kunet_mean": x[f"{k}_k"].mean(), "unetpp_d1_mean": x[f"{k}_d1"].mean(),
                 "mean_diff_d1_minus_kunet": d.mean(), "ci95_lo": lo, "ci95_hi": hi,
                 "wilcoxon_p_uncorrected_post_hoc": p, "n_d1_better": int((d < 0).sum()),
                 "n_kunet_better": int((d > 0).sum()), "n_tie": int((d == 0).sum())})
t2 = pd.DataFrame(rows)
t2.to_csv(f"{O}/paired_kunet_vs_unetpp_d1.csv", index=False)
out["task2"] = t2.round(4).to_dict("records")

# ---- Task 3
RUNS = ["unet8_rec", "kunet_rec", "unetpp_d1", "unetpp_25d5", "unetpp_25d5_s43", "unetpp_25d5_bw"]
LAB = {"unet8_rec": "U-Net 54M", "kunet_rec": "U-Net 11M", "unetpp_d1": "UNet++ 1-slice",
       "unetpp_25d5": "UNet++ 2.5D (s42)", "unetpp_25d5_s43": "UNet++ 2.5D (s43)",
       "unetpp_25d5_bw": "UNet++ 2.5D bone-w. ×2"}
OI = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]
LS = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]
H, ctab, notes = {}, [], []
for r in RUNS:
    src = f"{Q}/runs/{r}_full/logs/history_unet.csv"
    dst = f"{O}/logs/history_{r}.csv"
    shutil.copy2(src, dst)
    h = pd.read_csv(src)
    H[r] = h
    ep = h["epoch"].to_numpy()
    restarted = (np.diff(ep) <= 0).any() or not np.array_equal(ep, np.arange(1, len(ep) + 1))
    if restarted or len(h) != 80:
        notes.append(f"{r}: epochs not 1..80 contiguous (rows={len(h)})")
    best_rows = h[h["best"] == 1]
    sel_ep = int(best_rows["epoch"].iloc[-1])
    vmin_ep = int(h.loc[h["val_mae_hu"].idxmin(), "epoch"])
    if sel_ep != vmin_ep:
        notes.append(f"{r}: last best-flag epoch {sel_ep} != argmin val_mae epoch {vmin_ep}")
    ctab.append({"run": r, "source": src, "n_epochs": len(h), "restart_detected": bool(restarted),
                 "selected_epoch": sel_ep,
                 "val_mae_hu_at_selected": float(h.loc[h.epoch == sel_ep, "val_mae_hu"].iloc[0]),
                 "val_mae_hu_last": float(h["val_mae_hu"].iloc[-1]),
                 "train_l1_last": float(h["train_l1"].iloc[-1]),
                 "mean_epoch_sec": float(h["epoch_sec"].mean()),
                 "loss": "L1, bone voxels weighted x2" if r.endswith("_bw") else "L1"})
ct = pd.DataFrame(ctab)
ct.to_csv(f"{O}/curves_table.csv", index=False)
out["task3"] = {"table": ct.drop(columns="source").round(4).to_dict("records"), "notes": notes or ["none"]}

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 2, figsize=(12.2 / 2.54, 5.6 / 2.54), constrained_layout=True)
for i, r in enumerate(RUNS):
    h, se = H[r], int(ct.loc[ct.run == r, "selected_epoch"].iloc[0])
    kw = dict(color=OI[i], ls=LS[i], lw=1.0)
    ax[0].plot(h.epoch, h.train_l1, label=LAB[r], **kw)
    ax[1].plot(h.epoch, h.val_mae_hu, **kw)
    for a_, col in ((ax[0], "train_l1"), (ax[1], "val_mae_hu")):
        a_.plot(se, h.loc[h.epoch == se, col].iloc[0], marker="o", ms=3.5, mfc=OI[i], mec="black", mew=0.5,
                ls="none", zorder=5)
ax[0].set_yscale("log")
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Training loss (L1, normalised units)")
ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Validation-slice MAE (HU)")
lo = min(H[r].val_mae_hu.min() for r in RUNS)
ax[1].set_ylim(lo - 2, lo + 30)
ax[0].set_title("a  Training loss", loc="left", fontsize=7); ax[1].set_title("b  Validation MAE", loc="left", fontsize=7)
ax[0].legend(frameon=False, handlelength=2.6, loc="upper right")
for a_ in ax: a_.grid(alpha=0.3, lw=0.4)
fig.savefig(f"{O}/fig3_curves.pdf"); fig.savefig(f"{O}/fig3_curves.png", dpi=300)
open(f"{O}/fig3_caption.txt", "w").write(
    "Figure 3. Training curves of the six 80-epoch runs. (a) Training loss (L1 on normalised CT, log scale) per epoch. "
    "(b) Mean absolute error (HU) on the validation slices per epoch (y-axis clipped at the best value + 30 HU). "
    "Circles mark the epoch whose checkpoint was kept (lowest validation-slice MAE). "
    "The bone-weighted run (UNet++ 2.5D bone-w. x2) was trained with an L1 loss in which bone voxels are weighted x2, "
    "so its training loss is not on the same scale as the other runs. Validation-slice MAE is the in-training metric "
    "and differs from the 3D per-patient body MAE in the results table.\n")

# ---- Task 4
keys = {"python": "python", "pytorch": "torch", "cuda": "cuda_runtime", "cudnn": "cudnn", "gpu": "gpu"}
vt = []
for r in RUNS:
    mj = json.load(open(f"{Q}/runs/{r}_full/run_meta.json"))
    flat = dict(mj); flat.update(mj.get("run_info", {}))
    rec = {"run": r}
    for k, src in keys.items():
        cands = [kk for kk in flat if kk.lower() == src or (k == "cudnn" and "cudnn" in kk.lower())]
        rec[k] = flat[cands[0]] if cands else "ABSENT"
    rec["nvidia_driver"] = flat.get("nvidia_driver", "ABSENT"); rec["host"] = flat.get("host", "ABSENT")
    vt.append(rec)
vt = pd.DataFrame(vt)
vt.to_csv(f"{O}/versions_table.csv", index=False)
diff = {c: sorted(vt[c].astype(str).unique()) for c in vt.columns if c != "run" and vt[c].astype(str).nunique() > 1}
out["task4"] = {"table": vt.to_dict("records"), "fields_differing": diff,
                "absent": sorted({k for k in keys if (vt[k] == "ABSENT").any()})}
json.dump(out, open(f"{O}/light_tasks_out.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
