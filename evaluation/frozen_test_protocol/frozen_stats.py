#!/usr/bin/env python3
"""Statistics of the frozen evaluation (FREEZE.md). Reads the outputs of run_frozen.sh in DIR; writes DIR/stats_*.csv
and DIR/RESULTS.md. Primary: blend vs unet8 on body MAE. Secondary (Holm over 5): unet8->kunet->unetpp5->unetpp5_tta->ens3->blend."""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats

D = sys.argv[1]
MODELS = ["unet8", "kunet", "unetpp5_1slice", "unetpp5", "unetpp5_s43", "unetpp5_bw2", "unetpp5_tta",
          "unetpp5_bw2_tta", "ens3", "blend"]
V = pd.concat([pd.read_csv(f"{D}/scorer/per_patient_{m}.csv") for m in MODELS])
OF = pd.concat([pd.read_csv(f"{D}/official/official_{m}.csv").assign(run=m) for m in MODELS])
EX = pd.read_csv(f"{D}/extra/extra_metrics_per_patient.csv").rename(columns={"model": "run", "mae": "mae_extra"})
df = V.merge(OF[["id", "run", "psnr", "ms_ssim", "mae"]].rename(columns={"mae": "mae_official"}), on=["id", "run"]) \
      .merge(EX[["id", "run", "mae_extra", "mse", "ssim", "lpips"]], on=["id", "run"])
n_exp = V.groupby("run").size()
assert (df.groupby("run").size() == n_exp).all(), "merge lost patients"
assert (df["mae"] - df["mae_extra"]).abs().max() < 1e-3, "extra-metrics MAE differs from scorer MAE"
df.to_csv(f"{D}/all_metrics_per_patient.csv", index=False)
MET = ["mae", "mae_bone", "mae_soft", "mae_air", "bone_dice", "bone_hd95_mm", "psnr", "ms_ssim", "mae_official",
       "mse", "ssim", "lpips"]
g = df.groupby("run")[MET]
summ = pd.concat({"mean": g.mean(), "sd": g.std(ddof=1)}, axis=1).reindex(MODELS)
summ.columns = [f"{b}_{a}" for a, b in summ.columns]
summ = summ[[f"{m}_{s}" for m in MET for s in ("mean", "sd")]]
summ.insert(0, "n", df.groupby("run").size().reindex(MODELS))
cen = df.pivot_table(index="run", columns="centre", values="mae", aggfunc="mean").reindex(MODELS).add_prefix("mae_")
cn = df[df.run == "blend"].groupby("centre").size()
summ = summ.join(cen)
summ.to_csv(f"{D}/stats_summary.csv")


def paired(p, t, k="mae"):
    a = df[df.run == p].set_index("id")[k]; b = df[df.run == t].set_index("id")[k]
    d = (b - a.loc[b.index]).dropna().to_numpy()
    rng = np.random.default_rng(0)
    bm = d[rng.integers(0, len(d), (10000, len(d)))].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return {"reference": p, "candidate": t, "metric": k, "n": len(d), "mean_diff_cand_minus_ref": d.mean(),
            "ci95_lo": lo, "ci95_hi": hi, "wilcoxon_p": stats.wilcoxon(d, alternative="two-sided").pvalue,
            "n_candidate_better": int((d < 0).sum()), "n_ref_better": int((d > 0).sum()), "n_tie": int((d == 0).sum())}


prim = pd.DataFrame([paired("unet8", "blend")]); prim["role"] = "PRIMARY"
steps = [("unet8", "kunet"), ("kunet", "unetpp5"), ("unetpp5", "unetpp5_tta"), ("unetpp5_tta", "ens3"), ("ens3", "blend")]
sec = pd.DataFrame([paired(a, b) for a, b in steps])
p = sec["wilcoxon_p"].to_numpy(); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
for i, j in enumerate(o):
    run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
sec["p_holm"] = adj; sec["role"] = "secondary (Holm over 5 steps)"
pd.concat([prim, sec]).to_csv(f"{D}/stats_paired.csv", index=False)
with open(f"{D}/RESULTS.md", "w") as f:
    f.write(f"# Frozen evaluation results ({D})\n\nPatients per centre: {cn.to_dict()}\n\n## Per model (mean, SD)\n\n")
    f.write(summ.round(4).to_markdown() + "\n\n## Primary (BLEND minus U-Net 54M, body MAE)\n\n")
    f.write(prim.to_markdown(index=False, floatfmt=".4g") + "\n\n## Secondary sequential steps (Holm-corrected)\n\n")
    f.write(sec.to_markdown(index=False, floatfmt=".4g") + "\n")
print(open(f"{D}/RESULTS.md").read())
