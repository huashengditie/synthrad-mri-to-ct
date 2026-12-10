"""LADDER.md: the six runs as a design ladder on the new data, with a paired test for every step.

  python mri2ct/ladder.py --scores results/scores --out results/compare/LADDER.md

Reads <scores>/<name><suffix>.csv (default suffix _test) (notebook eval_test.csv format, written by score_nb04.py). Every step compares two
sets of predictions of the SAME test patients: delta = candidate - reference (negative MAE delta = candidate better).
Wilcoxon signed-rank (two-sided), Holm correction over the steps (MAE), bootstrap 95 % CI of the median delta
(patients resampled within centre). Single seed per configuration: see the caveats printed at the end.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_nb04 import boot_ci, holm, md_table  # noqa: E402

# (label, candidate, reference)
STEPS = [
    ("1 network size: 54M U-Net -> 11M U-Net",                      "v4_kunet",         "v4_unet8"),
    ("2 architecture: 11M U-Net -> UNet++/ResNet-34, 5 slices",     "v4_unetpp5",       "v4_kunet"),
    ("3 slices: 5 -> 1 (UNet++)",                                   "v4_unetpp1",       "v4_unetpp5"),
    ("4 seed: 42 -> 43 (noise level, same config)",                 "v4_unetpp5_s43",   "v4_unetpp5"),
    ("5 bone weight x2 (UNet++, 5 slices)",                         "v4_unetpp5_bw",    "v4_unetpp5"),
    ("6 flip TTA (UNet++, 5 slices)",                               "v4_unetpp5_tta",   "v4_unetpp5"),
    ("7 ensemble of 3 UNet++ (all TTA) vs one UNet++ 5-slice with TTA",    "v4_ens3",          "v4_unetpp5_tta"),
    ("8 blend ens3 + bone-weighted (alpha on validation) vs ens3",  "v4_blend",         "v4_ens3"),
]
ORDER = ["v4_unet8", "v4_kunet", "v4_unetpp5", "v4_unetpp1", "v4_unetpp5_s43", "v4_unetpp5_bw",
         "v4_unetpp5_tta", "v4_unetpp1_tta", "v4_unetpp5_s43_tta", "v4_unetpp5_bw_tta", "v4_unet8_tta", "v4_kunet_tta",
         "v4_ens3", "v4_blend"]
M = ["mae_hu", "mae_bone_hu", "mae_soft_hu", "mae_air_hu", "psnr_db", "ssim"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--suffix", default="_test")
    ap.add_argument("--split_name", default="test", help="only used in the headings: val or test")
    a = ap.parse_args()
    d = {}
    for n in ORDER:
        f = os.path.join(a.scores, f"{n}{a.suffix}.csv")
        if os.path.exists(f):
            x = pd.read_csv(f)
            d[n] = x.set_index("patient_id").sort_index()
    assert d, f"no *{a.suffix}.csv in {a.scores}"
    pids = sorted(next(iter(d.values())).index)
    for n, x in d.items():
        assert sorted(x.index) == pids, f"{n}: patients differ"
    group = next(iter(d.values())).loc[pids, "group"].to_numpy()

    rows = []
    for n, x in d.items():
        x = x.loc[pids]
        r = {"set": n, **{m: x[m].mean() for m in M}, "mae_sem": x.mae_hu.std() / np.sqrt(len(x))}
        for g in np.unique(group):
            r[f"mae_{g}"] = x.loc[group == g, "mae_hu"].mean()
        rows.append(r)
    tab = pd.DataFrame(rows)

    st, p_raw = [], []
    for label, c, r in STEPS:
        if c not in d or r not in d:
            continue
        cx, rx = d[c].loc[pids], d[r].loc[pids]
        delta = (cx.mae_hu - rx.mae_hu).to_numpy()
        try:
            p = float(wilcoxon(cx.mae_hu, rx.mae_hu, alternative="two-sided").pvalue)
        except ValueError:
            p = 1.0
        lo, hi = boot_ci(delta, group, a.n_boot)
        st.append({"step": label, "cand": c, "ref": r, "d_MAE": delta.mean(), "median": float(np.median(delta)), "ci95_lo": lo, "ci95_hi": hi,
                   "p_raw": p, "better": int((delta < 0).sum()), "n": len(pids),
                   "d_bone": (cx.mae_bone_hu - rx.mae_bone_hu).mean(), "d_soft": (cx.mae_soft_hu - rx.mae_soft_hu).mean(),
                   "d_air": (cx.mae_air_hu - rx.mae_air_hu).mean()})
        p_raw.append(p)
    steps = pd.DataFrame(st)
    if len(steps):
        steps["p_holm"] = holm(steps.p_raw.to_numpy())
    L = ["# Design ladder on the new data (6 trained runs + ensemble + blend)", "",
         f"{a.split_name.capitalize()} patients: {len(pids)} ({', '.join(f'{g}: {int((group == g).sum())}' for g in np.unique(group))}). Scoring = notebook 04 metrics "
         "(same as the notebook models). MAE in HU, lower is better.", "",
         "## All sets", "", md_table(tab, 2), "",
         "`_tta` = flip test-time augmentation. `mae_sem` = standard error of the mean MAE over patients.", "",
         "## Step-by-step paired comparison (candidate - reference; negative = candidate better)", ""]
    if len(steps):
        L += [md_table(steps[["step", "d_MAE", "median", "ci95_lo", "ci95_hi", "p_raw", "p_holm", "better", "n", "d_bone", "d_soft", "d_air"]], 2), ""]
    L += ["`p_holm` = Holm correction over the steps listed. `better` = number of patients where the candidate has the lower MAE.", "",
          "## Caveats", "",
          "- One run per configuration (only step 4 shows the seed-to-seed spread of one configuration). Differences of about the size of step 4 are noise.",
          "- Steps 1-5 compare single models trained with the same recipe (80 epochs, cosine LR, EMA 0.999, L1); only the named factor differs.",
          "- Step 7 and 8: members of the ensemble were fixed in advance; alpha of step 8 was chosen on the validation patients, so on the validation split step 8 is in-sample by construction (on the test split it is a fair test).",
          "- Validation scores are slightly optimistic for every model (the best checkpoint was chosen on the validation MAE); the optimism is the same for all members, so the ladder steps are comparable.",
          "- The 54M U-Net (`unet8_rec`) uses the v4 recipe here, not the old R04 recipe (constant LR, early stopping); it is therefore not an exact copy of R04.",
          "- Old v4 numbers (data from 156 patients, centres A and C, other scoring) must not be compared with these in HU."]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    tab.to_csv(os.path.splitext(a.out)[0] + "_sets.csv", index=False); steps.to_csv(os.path.splitext(a.out)[0] + "_steps.csv", index=False)
    print("\n".join(L[:12]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
