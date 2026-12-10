"""Paired comparison of the v4-style models against the notebook-04 models on the SAME test patients, scored with the same code.

  python mri2ct/compare_nb04.py --out results/compare \
      --cand v4_b03=results/scores/b03_test.csv --cand v4_e08=results/scores/e08_test.csv \
      --ref  nb_resenc3d=<WORK>/runs/resenc3d/eval_test.csv  --ref nb_unetpp=<WORK>/runs/unetpp_ref/eval_test.csv
  (--ref_dir <WORK>/runs  adds every <model>/eval_test.csv found there)

Per candidate x reference (delta = candidate - reference; for MAE-type metrics negative = candidate better):
  mean/median delta, paired Wilcoxon (two-sided), Holm correction over the two primary metrics (MAE, bone MAE),
  bootstrap 95% CI of the median delta (patients resampled within group), number of patients where the candidate is better.
Outputs: compare_summary.csv, compare_paired.csv, compare_by_group.csv, compare_report.md
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ["mae_hu", "mae_bone_hu", "mae_soft_hu", "mae_air_hu", "me_hu", "rmse_hu", "psnr_db", "ssim"]
PRIMARY = ["mae_hu", "mae_bone_hu"]
HIGHER_BETTER = {"psnr_db", "ssim"}


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); out = np.empty_like(p); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i]); out[i] = min(1.0, run)
    return out


def boot_ci(delta, groups, n=10000, seed=3406):
    rng = np.random.default_rng(seed)
    idxs = [np.where(groups == g)[0] for g in np.unique(groups)]
    meds = np.empty(n)
    for b in range(n):
        meds[b] = np.median(delta[np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idxs])])
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def md_table(df, floatfmt=2):
    cols = list(df.columns)
    fmt = lambda v: ("" if pd.isna(v) else f"{v:.{floatfmt}f}") if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def load(spec):
    name, _, path = spec.partition("=")
    assert path, f"expected name=path, got {spec!r}"
    d = pd.read_csv(path)
    assert d.patient_id.is_unique, f"{name}: duplicate patients"
    miss = [m for m in METRICS if m not in d.columns]
    assert not miss, f"{name}: missing columns {miss}"
    return name, d.set_index("patient_id").sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", action="append", required=True, help="name=eval_csv of a v4-style model (repeatable)")
    ap.add_argument("--ref", action="append", default=[], help="name=eval_csv of a notebook model (repeatable)")
    ap.add_argument("--ref_dir", default=None, help="notebook runs folder: every <model>/eval_test.csv is added as nb_<model>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--paired_with", nargs="*", default=None, help="candidate names that get paired tests (default: all candidates)")
    ap.add_argument("--subset_ok", action="store_true", help="smoke tests only: restrict the references to the candidates' patients")
    a = ap.parse_args()
    refs = [load(s) for s in a.ref]
    if a.ref_dir:
        for f in sorted(glob.glob(os.path.join(a.ref_dir, "*", "eval_test.csv"))):
            n = "nb_" + os.path.basename(os.path.dirname(f))
            if n not in {r[0] for r in refs}:
                refs.append(load(f"{n}={f}"))
    cands = [load(s) for s in a.cand]
    assert refs, "no reference models given (--ref / --ref_dir)"
    if a.subset_ok:
        keep = set(cands[0][1].index)
        refs = [(n, d[d.index.isin(keep)]) for n, d in refs]
    allm = cands + refs
    pids = sorted(allm[0][1].index)
    for n, d in allm:
        assert sorted(d.index) == pids, f"{n}: patients differ from {allm[0][0]} ({len(d)} vs {len(pids)})"
    group = allm[0][1].loc[pids, "group"].to_numpy()
    os.makedirs(a.out, exist_ok=True)

    # ---- leaderboard
    cand_names = {n for n, _ in cands}
    rows = []
    for n, d in allm:
        d = d.loc[pids]
        r = {"model": n, "kind": "v4-style" if n in cand_names else "notebook 04", "n": len(d)}
        for m in METRICS:
            r[m] = d[m].mean()
        r["mae_sd"] = d.mae_hu.std(); r["mae_sem"] = d.mae_hu.std() / np.sqrt(len(d))
        r["s_per_patient"] = d.inference_s.mean() if "inference_s" in d else np.nan
        rows.append(r)
    lb = pd.DataFrame(rows).sort_values("mae_hu")
    lb.to_csv(os.path.join(a.out, "compare_summary.csv"), index=False)

    # ---- by group
    gb = []
    for n, d in allm:
        d = d.loc[pids]
        for g, dd in d.groupby("group"):
            gb.append({"model": n, "group": g, "n": len(dd), "mae_hu": dd.mae_hu.mean(), "mae_bone_hu": dd.mae_bone_hu.mean()})
    gbdf = pd.DataFrame(gb)
    gbdf.to_csv(os.path.join(a.out, "compare_by_group.csv"), index=False)
    gpiv = gbdf.pivot(index="model", columns="group", values="mae_hu").reindex(lb.model).reset_index()

    # ---- paired tests
    prow = []
    tested = [(n, d) for n, d in cands if a.paired_with is None or n in a.paired_with]
    for cn, cd in tested:
        for rn, rd in refs:
            c, r = cd.loc[pids], rd.loc[pids]
            tests = []
            for m in METRICS:
                delta = (c[m] - r[m]).to_numpy()
                try:
                    p = float(wilcoxon(c[m], r[m], alternative="two-sided").pvalue)
                except ValueError:                     # all differences zero
                    p = 1.0
                lo, hi = boot_ci(delta, group, a.n_boot)
                better = int((delta > 0).sum() if m in HIGHER_BETTER else (delta < 0).sum()) if m != "me_hu" else int((np.abs(c[m]) < np.abs(r[m])).sum())
                tests.append({"candidate": cn, "reference": rn, "metric": m, "cand_mean": c[m].mean(), "ref_mean": r[m].mean(),
                              "delta_mean": delta.mean(), "delta_median": float(np.median(delta)), "ci95_lo": lo, "ci95_hi": hi,
                              "p_raw": p, "n_cand_better": better, "n": len(pids), "p_holm_primary": np.nan})
            t = pd.DataFrame(tests)
            pm = t.metric.isin(PRIMARY)
            t.loc[pm, "p_holm_primary"] = holm(t.loc[pm, "p_raw"])
            prow.append(t)
    paired = pd.concat(prow, ignore_index=True)
    paired.to_csv(os.path.join(a.out, "compare_paired.csv"), index=False)

    # ---- report
    L = ["# v4-style pipeline vs notebook-04 pipeline (same test patients, same scoring)", "",
         f"Test patients: {len(pids)} ({', '.join(f'{g}: {int((group == g).sum())}' for g in np.unique(group))}). "
         "All models are scored by `score_nb04.py` / the notebook's own `evaluate` (body mask MRI > -3, reference CT clipped to "
         "[-1024, 3000] HU, notebook HU classes air < -200 <= soft < 250 <= bone).", "",
         "## Leaderboard (mean over test patients, sorted by MAE)", "",
         md_table(lb[["model", "kind", "n", "mae_hu", "mae_sd", "mae_sem", "mae_bone_hu", "mae_soft_hu", "mae_air_hu", "me_hu", "psnr_db", "ssim", "s_per_patient"]], 2), "",
         "`mae_sem` = standard error of the mean MAE; differences smaller than about 2 x sem between two models are within noise "
         "unless the paired test below says otherwise (paired tests remove between-patient variance).", "",
         "## MAE by centre (HU)", "", md_table(gpiv, 1), "",
         "## Paired differences (candidate - reference; negative MAE delta = candidate better)", ""]
    for cn, _ in tested:
        for rn, _ in refs:
            t = paired[(paired.candidate == cn) & (paired.reference == rn)]
            L += [f"### {cn}  vs  {rn}", "",
                  md_table(t[["metric", "cand_mean", "ref_mean", "delta_mean", "delta_median", "ci95_lo", "ci95_hi", "p_raw", "p_holm_primary", "n_cand_better"]], 3), ""]
    L += ["## How to read this", "",
          "- Same patients, same split, same scoring, but NOT the same training recipe: the v4-style models use 80 epochs, flip-TTA and "
          "ensembling; the notebook models use 50 epochs (unless a `*_long` run is listed) and no TTA. Differences therefore mix "
          "architecture, recipe and ensembling; they are not a pure architecture comparison.",
          "- One training run per configuration and a single fixed split: no seed variance was measured for the single models.",
          "- `p_holm_primary` corrects for the two primary metrics (MAE, bone MAE) within one candidate-reference pair only; "
          "with several pairs listed, treat single p-values as exploratory."]
    open(os.path.join(a.out, "compare_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:14]))
    print(f"\nwrote {a.out}/compare_report.md, compare_summary.csv, compare_paired.csv, compare_by_group.csv")


if __name__ == "__main__":
    main()
