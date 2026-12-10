#!/usr/bin/env python3
"""Split-aware runner of the extra metrics (MSE, SSIM, LPIPS) of heavy_tasks.py, using its UNCHANGED per-patient
worker (p2_worker: same mask, reference clipping, SSIM and LPIPS settings). Only the model list and patient list differ.
Usage: extra_metrics.py --split val|test [--unseal-file F] --out DIR --workers K name=dir ...
"""
import argparse, os, sys, time
import multiprocessing as mp
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heavy_tasks as ht  # noqa: E402
bv = ht.bv


def worker(job):
    models, core = job
    ht.MODELS.clear(); ht.MODELS.update(models)
    rows, _ = ht.p2_worker(core)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--unseal-file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    if a.split == "test" and not (a.unseal_file and os.path.exists(a.unseal_file)):
        raise SystemExit("REFUSED: test split is sealed; pass an existing --unseal-file")
    models = {}
    for s in a.runs:
        n, d = s.split("=", 1)
        models[n] = (d, n)
    splits = bv.load_splits(ht.SPL)
    files = bv.index_files(ht.DATA)
    rows = bv.select_patients(splits, files, a.split, {a.split}).reset_index(drop=True)
    assert len(rows) == {"val": 34, "test": 31}[a.split], len(rows)
    os.makedirs(a.out, exist_ok=True)
    rows[["id", "centre"]].to_csv(f"{a.out}/opened_ids_extra.csv", index=False)
    jobs = [(models, (r.id, r.centre, {r.id: files[r.id]})) for r in rows.itertuples()]
    t = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        per = pd.DataFrame([x for lst in pool.map(worker, jobs) for x in lst])
    per.to_csv(f"{a.out}/extra_metrics_per_patient.csv", index=False)
    g = per.groupby("model", sort=False)[["mae", "mse", "ssim", "lpips"]]
    summ = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    summ.insert(0, "n", per.groupby("model", sort=False).size())
    summ = summ[["n"] + [c for m in ("mae", "mse", "ssim", "lpips") for c in (f"{m}_mean", f"{m}_sd")]]
    summ.reindex(list(models)).to_csv(f"{a.out}/extra_metrics_summary.csv")
    print(f"extra metrics done {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
