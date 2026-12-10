#!/usr/bin/env python3
"""
validate.py  -  SynthRAD-style validation layers for (MRI -> sCT, head and neck)

What it does (all numbers are computed inside the body region MRI > -2.999, on the CT grid):
  Layer 1  image similarity : MAE overall / bone / soft / air, mean error (bias)
  Layer 2  geometry         : Dice and HD95 (mm, true voxel spacing) of the bone and air-cavity volumes,
                              plus a boundary-shell split of the error (3 mm around class boundaries)
  Floors                    : FLOOR_WATER (0 HU) and FLOOR_ORACLE3 (true class, class mean from TRAIN patients)
  Statistics                : paired deltas with Wilcoxon + Holm + bootstrap CI (`compare`)
  Ranking                   : rank-then-mean over a metric panel with patient bootstrap (`rank`)
  Safety                    : the 31 test patients are never opened unless --unseal-file exists;
                              every opened patient is written to opened_ids.csv

What it does NOT do: PSNR / SSIM (keep using the notebook-04 scorer), dose, organ segmentation,
inference, training. Boundary classes use the notebook-04 thresholds: air < -200 <= soft < 250 <= bone.

Assumptions that are NOT verified against the notebook-04 scorer (use --parity to check them):
  * prediction is clipped to [-1024, 3000]; reference = round(clip(CT, -1024, 3000));
  * MAE is averaged over region voxels pooled per patient (not per slice).
Assumptions NOT verified against the SynthRAD code: HD95 = max of the two directed 95th percentiles of
surface distances; ranking is done on metric means over patients.

Python >= 3.9, numpy, scipy, pandas, nibabel.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage as ndi
from scipy import stats

__version__ = "1.0"

AIR_T, BONE_T = -200.0, 250.0
CT_LO, CT_HI = -1024.0, 3000.0
MASK_THR = -2.999
SHELL_MM = 3.0
CLASS_NAMES = ("air", "soft", "bone")

# metric -> direction: -1 lower is better, +1 higher is better, 0 not directional
METRIC_DIR = {
    "mae": -1, "mae_bone": -1, "mae_soft": -1, "mae_air": -1, "me": 0,
    "bone_dice": +1, "bone_hd95_mm": -1, "air_dice": +1, "air_hd95_mm": -1,
    "shell_mae": -1, "interior_mae": -1,
    "frac_abs_err_in_shell": 0, "frac_vox_in_shell": 0, "shell_enrichment": 0,
}
DEFAULT_COMPARE = ["mae", "mae_bone", "mae_soft", "mae_air", "bone_dice", "bone_hd95_mm",
                   "air_dice", "air_hd95_mm", "shell_mae", "interior_mae"]
DEFAULT_PANEL = ["mae", "mae_bone", "mae_soft", "mae_air", "bone_dice", "bone_hd95_mm"]
FLOOR_RUNS = ("FLOOR_WATER", "FLOOR_ORACLE3")


# ----------------------------------------------------------------------------- split / file handling
def norm_split(s) -> str:
    s = str(s).strip().lower()
    if s.startswith("tr"):
        return "train"
    if s.startswith("va"):
        return "val"
    if s.startswith("te"):
        return "test"
    raise ValueError(f"cannot read split label '{s}' (expected train / val / test)")


def clean_id(s) -> str:
    s = str(s).strip()
    s = re.sub(r"\.nii(\.gz)?$", "", s, flags=re.I)
    s = re.sub(r"_(MRI|CT)$", "", s, flags=re.I)
    return s


def load_splits(path, id_col=None, split_col=None, centre_col=None) -> pd.DataFrame:
    df = pd.read_csv(path)
    low = {c.lower(): c for c in df.columns}

    def pick(user, cands):
        if user:
            return user
        for c in cands:
            if c in low:
                return low[c]
        return None

    idc = pick(id_col, ["patient_id", "patientid", "id", "patient", "case", "case_id", "pid", "subject", "name"])
    spc = pick(split_col, ["split", "set", "subset", "partition"])
    cec = pick(centre_col, ["centre", "center", "site", "hospital", "cohort"])
    if idc is None or spc is None:
        raise SystemExit(f"cannot find id/split columns in {path}; columns are {list(df.columns)}; "
                         f"use --id-col / --split-col")
    out = pd.DataFrame({"id": df[idc].map(clean_id), "split": df[spc].map(norm_split)})
    if cec is not None:
        out["centre"] = df[cec].astype(str).str.strip().str.upper()
    else:
        def from_id(i):
            m = re.search(r"HN([A-Za-z])", i)
            return m.group(1).upper() if m else "NA"
        out["centre"] = out["id"].map(from_id)
    if out["id"].duplicated().any():
        raise SystemExit("duplicate patient ids in splits file")
    return out


def index_files(data_dir) -> dict:
    idx = {}
    pat = re.compile(r"^(?P<id>.+)_(?P<mod>MRI|CT)\.nii(\.gz)?$", re.I)
    for root, _, files in os.walk(data_dir):
        for f in files:
            m = pat.match(f)
            if m:
                idx.setdefault(m.group("id"), {})[m.group("mod").upper()] = os.path.join(root, f)
    return idx


def select_patients(splits: pd.DataFrame, files: dict, wanted: str, allowed: set, limit=None):
    """Return the rows of `wanted` split. Refuses any split that is not in `allowed` (test guard)."""
    if wanted not in allowed:
        raise SystemExit(f"REFUSED: split '{wanted}' is not allowed in this call (allowed: {sorted(allowed)})")
    rows = splits[splits["split"] == wanted].sort_values("id")
    if limit:
        rows = rows.head(limit)
    missing = [i for i in rows["id"] if i not in files or "MRI" not in files[i] or "CT" not in files[i]]
    if missing:
        raise SystemExit(f"missing MRI/CT files for {len(missing)} patients, e.g. {missing[:5]}")
    return rows


def find_pred(pred_dir, pid, listing=None):
    listing = listing if listing is not None else os.listdir(pred_dir)
    low = {f.lower(): f for f in listing}
    for c in (f"{pid}.nii.gz", f"{pid}_sct.nii.gz", f"{pid}_pred.nii.gz", f"{pid}.nii"):
        if c.lower() in low:
            return os.path.join(pred_dir, low[c.lower()])
    cand = [f for f in listing if f.lower().startswith(pid.lower()) and re.search(r"\.nii(\.gz)?$", f, re.I)
            and len(f) > len(pid) and not f[len(pid)].isalnum()]
    if len(cand) == 1:
        return os.path.join(pred_dir, cand[0])
    return None


def load_nii(path):
    img = nib.load(path)
    return img.get_fdata(dtype=np.float32), tuple(float(z) for z in img.header.get_zooms()[:3]), img.affine


# ----------------------------------------------------------------------------- geometry helpers
def bbox(mask, pad=(0, 0, 0)):
    sl = []
    for ax in range(3):
        other = tuple(a for a in range(3) if a != ax)
        nz = np.flatnonzero(mask.any(axis=other))
        if nz.size == 0:
            return None
        sl.append(slice(max(nz[0] - pad[ax], 0), min(nz[-1] + 1 + pad[ax], mask.shape[ax])))
    return tuple(sl)


_STRUCT6 = ndi.generate_binary_structure(3, 1)


def surface(mask):
    return mask & ~ndi.binary_erosion(mask, structure=_STRUCT6, border_value=0)


def dice(a, b):
    sa, sb = int(a.sum()), int(b.sum())
    if sa == 0 and sb == 0:
        return float("nan")
    return float(2.0 * np.logical_and(a, b).sum() / (sa + sb))


def hd95_mm(a, b, spacing):
    """max of the two directed 95th percentiles of surface distances, in mm. NaN if a mask is empty."""
    if not a.any() or not b.any():
        return float("nan")
    sl = bbox(a | b, pad=(1, 1, 1))
    a, b = a[sl], b[sl]
    sa, sb = surface(a), surface(b)
    db = ndi.distance_transform_edt(~sb, sampling=spacing)
    da = ndi.distance_transform_edt(~sa, sampling=spacing)
    return float(max(np.percentile(db[sa], 95), np.percentile(da[sb], 95)))


def class_map(ref):
    c = np.ones(ref.shape, dtype=np.int8)
    c[ref < AIR_T] = 0
    c[ref >= BONE_T] = 2
    return c


def boundary_mask(cls):
    b = np.zeros(cls.shape, dtype=bool)
    for ax in range(3):
        a = [slice(None)] * 3
        c = [slice(None)] * 3
        a[ax] = slice(1, None)
        c[ax] = slice(None, -1)
        d = cls[tuple(a)] != cls[tuple(c)]
        b[tuple(a)] |= d
        b[tuple(c)] |= d
    return b


def nanmean0(x):
    return float(np.mean(x)) if x.size else float("nan")


# ----------------------------------------------------------------------------- per-patient metrics
def compute_metrics(pred, ref, region, spacing, shell_mm=SHELL_MM):
    """pred, ref: float arrays (HU, same shape); region: bool. Returns dict of metrics."""
    out = {k: float("nan") for k in
           ["n_region", "mae", "mae_bone", "mae_soft", "mae_air", "me", "frac_bone", "frac_air",
            "bone_dice", "bone_hd95_mm", "air_dice", "air_hd95_mm",
            "shell_mae", "interior_mae", "frac_abs_err_in_shell", "frac_vox_in_shell", "shell_enrichment"]}
    if not region.any():
        return out
    pad = (int(np.ceil(shell_mm / spacing[0])) + 2, int(np.ceil(shell_mm / spacing[1])) + 2,
           int(np.ceil(shell_mm / spacing[2])) + 2)
    sl = bbox(region, pad)
    pred, ref, region = pred[sl], ref[sl], region[sl]
    err = pred - ref
    ae = np.abs(err)
    cls = class_map(ref)
    n = int(region.sum())
    out["n_region"] = n
    out["mae"] = float(ae[region].mean())
    out["me"] = float(err[region].mean())
    for k, name in enumerate(CLASS_NAMES):
        m = region & (cls == k)
        if name in ("bone", "soft", "air"):
            out[f"mae_{name}"] = nanmean0(ae[m])
    out["frac_bone"] = float((region & (cls == 2)).sum() / n)
    out["frac_air"] = float((region & (cls == 0)).sum() / n)
    # geometry
    for name, k, fn in (("bone", 2, lambda x: x >= BONE_T), ("air", 0, lambda x: x < AIR_T)):
        a = region & (cls == k)
        b = region & fn(pred)
        out[f"{name}_dice"] = dice(a, b)
        out[f"{name}_hd95_mm"] = hd95_mm(a, b, spacing)
    # boundary shell (boundaries of the REAL CT class map)
    bd = boundary_mask(cls)
    if bd.any():
        dist = ndi.distance_transform_edt(~bd, sampling=spacing)
        shell = (dist <= shell_mm + 1e-6) & region
        inner = region & ~shell
        out["shell_mae"] = nanmean0(ae[shell])
        out["interior_mae"] = nanmean0(ae[inner])
        tot = float(ae[region].sum())
        out["frac_abs_err_in_shell"] = float(ae[shell].sum() / tot) if tot > 0 else float("nan")
        out["frac_vox_in_shell"] = float(shell.sum() / n)
        if out["frac_vox_in_shell"] > 0 and tot > 0:
            out["shell_enrichment"] = out["frac_abs_err_in_shell"] / out["frac_vox_in_shell"]
    return out


def make_ref(ct):
    return np.rint(np.clip(ct, CT_LO, CT_HI)).astype(np.float32)


# ----------------------------------------------------------------------------- class means (train only)
def _class_sums(job):
    mri_p, ct_p, thr = job
    mri, _, _ = load_nii(mri_p)
    ct, _, _ = load_nii(ct_p)
    ref = make_ref(ct)
    region = mri > thr
    cls = class_map(ref)
    s, n = [], []
    for k in range(3):
        v = ref[region & (cls == k)].astype(np.float64)
        s.append(float(v.sum()))
        n.append(int(v.size))
    return s, n


def compute_class_means(files, train_rows, thr, workers=1, limited=False):
    jobs = [(files[i]["MRI"], files[i]["CT"], thr) for i in train_rows["id"]]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_class_sums, jobs))
    else:
        res = [_class_sums(j) for j in jobs]
    s = np.sum([r[0] for r in res], axis=0)
    n = np.sum([r[1] for r in res], axis=0)
    means = {nm: float(s[k] / n[k]) for k, nm in enumerate(CLASS_NAMES)}
    return {"means": means, "voxels": {nm: int(n[k]) for k, nm in enumerate(CLASS_NAMES)},
            "n_patients": len(jobs), "ids": list(train_rows["id"]), "mask_thr": thr, "limited": bool(limited),
            "note": "pooled voxel means over TRAIN patients only, inside the region, reference CT after clip+round"}


# ----------------------------------------------------------------------------- evaluation worker
def _eval_one(job):
    pid, centre, mri_p, ct_p, pred_paths, class_means, floors, thr, shell_mm = job
    rows, warns = [], []
    mri, _, _ = load_nii(mri_p)
    ct, spacing, affine = load_nii(ct_p)
    ref = make_ref(ct)
    region = mri > thr
    plan = []
    if floors:
        plan.append(("FLOOR_WATER", np.zeros_like(ref)))
        cm = np.array([class_means[n] for n in CLASS_NAMES], dtype=np.float32)
        plan.append(("FLOOR_ORACLE3", cm[class_map(ref)]))
    for name, path in pred_paths.items():
        flags = []
        if path is None:
            rows.append({"id": pid, "centre": centre, "run": name, "flags": "pred_missing"})
            warns.append(f"{name}: prediction missing for {pid}")
            continue
        pred, _, paff = load_nii(path)
        if pred.shape != ref.shape:
            rows.append({"id": pid, "centre": centre, "run": name, "flags": f"shape_mismatch{pred.shape}vs{ref.shape}"})
            warns.append(f"{name}: shape mismatch for {pid}: {pred.shape} vs CT {ref.shape}")
            continue
        if not np.allclose(paff, affine, atol=1e-2):
            flags.append("affine_mismatch")
        if np.nanmax(np.abs(pred)) < 10:
            flags.append("looks_normalised_not_HU")
        pred = np.clip(pred, CT_LO, CT_HI)
        if region.sum() > 10:
            r = np.corrcoef(pred[region][::7], ref[region][::7])[0, 1]
            if not np.isfinite(r) or r < 0.5:
                flags.append(f"low_corr_{r:.2f}")
        plan.append((name, pred, ";".join(flags)))
    for item in plan:
        name, pred = item[0], item[1]
        flags = item[2] if len(item) > 2 else ""
        m = compute_metrics(pred, ref, region, spacing, shell_mm)
        if np.isnan(m["bone_dice"]):
            flags = (flags + ";" if flags else "") + "bone_mask_empty_both"
        m.update({"id": pid, "centre": centre, "run": name, "flags": flags})
        rows.append(m)
    for r in rows:
        if r.get("flags") and r["run"] not in FLOOR_RUNS:
            warns.append(f"{r['run']} {pid}: {r['flags']}")
    return rows, warns


# ----------------------------------------------------------------------------- reporting helpers
def fmt_table(df, floatfmt="{:.2f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                         else ("" if (isinstance(v, float) and not np.isfinite(v)) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summarise(df):
    metrics = [m for m in METRIC_DIR if m in df.columns]
    recs = []
    for run, g in df.groupby("run", sort=False):
        rec = {"run": run, "n": int(g["mae"].notna().sum())}
        for m in metrics:
            rec[m] = g[m].mean()
        for c in sorted(g["centre"].unique()):
            rec[f"mae_{c}"] = g.loc[g["centre"] == c, "mae"].mean()
        rec["mae_sd"] = g["mae"].std()
        rec["mae_median"] = g["mae"].median()
        recs.append(rec)
    return pd.DataFrame(recs)


def parity_check(df_run, csv_path):
    ref = pd.read_csv(csv_path)
    low = {c.lower(): c for c in ref.columns}
    idc = next((low[c] for c in ("patient_id", "id", "patient", "case", "pid", "name") if c in low), None)
    if idc is None:
        return f"parity: no id column in {csv_path}; columns {list(ref.columns)}"
    ref = ref.assign(_id=ref[idc].map(clean_id)).set_index("_id")

    def find(patterns, bad=("psnr", "ssim", "dice", "hd", "std", "sd")):
        for c in ref.columns:
            lc = c.lower()
            if any(b in lc for b in bad):
                continue
            if any(re.fullmatch(p, lc) for p in patterns):
                return c
        return None

    mapping = {
        "mae": find([r"mae", r"overall", r"overall_mae", r"mae_overall", r"mae_hu"]),
        "mae_bone": find([r"bone", r"bone_mae", r"mae_bone"]),
        "mae_soft": find([r"soft", r"soft_mae", r"mae_soft"]),
        "mae_air": find([r"air", r"air_mae", r"mae_air"]),
    }
    d = df_run.set_index("id")
    lines = []
    for ours, theirs in mapping.items():
        if theirs is None:
            lines.append(f"  {ours}: no matching column in the scorer csv")
            continue
        j = pd.concat([d[ours].rename("ours"), ref[theirs].astype(float).rename("theirs")],
                      axis=1, join="inner").dropna()
        if j.empty:
            lines.append(f"  {ours}: no common patients")
            continue
        diff = (j["ours"] - j["theirs"]).abs()
        verdict = "OK" if diff.max() <= 0.05 else "MISMATCH"
        lines.append(f"  {ours} vs scorer column '{theirs}': n={len(j)}, max|diff|={diff.max():.4f} HU, "
                     f"mean|diff|={diff.mean():.4f} HU -> {verdict}")
    return "parity:\n" + "\n".join(lines)


# ----------------------------------------------------------------------------- commands
def cmd_class_means(a):
    splits = load_splits(a.splits, a.id_col, a.split_col, a.centre_col)
    files = index_files(a.data)
    rows = select_patients(splits, files, "train", {"train"}, a.limit)
    cm = compute_class_means(files, rows, a.mask_thr, a.workers, limited=bool(a.limit))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(cm, open(a.out, "w"), indent=1)
    print(f"class means from {cm['n_patients']} TRAIN patients: {cm['means']} -> {a.out}")
    return 0


def cmd_evaluate(a):
    t0 = time.time()
    splits = load_splits(a.splits, a.id_col, a.split_col, a.centre_col)
    files = index_files(a.data)
    allowed = {"train", a.split}
    if a.split == "test":
        if not (a.unseal_file and os.path.exists(a.unseal_file)):
            print("REFUSED: the test split is sealed. Pass --unseal-file <path to TEST_UNSEALED.json> that exists.")
            raise SystemExit(2)
    rows = select_patients(splits, files, a.split, allowed, a.limit)
    runs = {}
    for spec in a.runs or []:
        if "=" not in spec:
            raise SystemExit(f"--runs wants name=dir, got '{spec}'")
        name, d = spec.split("=", 1)
        if name in FLOOR_RUNS:
            raise SystemExit(f"run name '{name}' is reserved")
        if not os.path.isdir(d):
            raise SystemExit(f"prediction dir not found: {d}")
        runs[name] = (d, os.listdir(d))
    os.makedirs(a.out, exist_ok=True)
    opened = []

    cm_path = a.class_means or os.path.join(a.out, "class_means_train.json")
    floors = not a.no_floors
    cm = None
    if floors:
        if os.path.exists(cm_path):
            cm = json.load(open(cm_path))
            if cm.get("limited"):
                raise SystemExit(f"{cm_path} was made with --limit (partial); delete it and re-run")
            if abs(cm.get("mask_thr", a.mask_thr) - a.mask_thr) > 1e-9:
                raise SystemExit(f"{cm_path} used another --mask-thr; delete it and re-run")
            bad = [i for i in cm["ids"] if i not in set(splits.loc[splits["split"] == "train", "id"])]
            if bad:
                raise SystemExit(f"class means file contains non-train ids, e.g. {bad[:3]}; delete it and re-run")
        else:
            tr = select_patients(splits, files, "train", {"train"})
            cm = compute_class_means(files, tr, a.mask_thr, a.workers)
            json.dump(cm, open(cm_path, "w"), indent=1)
            opened += [(i, "train", "class_means") for i in tr["id"]]
        print("class means (TRAIN):", {k: round(v, 1) for k, v in cm["means"].items()})
    jobs = []
    for _, r in rows.iterrows():
        pid = r["id"]
        paths = {n: find_pred(d, pid, lst) for n, (d, lst) in runs.items()}
        jobs.append((pid, r["centre"], files[pid]["MRI"], files[pid]["CT"], paths,
                     cm["means"] if cm else None, floors, a.mask_thr, a.shell_mm))
        opened.append((pid, a.split, "evaluate"))
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(_eval_one, jobs))
    else:
        res = []
        for k, j in enumerate(jobs):
            res.append(_eval_one(j))
            if (k + 1) % 5 == 0 or k + 1 == len(jobs):
                print(f"  {k + 1}/{len(jobs)} patients done ({time.time() - t0:.0f}s)", flush=True)
    all_rows = [r for rr, _ in res for r in rr]
    warns = sorted({w for _, ww in res for w in ww})
    df = pd.DataFrame(all_rows)
    for run, g in df.groupby("run", sort=False):
        g.to_csv(os.path.join(a.out, f"per_patient_{run}.csv"), index=False)
    pd.DataFrame(opened, columns=["id", "split", "purpose"]).drop_duplicates().to_csv(
        os.path.join(a.out, "opened_ids.csv"), index=False)
    split_counts = pd.DataFrame(opened, columns=["id", "split", "purpose"]).drop_duplicates(["id"])["split"].value_counts()
    cfg = {"version": __version__, "split": a.split, "n_patients": int(len(rows)), "runs": list(runs),
           "floors": floors, "mask_thr": a.mask_thr, "shell_mm": a.shell_mm, "clip": [CT_LO, CT_HI],
           "class_thresholds": {"air_lt": AIR_T, "bone_ge": BONE_T}, "unseal_file": a.unseal_file,
           "opened_by_split": {k: int(v) for k, v in split_counts.items()}, "argv": sys.argv}
    json.dump(cfg, open(os.path.join(a.out, "run_config.json"), "w"), indent=1)

    summ = summarise(df)
    summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    # report
    md = [f"# Validation report ({a.split}, {len(rows)} patients)", "",
          f"opened patients by split: {cfg['opened_by_split']} (train = class means only)", ""]
    main_cols = ["run", "n", "mae", "mae_bone", "mae_soft", "mae_air", "bone_dice", "bone_hd95_mm",
                 "air_dice", "air_hd95_mm", "shell_mae", "interior_mae", "frac_abs_err_in_shell", "shell_enrichment"]
    md += ["## Layer 1 + 2, mean over patients", fmt_table(summ[[c for c in main_cols if c in summ.columns]]), ""]
    cc = ["run"] + [c for c in summ.columns if re.fullmatch(r"mae_[A-Z]{1,2}", c)]
    md += ["## MAE per centre", fmt_table(summ[cc]), ""]
    if floors and runs:
        w = summ.set_index("run").loc["FLOOR_WATER"]
        fails = []
        for r in summ["run"]:
            if r in FLOOR_RUNS:
                continue
            s = summ.set_index("run").loc[r]
            bad = [m for m in ("mae", "mae_bone", "mae_soft", "mae_air") if not s[m] < w[m]]
            if bad:
                fails.append(f"{r}: not better than FLOOR_WATER on {bad}")
        md += ["## Floor check (every model must beat FLOOR_WATER on all four MAEs)",
               "\n".join(f"- {f}" for f in fails) if fails else "all models beat FLOOR_WATER on all four MAEs", ""]
    if a.parity:
        md += ["## Scorer parity"]
        for spec in a.parity:
            name, p = spec.split("=", 1)
            g = df[df["run"] == name]
            md += ["```", f"{name}", parity_check(g, p), "```"]
        md += [""]
    if warns:
        md += ["## Warnings", *[f"- {w}" for w in warns[:200]], ""]
    nan = df.groupby("run")[["bone_dice", "bone_hd95_mm", "air_dice", "air_hd95_mm"]].apply(lambda g: g.isna().sum())
    md += ["## NaN counts (undefined geometry metrics: an empty mask)", fmt_table(nan.reset_index(), "{:.0f}"), ""]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md))
    print("\n".join(md))
    print(f"\nwritten to {a.out} ({time.time() - t0:.0f}s)")
    return 0


def read_dir_config(d):
    p = os.path.join(d, "run_config.json")
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found; give the output directory of `evaluate`")
    return json.load(open(p))


def check_sealed(cfg, unseal_file):
    if cfg.get("split") == "test" and not (unseal_file and os.path.exists(unseal_file)):
        print("REFUSED: these results are from the sealed test split; pass an existing --unseal-file.")
        raise SystemExit(2)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    m = int(np.isfinite(p).sum())
    out = np.full_like(p, np.nan)
    run = 0.0
    for rank, i in enumerate(order[:m]):
        run = max(run, (m - rank) * p[i])
        out[i] = min(1.0, run)
    return out


def load_run(d, name):
    p = os.path.join(d, f"per_patient_{name}.csv")
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found")
    return pd.read_csv(p)


def paired_table(dp, dt, metrics, n_boot=10000, seed=0):
    m = dp.merge(dt, on=["id", "centre"], suffixes=("_p", "_t"))
    rng = np.random.default_rng(seed)
    recs = []
    for k in metrics:
        x = m[[f"{k}_p", f"{k}_t"]].dropna()
        d = (x[f"{k}_t"] - x[f"{k}_p"]).to_numpy()
        rec = {"metric": k, "n": len(d), "parent_mean": x[f"{k}_p"].mean(), "trial_mean": x[f"{k}_t"].mean(),
               "delta": float(d.mean()) if len(d) else np.nan}
        if len(d) >= 2:
            idx = rng.integers(0, len(d), (n_boot, len(d)))
            bm = d[idx].mean(axis=1)
            rec["ci_lo"], rec["ci_hi"] = np.percentile(bm, [2.5, 97.5])
            try:
                rec["p"] = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            except ValueError:
                rec["p"] = float("nan")
        dr = METRIC_DIR.get(k, 0)
        rec["n_better"] = int(((d < 0) if dr < 0 else (d > 0)).sum()) if dr else np.nan
        for c in sorted(m["centre"].unique()):
            y = m.loc[m["centre"] == c, [f"{k}_p", f"{k}_t"]].dropna()
            rec[f"delta_{c}"] = float((y[f"{k}_t"] - y[f"{k}_p"]).mean()) if len(y) else np.nan
        recs.append(rec)
    t = pd.DataFrame(recs)
    t["p_holm"] = holm(t["p"].to_numpy()) if "p" in t else np.nan
    return t


def cmd_compare(a):
    cfg = read_dir_config(a.dir)
    check_sealed(cfg, a.unseal_file)
    metrics = a.metrics or DEFAULT_COMPARE
    tdice = None
    if a.seed_runs:
        means = [load_run(a.dir, r)["bone_dice"].mean() for r in a.seed_runs]
        tdice = max(abs(x - y) for i, x in enumerate(means) for y in means[i + 1:])
        print(f"T_dice (largest gap in mean bone_dice between seed runs {a.seed_runs}) = {tdice:.4f}")
    for pair in a.pair:
        par, tri = pair.split(":")
        t = paired_table(load_run(a.dir, par), load_run(a.dir, tri), metrics)
        t.to_csv(os.path.join(a.dir, f"compare_{par}__{tri}.csv"), index=False)
        print(f"\n### {tri} minus {par}  (negative = lower; for Dice positive = better)")
        print(fmt_table(t, "{:.3f}"))
        if tdice is not None:
            bd = t.loc[t["metric"] == "bone_dice", "delta"]
            if len(bd):
                print(f"bone_dice delta {bd.iloc[0]:+.4f}; worse than 2*T_dice ({2 * tdice:.4f})? "
                      f"{'YES' if bd.iloc[0] < -2 * tdice else 'no'}  (information only)")
    return 0


def rank_models(frames, panel, n_boot=1000, seed=2026):
    """frames: {model: per-patient df}. Rank each panel metric across models, average the ranks (rank-then-mean).
    Bootstrap: patients are resampled jointly for all metrics; a patient with an undefined value
    (e.g. HD95 of an empty mask) for any model is ignored for that metric only."""
    names = list(frames)
    for k in panel:
        if METRIC_DIR.get(k, 0) == 0:
            raise SystemExit(f"'{k}' has no better/worse direction and cannot be in the panel")
    ids = sorted(set.intersection(*[set(f["id"]) for f in frames.values()]))
    if not ids:
        raise SystemExit("the models share no patients")
    mats, used, dropped = [], [], []
    for k in panel:
        mat = np.array([frames[n].set_index("id").loc[ids, k].to_numpy(float) for n in names])
        ok = np.isfinite(mat).all(axis=0)
        if ok.sum() == 0:
            dropped.append(k)
            continue
        mat[:, ~ok] = np.nan
        mats.append(mat)
        used.append((k, int(ok.sum())))
    if not mats:
        raise SystemExit("no panel metric has valid values for all models")
    sign = np.array([1.0 if METRIC_DIR[k] < 0 else -1.0 for k, _ in used])  # after sign: lower is better

    def rank_mean(means):  # means: (metrics, models)
        return np.mean([stats.rankdata(sign[i] * means[i], method="average") for i in range(len(used))], axis=0)

    obs_means = np.array([np.nanmean(m, axis=1) for m in mats])
    obs_mr = rank_mean(obs_means)
    obs_rank = stats.rankdata(obs_mr, method="average")
    rng = np.random.default_rng(seed)
    n = len(ids)
    boot_mr = np.zeros((n_boot, len(names)))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        bm = np.array([np.nanmean(m[:, idx], axis=1) for m in mats])
        boot_mr[b] = rank_mean(bm)
    boot_rank = np.array([stats.rankdata(r, method="average") for r in boot_mr])
    best = boot_mr == boot_mr.min(axis=1, keepdims=True)
    p1 = (best / best.sum(axis=1, keepdims=True)).mean(axis=0)
    norm = []
    for i in range(len(used)):
        v = sign[i] * obs_means[i]
        rg = v.max() - v.min()
        norm.append((v - v.min()) / rg if rg > 0 else np.zeros_like(v))
    mtr = stats.rankdata(np.mean(norm, axis=0), method="average")
    tau = float(stats.kendalltau(obs_rank, mtr).statistic) if len(names) > 2 else float("nan")
    t = pd.DataFrame({
        "model": names, "mean_rank": obs_mr, "rank": obs_rank, "P_rank1": p1,
        "boot_mean_rank": boot_rank.mean(axis=0),
        "boot_rank_lo": np.percentile(boot_rank, 2.5, axis=0), "boot_rank_hi": np.percentile(boot_rank, 97.5, axis=0),
        "max_rank_shift": np.abs(boot_rank - obs_rank).max(axis=0)}).sort_values("mean_rank")
    info = {"panel_used_and_n_valid_patients": used, "panel_dropped": dropped, "n_patients_common": n,
            "kendall_tau_rankthenmean_vs_meanthenrank": tau, "n_boot": n_boot, "seed": seed}
    return t, info


def cmd_rank(a):
    cfg = read_dir_config(a.dir)
    check_sealed(cfg, a.unseal_file)
    panel = a.panel or DEFAULT_PANEL
    models = a.models.split(",")
    frames = {m: load_run(a.dir, m) for m in models}
    t, info = rank_models(frames, panel, a.n_boot, a.seed)
    out = a.out or os.path.join(a.dir, f"rank_{cfg['split']}.csv")
    t.to_csv(out, index=False)
    json.dump(info, open(out.replace(".csv", "_info.json"), "w"), indent=1)
    print(fmt_table(t, "{:.3f}"))
    print(json.dumps(info, indent=1))
    print("note: ranks are computed on metric means over patients (not per patient); a patient with an undefined "
          "value for any model is ignored for that metric only.")
    return 0


# ----------------------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser(description="SynthRAD-style validation layers")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--data", required=True, help="folder with <id>_MRI.nii.gz and <id>_CT.nii.gz (searched recursively)")
        sp.add_argument("--splits", required=True, help="patient_splits.csv")
        sp.add_argument("--id-col"), sp.add_argument("--split-col"), sp.add_argument("--centre-col")
        sp.add_argument("--mask-thr", type=float, default=MASK_THR)
        sp.add_argument("--workers", type=int, default=1)
        sp.add_argument("--limit", type=int, default=None, help="only the first N patients (smoke test)")

    s = sub.add_parser("class-means", help="class mean HU from TRAIN patients (for FLOOR_ORACLE3)")
    common(s)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_class_means)

    s = sub.add_parser("evaluate", help="per-patient metrics for runs and floors")
    common(s)
    s.add_argument("--split", choices=["train", "val", "test"], default="val")
    s.add_argument("--runs", nargs="*", help="name=prediction_dir (files <id>.nii.gz or <id>_sCT.nii.gz)")
    s.add_argument("--out", required=True)
    s.add_argument("--no-floors", action="store_true")
    s.add_argument("--class-means")
    s.add_argument("--shell-mm", type=float, default=SHELL_MM)
    s.add_argument("--parity", nargs="*", help="name=scorer_per_patient.csv to compare MAE columns")
    s.add_argument("--unseal-file", help="path of TEST_UNSEALED.json; required for --split test")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("compare", help="paired delta, Wilcoxon, Holm, bootstrap CI between two runs")
    s.add_argument("--dir", required=True)
    s.add_argument("--pair", action="append", required=True, help="parent:trial (repeatable)")
    s.add_argument("--metrics", nargs="*")
    s.add_argument("--seed-runs", nargs="*", help="runs that differ only by seed, to get T_dice")
    s.add_argument("--unseal-file")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("rank", help="rank-then-mean over a metric panel with patient bootstrap")
    s.add_argument("--dir", required=True)
    s.add_argument("--models", required=True, help="comma separated run names")
    s.add_argument("--panel", nargs="*")
    s.add_argument("--n-boot", type=int, default=1000)
    s.add_argument("--seed", type=int, default=2026)
    s.add_argument("--out")
    s.add_argument("--unseal-file")
    s.set_defaults(fn=cmd_rank)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
