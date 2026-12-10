#!/usr/bin/env python3
"""Self-test for validate.py. Builds a small synthetic dataset (no real patient data needed).
Usage:  python selftest_validate.py            # all tests, exit code 0 only if every test passes
        python selftest_validate.py --bench    # also time one realistic-size patient (576 x 352 x 90)
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import nibabel as nib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validate as V  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(("PASS  " if cond else "FAIL  ") + name + (f"   [{detail}]" if detail else ""), flush=True)


def run_cli(argv):
    buf = io.StringIO()
    code = 0
    with contextlib.redirect_stdout(buf):
        try:
            code = V.main(argv)
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
    return code, buf.getvalue()


# ----------------------------------------------------------------------------- synthetic data
def make_patient(rng, shape=(48, 48, 16)):
    X, Y, Z = shape
    xx, yy, zz = np.meshgrid(np.arange(X), np.arange(Y), np.arange(Z), indexing="ij")
    body = (((xx - X / 2) / 20.0) ** 2 + ((yy - Y / 2) / 16.0) ** 2 <= 1) & (zz >= 1) & (zz <= Z - 2)
    ring = (((xx - X / 2) / 17.0) ** 2 + ((yy - Y / 2) / 13.0) ** 2 <= 1) & \
           (((xx - X / 2) / 14.0) ** 2 + ((yy - Y / 2) / 10.0) ** 2 >= 1) & body
    cavity = (np.abs(xx - X / 2) <= 2) & (np.abs(yy - Y / 2) <= 2) & (zz >= 5) & (zz <= 10) & body
    ct = np.full(shape, -1000.0)
    ct[body] = 40 + rng.normal(0, 15, body.sum())
    ct[ring] = 700 + rng.normal(0, 60, ring.sum())
    ct[cavity] = -900 + rng.normal(0, 20, cavity.sum())
    ct = np.rint(ct).astype(np.int16)
    mri = np.full(shape, -3.0, dtype=np.float32)
    mri[body] = np.clip(rng.normal(0, 1, body.sum()), -2.9, None)
    return mri, ct


def save(arr, path, spacing=(1.0, 1.0, 3.0)):
    aff = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    nib.save(nib.Nifti1Image(arr, aff), path)


def build_dataset(root, seed=0):
    rng = np.random.default_rng(seed)
    data = os.path.join(root, "data")
    os.makedirs(data)
    rows, cts = [], {}
    for c in "ACD":
        for k in range(12):
            pid = f"1HN{c}{k + 1:03d}"
            mri, ct = make_patient(rng)
            save(mri, os.path.join(data, f"{pid}_MRI.nii.gz"))
            save(ct, os.path.join(data, f"{pid}_CT.nii.gz"))
            sp = "train" if k < 6 else ("val" if k < 10 else "test")
            rows.append((pid, sp, c))
            cts[pid] = (mri, ct)
    pd.DataFrame(rows, columns=["patient_id", "split", "centre"]).to_csv(os.path.join(root, "patient_splits.csv"), index=False)
    pd.DataFrame([(r[0], r[1]) for r in rows], columns=["patient_id", "split"]).to_csv(
        os.path.join(root, "splits_no_centre.csv"), index=False)
    return data, rows, cts


def make_pred_dir(root, name, rows, cts, fn, rng):
    d = os.path.join(root, "preds", name)
    os.makedirs(d, exist_ok=True)
    for pid, sp, c in rows:
        if sp == "train":
            continue
        mri, ct = cts[pid]
        save(np.rint(fn(ct.astype(np.float64), rng)).astype(np.int16), os.path.join(d, f"{pid}.nii.gz"))
    return d


# ----------------------------------------------------------------------------- naive reference implementation
def naive_mae(pred, ct, mri):
    ref = np.rint(np.clip(ct.astype(np.float64), -1024, 3000))
    pred = np.clip(pred.astype(np.float64), -1024, 3000)
    s = {"all": 0.0, "air": 0.0, "soft": 0.0, "bone": 0.0}
    n = {"all": 0, "air": 0, "soft": 0, "bone": 0}
    for p, r, m in zip(pred.ravel(), ref.ravel(), mri.ravel()):
        if m > -2.999:
            e = abs(p - r)
            k = "air" if r < -200 else ("bone" if r >= 250 else "soft")
            s["all"] += e; n["all"] += 1
            s[k] += e; n[k] += 1
    return {k: s[k] / n[k] for k in s}


def box(shape, lo, hi):
    m = np.zeros(shape, bool)
    m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return m


def main():
    bench = "--bench" in sys.argv
    root = tempfile.mkdtemp(prefix="selftest_")
    try:
        # ---- geometry unit tests -------------------------------------------------------------
        sp = (1.0, 1.0, 3.0)
        A = box((80, 80, 40), (20, 20, 10), (60, 60, 30))
        check("Dice of identical masks is 1", abs(V.dice(A, A) - 1) < 1e-12)
        check("HD95 of identical masks is 0", V.hd95_mm(A, A, sp) == 0.0)
        Bx = np.roll(A, 3, axis=0)
        Bz = np.roll(A, 3, axis=2)
        check("HD95 shift 3 voxels along x = 3 mm", abs(V.hd95_mm(A, Bx, sp) - 3.0) < 1e-6, f"{V.hd95_mm(A, Bx, sp):.4f}")
        check("HD95 shift 3 voxels along z (3 mm slices) = 9 mm", abs(V.hd95_mm(A, Bz, sp) - 9.0) < 1e-6, f"{V.hd95_mm(A, Bz, sp):.4f}")
        check("HD95 is symmetric", abs(V.hd95_mm(A, Bx, sp) - V.hd95_mm(Bx, A, sp)) < 1e-9)
        check("empty mask gives NaN HD95 and Dice 0 when the other mask is non-empty",
              np.isnan(V.hd95_mm(A, np.zeros_like(A), sp)) and V.dice(A, np.zeros_like(A)) == 0.0)
        check("both masks empty gives NaN Dice", np.isnan(V.dice(np.zeros_like(A), np.zeros_like(A))))

        # ---- per-patient metrics on a synthetic patient --------------------------------------
        rng = np.random.default_rng(1)
        mri, ct = make_patient(rng)
        ref = V.make_ref(ct.astype(np.float32))
        region = mri > -2.999
        m0 = V.compute_metrics(ref.copy(), ref, region, sp)
        check("identical prediction: all MAEs 0", all(m0[k] == 0 for k in ("mae", "mae_bone", "mae_soft", "mae_air")))
        check("identical prediction: Dice 1 and HD95 0 (bone and air)",
              m0["bone_dice"] == 1 and m0["air_dice"] == 1 and m0["bone_hd95_mm"] == 0 and m0["air_hd95_mm"] == 0)
        check("identical prediction: shell and interior MAE 0", m0["shell_mae"] == 0 and m0["interior_mae"] == 0)
        check("shell covers a non-trivial but not total part of the region",
              0.05 < m0["frac_vox_in_shell"] < 0.95, f"{m0['frac_vox_in_shell']:.3f}")
        pred = ref + rng.normal(0, 40, ref.shape).astype(np.float32)
        m1 = V.compute_metrics(pred, ref, region, sp)
        nv = naive_mae(pred, ct, mri)
        check("MAE overall/bone/soft/air equal a naive voxel loop (<1e-3 HU)",
              all(abs(m1[k] - nv[v]) < 1e-3 for k, v in (("mae", "all"), ("mae_bone", "bone"), ("mae_soft", "soft"), ("mae_air", "air"))),
              f"{m1['mae']:.4f} vs {nv['all']:.4f}")
        # error placed only in the boundary shell -> all error is in the shell
        bd = V.boundary_mask(V.class_map(ref))
        from scipy import ndimage as ndi
        dist = ndi.distance_transform_edt(~bd, sampling=sp)
        shell_only = ref.copy()
        shell_only[(dist <= 3.0) & region] += 100
        m2 = V.compute_metrics(shell_only, ref, region, sp)
        check("error only inside the 3 mm shell: frac_abs_err_in_shell = 1, interior MAE = 0",
              abs(m2["frac_abs_err_in_shell"] - 1) < 1e-9 and m2["interior_mae"] == 0, f"{m2['frac_abs_err_in_shell']:.4f}")

        # ---- dataset-level tests -------------------------------------------------------------
        data, rows, cts = build_dataset(root)
        rngp = np.random.default_rng(5)
        d_good = make_pred_dir(root, "good", rows, cts, lambda c, r: c + r.normal(0, 20, c.shape), rngp)
        d_good2 = os.path.join(root, "preds", "good2")
        shutil.copytree(d_good, d_good2)
        d_bad = make_pred_dir(root, "bad", rows, cts, lambda c, r: c + r.normal(0, 80, c.shape), rngp)
        d_shift = make_pred_dir(root, "shift3x", rows, cts, lambda c, r: np.roll(c, 3, axis=0), rngp)
        d_noise = make_pred_dir(root, "noise", rows, cts, lambda c, r: r.normal(0, 300, c.shape), rngp)
        # a directory with one missing and one wrong-shaped prediction
        d_odd = os.path.join(root, "preds", "odd")
        shutil.copytree(d_good, d_odd)
        val_ids = [r[0] for r in rows if r[1] == "val"]
        os.remove(os.path.join(d_odd, f"{val_ids[0]}.nii.gz"))
        save(np.zeros((10, 10, 5), np.int16), os.path.join(d_odd, f"{val_ids[1]}.nii.gz"))

        splits = os.path.join(root, "patient_splits.csv")
        out_val = os.path.join(root, "out_val")
        runs = [f"good={d_good}", f"good2={d_good2}", f"bad={d_bad}", f"shift3x={d_shift}", f"noise={d_noise}", f"odd={d_odd}"]

        # naive parity csv for 'good' (what a scorer would write)
        par_rows = []
        for pid in val_ids:
            mri_p, ct_p = cts[pid]
            pr = nib.load(os.path.join(d_good, f"{pid}.nii.gz")).get_fdata()
            nv = naive_mae(pr, ct_p, mri_p)
            par_rows.append((pid, nv["all"], nv["bone"], nv["soft"], nv["air"]))
        par_csv = os.path.join(root, "scorer_good.csv")
        pd.DataFrame(par_rows, columns=["patient_id", "MAE", "bone_MAE", "soft_MAE", "air_MAE"]).to_csv(par_csv, index=False)
        bad_par = pd.read_csv(par_csv)
        bad_par["MAE"] += 0.5
        par_csv_bad = os.path.join(root, "scorer_good_bad.csv")
        bad_par.to_csv(par_csv_bad, index=False)

        code, out = run_cli(["evaluate", "--data", data, "--splits", splits, "--split", "val", "--runs", *runs,
                             "--out", out_val, "--parity", f"good={par_csv}"])
        check("evaluate (val) runs", code == 0, f"exit {code}")
        opened = pd.read_csv(os.path.join(out_val, "opened_ids.csv"))
        sp_df = pd.read_csv(splits).set_index("patient_id")["split"]
        check("no test patient was opened", not (opened["id"].map(sp_df) == "test").any())
        check("only train (class means) and val patients were opened", set(opened["id"].map(sp_df)) == {"train", "val"})
        cm = json.load(open(os.path.join(out_val, "class_means_train.json")))
        check("class means come only from train patients",
              set(cm["ids"]) == set(sp_df[sp_df == "train"].index) and cm["n_patients"] == 18)
        # independent class means
        s = np.zeros(3); n = np.zeros(3)
        for pid in cm["ids"]:
            mri_p, ct_p = cts[pid]
            r = V.make_ref(ct_p.astype(np.float32)); reg = mri_p > -2.999; c = V.class_map(r)
            for k in range(3):
                s[k] += r[reg & (c == k)].sum(); n[k] += (reg & (c == k)).sum()
        check("class means equal an independent computation",
              all(abs(cm["means"][nm] - s[k] / n[k]) < 1e-3 for k, nm in enumerate(V.CLASS_NAMES)),
              str({k: round(v, 1) for k, v in cm["means"].items()}))
        pp = {r: pd.read_csv(os.path.join(out_val, f"per_patient_{r}.csv")) for r in
              ["good", "good2", "bad", "shift3x", "noise", "odd", "FLOOR_WATER", "FLOOR_ORACLE3"]}
        # floors
        wat_ok, ora_ok = True, True
        for pid in val_ids:
            mri_p, ct_p = cts[pid]
            r = V.make_ref(ct_p.astype(np.float32)); reg = mri_p > -2.999
            w = np.abs(r[reg]).mean()
            wat_ok &= abs(pp["FLOOR_WATER"].set_index("id").loc[pid, "mae"] - w) < 1e-3
            cmean = np.array([cm["means"][nm] for nm in V.CLASS_NAMES])
            o = np.abs(cmean[V.class_map(r)] - r)[reg].mean()
            ora_ok &= abs(pp["FLOOR_ORACLE3"].set_index("id").loc[pid, "mae"] - o) < 1e-3
        check("FLOOR_WATER MAE equals mean |CT| in the region", wat_ok)
        check("FLOOR_ORACLE3 MAE equals an independent computation", ora_ok)
        check("FLOOR_ORACLE3 keeps the true classes (bone/air Dice = 1)",
              (pp["FLOOR_ORACLE3"]["bone_dice"] == 1).all() and (pp["FLOOR_ORACLE3"]["air_dice"] == 1).all())
        check("FLOOR_WATER has Dice 0 and NaN HD95 (empty prediction masks)",
              (pp["FLOOR_WATER"]["bone_dice"] == 0).all() and pp["FLOOR_WATER"]["bone_hd95_mm"].isna().all())
        # models vs floors
        mg, mw, mo = pp["good"]["mae"].mean(), pp["FLOOR_WATER"]["mae"].mean(), pp["FLOOR_ORACLE3"]["mae"].mean()
        check("good model beats both floors", mg < mo < mw, f"good {mg:.1f}, oracle {mo:.1f}, water {mw:.1f}")
        # parity
        txt = open(os.path.join(out_val, "summary.md")).read()
        check("parity vs a naive scorer csv reports OK for all four MAEs", txt.count("-> OK") == 4 and "MISMATCH" not in txt)
        code, _ = run_cli(["evaluate", "--data", data, "--splits", splits, "--split", "val", "--runs", f"good={d_good}",
                           "--out", os.path.join(root, "out_par"), "--parity", f"good={par_csv_bad}",
                           "--class-means", os.path.join(out_val, "class_means_train.json")])
        txt2 = open(os.path.join(root, "out_par", "summary.md")).read()
        check("parity detects a +0.5 HU shift in the scorer csv", "MISMATCH" in txt2)
        # odd inputs
        od = pp["odd"].set_index("id")
        check("missing prediction is flagged, not a crash", od.loc[val_ids[0], "flags"] == "pred_missing")
        check("wrong-shape prediction is flagged, not a crash", str(od.loc[val_ids[1], "flags"]).startswith("shape_mismatch"))
        check("random-noise prediction is flagged low_corr", pp["noise"]["flags"].astype(str).str.contains("low_corr").all())
        check("per-centre columns are present in the summary", {"mae_A", "mae_C", "mae_D"} <= set(pd.read_csv(os.path.join(out_val, "summary.csv")).columns))
        check("floor check section is present and the noise model is reported",
              "Floor check" in txt and "noise" in txt.split("Floor check")[1].split("##")[0])

        # ---- compare -------------------------------------------------------------------------
        code, out = run_cli(["compare", "--dir", out_val, "--pair", "good:bad", "--pair", "good:good2",
                             "--seed-runs", "good", "good2"])
        t = pd.read_csv(os.path.join(out_val, "compare_good__bad.csv")).set_index("metric")
        check("compare: bad minus good has positive MAE delta, 0 patients better, small p",
              t.loc["mae", "delta"] > 0 and t.loc["mae", "n_better"] == 0 and t.loc["mae", "p"] < 0.01,
              f"delta {t.loc['mae','delta']:.1f}, p {t.loc['mae','p']:.4f}")
        check("compare: bootstrap CI excludes 0", t.loc["mae", "ci_lo"] > 0)
        t0 = pd.read_csv(os.path.join(out_val, "compare_good__good2.csv")).set_index("metric")
        check("compare: identical runs give delta 0, p 1", t0.loc["mae", "delta"] == 0 and t0.loc["mae", "p"] == 1.0)
        check("compare: Holm p is at least the raw p", (t["p_holm"] >= t["p"] - 1e-12).all())

        # ---- rank ----------------------------------------------------------------------------
        code, out = run_cli(["rank", "--dir", out_val, "--models", "good,good2,bad", "--n-boot", "300"])
        r = pd.read_csv(os.path.join(out_val, "rank_val.csv")).set_index("model")
        check("rank: two identical models get identical mean rank and both beat the worse model",
              abs(r.loc["good", "mean_rank"] - r.loc["good2", "mean_rank"]) < 1e-12
              and r.loc["good", "mean_rank"] < r.loc["bad", "mean_rank"], f"{r.loc['good','mean_rank']:.3f} vs bad {r.loc['bad','mean_rank']:.3f}")
        check("rank: tied models share P(rank 1) = 0.5", abs(r.loc["good", "P_rank1"] - 0.5) < 1e-9)
        check("rank: worst model has rank 3 in every bootstrap", r.loc["bad", "boot_rank_lo"] == 3 and r.loc["bad", "boot_rank_hi"] == 3)
        code, out = run_cli(["rank", "--dir", out_val, "--models", "good,bad,shift3x", "--n-boot", "300"])
        r = pd.read_csv(os.path.join(out_val, "rank_val.csv")).set_index("model")
        check("rank: clearly best model gets P(rank 1) = 1", r.loc["good", "P_rank1"] == 1.0 and r.loc["good", "rank"] == 1)
        info = json.load(open(os.path.join(out_val, "rank_val_info.json")))
        check("rank: Kendall tau between the two ranking schemes is reported", np.isfinite(info["kendall_tau_rankthenmean_vs_meanthenrank"]))
        code, out = run_cli(["rank", "--dir", out_val, "--models", "good,bad,FLOOR_WATER", "--n-boot", "100"])
        info = json.load(open(os.path.join(out_val, "rank_val_info.json")))
        check("rank: a metric undefined for a model on every patient (HD95 of the water floor) is dropped, not crashed",
              "bone_hd95_mm" in info["panel_dropped"] and code == 0)
        code, out = run_cli(["rank", "--dir", out_val, "--models", "good,bad", "--panel", "me"])
        check("rank: a non-directional metric is refused in the panel", code != 0)

        # ---- test-set guard ------------------------------------------------------------------
        out_test = os.path.join(root, "out_test")
        code, out = run_cli(["evaluate", "--data", data, "--splits", splits, "--split", "test", "--runs", f"good={d_good}", "--out", out_test])
        check("evaluate --split test is refused without an unseal file (exit 2)", code == 2 and not os.path.exists(out_test))
        code, out = run_cli(["evaluate", "--data", data, "--splits", splits, "--split", "test", "--runs", f"good={d_good}",
                             "--out", out_test, "--unseal-file", os.path.join(root, "nope.json")])
        check("evaluate --split test is refused when the unseal file does not exist", code == 2)
        unseal = os.path.join(root, "TEST_UNSEALED.json")
        json.dump({"time": "selftest"}, open(unseal, "w"))
        code, out = run_cli(["evaluate", "--data", data, "--splits", splits, "--split", "test", "--runs", f"good={d_good}",
                             "--out", out_test, "--unseal-file", unseal, "--class-means", os.path.join(out_val, "class_means_train.json")])
        check("evaluate --split test works once the unseal file exists", code == 0)
        code, _ = run_cli(["rank", "--dir", out_test, "--models", "good,FLOOR_WATER"])
        check("rank on test results is refused without an unseal file", code == 2)
        code, _ = run_cli(["compare", "--dir", out_test, "--pair", "FLOOR_WATER:good"])
        check("compare on test results is refused without an unseal file", code == 2)
        code, _ = run_cli(["compare", "--dir", out_test, "--pair", "FLOOR_WATER:good", "--unseal-file", unseal])
        check("compare on test results works with the unseal file", code == 0)
        # a train-only evaluation never touches val/test
        code, out = run_cli(["evaluate", "--data", data, "--splits", splits, "--split", "val", "--runs", f"good={d_good}",
                             "--out", os.path.join(root, "out_lim"), "--limit", "3", "--no-floors"])
        o = pd.read_csv(os.path.join(root, "out_lim", "opened_ids.csv"))
        check("--limit 3 opens exactly 3 validation patients", code == 0 and len(o) == 3 and (o["id"].map(sp_df) == "val").all())
        # class means made with --limit are refused by evaluate
        cm_lim = os.path.join(root, "cm_lim.json")
        run_cli(["class-means", "--data", data, "--splits", splits, "--out", cm_lim, "--limit", "2"])
        code, _ = run_cli(["evaluate", "--data", data, "--splits", splits, "--split", "val", "--runs", f"good={d_good}",
                           "--out", os.path.join(root, "out_cm"), "--class-means", cm_lim])
        check("class means made with --limit are refused", code != 0)
        # splits without centre column: centre comes from the id
        sdf = V.load_splits(os.path.join(root, "splits_no_centre.csv"))
        check("centre is derived from the id when the csv has no centre column", set(sdf["centre"]) == {"A", "C", "D"})
        # parallel workers give the same numbers
        out_w = os.path.join(root, "out_w2")
        code, _ = run_cli(["evaluate", "--data", data, "--splits", splits, "--split", "val", "--runs", f"good={d_good}",
                           "--out", out_w, "--workers", "2", "--class-means", os.path.join(out_val, "class_means_train.json")])
        a = pd.read_csv(os.path.join(out_w, "per_patient_good.csv")).sort_values("id")["mae"].to_numpy()
        b = pp["good"].sort_values("id")["mae"].to_numpy()
        check("--workers 2 gives identical numbers", code == 0 and np.allclose(a, b))

        if bench:
            print("\nbenchmark: one patient 576 x 352 x 90, spacing 1 x 1 x 3 mm")
            shape = (576, 352, 90)
            rngb = np.random.default_rng(3)
            xx, yy, zz = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij", sparse=True)
            body = (((xx - 288) / 150.0) ** 2 + ((yy - 176) / 110.0) ** 2 <= 1) & (zz >= 5) & (zz <= 85)
            ringb = body & (((xx - 288) / 120.0) ** 2 + ((yy - 176) / 85.0) ** 2 >= 1)
            ctb = np.full(shape, -1000.0, np.float32)
            ctb[body] = 40
            ctb[ringb] = 700
            pb = ctb + rngb.normal(0, 40, shape).astype(np.float32)
            t0 = time.time()
            mb = V.compute_metrics(pb, V.make_ref(ctb), body, (1.0, 1.0, 3.0))
            print(f"compute_metrics: {time.time() - t0:.1f} s; mae {mb['mae']:.1f}; bone hd95 {mb['bone_hd95_mm']:.2f} mm")
    finally:
        shutil.rmtree(root, ignore_errors=True)

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} tests passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
