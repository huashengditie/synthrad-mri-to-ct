"""Tasks 5-8 (heavy part) for paper_v1. VALIDATION patients only (34). Reads existing predictions; writes only under
paper_v1. Uses the scorer of score_all_26nov (validate.py) for loading, reference CT (round(clip(CT,-1024,3000))),
body mask (MRI > -2.999) and the boundary-shell metric, so the numbers are on exactly the same voxels.

phase 1: body MAE of every model, checked against results_table.csv (tolerance 0.01 HU). Stops if any fails.
phase 2: MSE, SSIM, LPIPS per patient and model; BLEND shell/interior MAE and z-third MAE; figure slices.
"""
import os, sys, json, time, argparse
import multiprocessing as mp
import numpy as np, pandas as pd

R = "/path/to/project"
sys.path.insert(0, f"{R}/winner_nnsyn/pkg/lab")
import validate as bv  # noqa: E402

O = f"{R}/paper_v1"
DATA = f"{R}/SynthRAD2025/SynthRAD2025"
SPL = f"{R}/patient_splits_candidate_221.csv"
V6 = f"{R}/work_v4/v6_hu2000_e80/results/pred_val"
S = f"{R}/score_all_26nov"
# paper name -> (prediction dir, scoring name in score_all_26nov)
MODELS = {
    "B0_s42": (f"{R}/exp/runs/B0_s42/val_pred", "B0_s42"),
    "B0_s43": (f"{R}/exp/runs/B0_s43/val_pred", "B0_s43"),
    "B0_s44": (f"{R}/exp/runs/B0_s44/val_pred", "B0_s44"),
    "w1": (f"{R}/winner_nnsyn/w1/pred_val", "w1"),
    "unet8_rec": (f"{V6}/unet8_rec/unet", "unet8"),
    "kunet_rec": (f"{V6}/kunet_rec/unet", "kunet"),
    "unetpp_d1": (f"{V6}/unetpp_d1/unet", "unetpp5_1slice"),
    "unetpp_25d5": (f"{V6}/unetpp_25d5/unet", "unetpp5"),
    "unetpp_25d5_s43": (f"{V6}/unetpp_25d5_s43/unet", "unetpp5_s43"),
    "unetpp_25d5_bw": (f"{V6}/unetpp_25d5_bw/unet", "unetpp5_bw2"),
    "unetpp_25d5_tta": (f"{V6}/unetpp_25d5_tta/unet", "unetpp5_tta"),
    "unetpp_25d5_bw_tta": (f"{V6}/unetpp_25d5_bw_tta/unet", "unetpp5_bw2_tta"),
    "ens3": (f"{V6}/ens3/unet", "ens3"),
    "blend": (f"{V6}/blend/unet", "blend"),
}
LO, HI = bv.CT_LO, bv.CT_HI


def val_rows():
    splits = bv.load_splits(SPL)
    files = bv.index_files(DATA)
    rows = bv.select_patients(splits, files, "val", {"val"})  # refuses any other split
    assert len(rows) == 34, len(rows)
    assert set(rows["split"]) == {"val"}
    return rows, files


def load_case(pid, files):
    mri, _, _ = bv.load_nii(files[pid]["MRI"])
    ct, spacing, _ = bv.load_nii(files[pid]["CT"])
    ref = bv.make_ref(ct)
    region = mri > bv.MASK_THR
    return mri, ref, region, spacing


def load_pred(name, pid):
    p = bv.find_pred(MODELS[name][0], pid)
    if p is None:
        return None
    pred, _, _ = bv.load_nii(p)
    return np.clip(pred, LO, HI)


# ---------------------------------------------------------------- phase 1
def p1_worker(job):
    pid, centre, files = job
    _, ref, region, _ = load_case(pid, files)
    out = []
    for name in MODELS:
        pred = load_pred(name, pid)
        mae = float(np.abs(pred - ref)[region].mean()) if pred is not None and pred.shape == ref.shape else np.nan
        out.append({"id": pid, "centre": centre, "model": name, "mae": mae})
    return out


# ---------------------------------------------------------------- phase 2
_LP = None


def lpips_model():
    global _LP
    if _LP is None:
        import torch, lpips
        torch.set_num_threads(1)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _LP = (lpips.LPIPS(net="alex", verbose=False).to(dev).eval(), dev)
    return _LP


def lpips_crops(img_m11, region, ks):
    crops = []
    for k in ks:
        m = region[:, :, k]
        xs, ys = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        c = img_m11[xs[0]:xs[-1] + 1, ys[0]:ys[-1] + 1, k]
        px, py = max(0, 64 - c.shape[0]), max(0, 64 - c.shape[1])
        if px or py:
            c = np.pad(c, ((px // 2, px - px // 2), (py // 2, py - py // 2)), constant_values=-1.0)
        crops.append(c.astype(np.float32))
    return crops


def p2_worker(job):
    import torch
    from skimage.metrics import structural_similarity
    pid, centre, files = job
    t0 = time.time()
    mri, ref, region, spacing = load_case(pid, files)
    nx, ny, nz = ref.shape
    ref01 = (ref - LO) / (HI - LO)
    ref01[~region] = 0.0
    ref_m11 = ref01 * 2 - 1
    sl_ssim = [k for k in range(nz) if region[:, :, k].any()]
    sl_lp = [k for k in range(nz) if region[:, :, k].sum() >= 0.01 * nx * ny]
    ref_crops = lpips_crops(ref_m11, region, sl_lp)
    net, dev = lpips_model()
    rows, extra = [], None
    for name in MODELS:
        pred = load_pred(name, pid)
        d = pred - ref
        rec = {"id": pid, "centre": centre, "model": name,
               "mae": float(np.abs(d)[region].mean()), "mse": float((d.astype(np.float64) ** 2)[region].mean())}
        p01 = (pred - LO) / (HI - LO)
        p01[~region] = 0.0
        s_sum, s_n = 0.0, 0
        for k in sl_ssim:
            _, smap = structural_similarity(ref01[:, :, k].astype(np.float64), p01[:, :, k].astype(np.float64),
                                            data_range=1.0, gaussian_weights=True, sigma=1.5,
                                            use_sample_covariance=False, full=True)
            m = region[:, :, k]
            s_sum += float(smap[m].sum()); s_n += int(m.sum())
        rec["ssim"] = s_sum / s_n
        pc = lpips_crops(p01 * 2 - 1, region, sl_lp)
        vals = []
        with torch.no_grad():
            for a, b in zip(ref_crops, pc):
                ta = torch.from_numpy(a)[None, None].repeat(1, 3, 1, 1).to(dev)
                tb = torch.from_numpy(b)[None, None].repeat(1, 3, 1, 1).to(dev)
                vals.append(float(net(ta, tb).item()))
        rec["lpips"] = float(np.mean(vals)); rec["lpips_n_slices"] = len(vals); rec["ssim_n_slices"] = len(sl_ssim)
        rows.append(rec)
        if name == "blend":
            m = bv.compute_metrics(pred, ref, region, spacing)
            zs = np.flatnonzero(region.any(axis=(0, 1)))
            z0, z1 = zs[0], zs[-1] + 1
            edges = np.round(z0 + (z1 - z0) * np.array([0, 1 / 3, 2 / 3, 1])).astype(int)
            ae = np.abs(d)
            thirds = {}
            for nm, a, b in zip(("inferior", "middle", "superior"), edges[:-1], edges[1:]):
                rr = region[:, :, a:b]
                thirds[f"mae_{nm}"] = float(ae[:, :, a:b][rr].mean()) if rr.any() else np.nan
                thirds[f"z_{nm}"] = f"{a}-{b - 1}"
            extra = {"id": pid, "centre": centre, "mae": rec["mae"], "boundary3mm_mae": m["shell_mae"],
                     "other_body_mae": m["interior_mae"], "frac_vox_boundary3mm": m["frac_vox_in_shell"],
                     "mae_bone": m["mae_bone"], "mae_air": m["mae_air"], "bone_hd95_mm": m["bone_hd95_mm"],
                     "body_z_first": int(z0), "body_z_last": int(z1 - 1), **thirds}
    print(f"{pid} done in {time.time() - t0:.0f}s", flush=True)
    return rows, extra


# ---------------------------------------------------------------- figure slices
def fig_data(rows, files, pp_blend):
    os.makedirs(f"{O}/work", exist_ok=True)
    ac = pp_blend[pp_blend.centre.isin(["A", "C"])].sort_values(["mae", "id"]).reset_index(drop=True)
    n = len(ac)
    typical = ac.loc[(n - 1) // 2]  # lower of the two middle ones when n is even
    failed = ac.loc[n - 1]
    sel = {"typical": typical["id"], "failed": failed["id"], "n_AC": n,
           "rule": "A+C val patients sorted by BLEND body MAE (per_patient_blend.csv); typical=index (n-1)//2, failed=max"}
    for role in ("typical", "failed"):
        pid = sel[role]
        mri, ref, region, spacing = load_case(pid, files)
        cnt = ((ref >= bv.BONE_T) & region).sum(axis=(0, 1))
        k = int(np.argmax(cnt))
        np.savez_compressed(f"{O}/work/fig4_{role}.npz", mri=mri[:, :, k], ct=ref[:, :, k], body=region[:, :, k],
                            unet8_rec=load_pred("unet8_rec", pid)[:, :, k],
                            unetpp_25d5=load_pred("unetpp_25d5", pid)[:, :, k],
                            blend=load_pred("blend", pid)[:, :, k], k=k, nz=ref.shape[2],
                            spacing=np.array(spacing), bone_vox=int(cnt[k]), pid=pid)
    cC = rows[rows.centre == "C"]["id"].tolist()
    for pid in cC:
        mri, ref, region, spacing = load_case(pid, files)
        zs = np.flatnonzero(region.any(axis=(0, 1)))
        ks = [int(round(zs[0] + f * (zs[-1] - zs[0]))) for f in (0.25, 0.5, 0.75)]
        np.savez_compressed(f"{O}/work/fig_alignC_{pid}.npz", mri=mri[:, :, ks], ct=ref[:, :, ks],
                            body=region[:, :, ks], ks=np.array(ks), spacing=np.array(spacing), pid=pid,
                            z0=zs[0], z1=zs[-1])
    return sel


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    rows, files = val_rows()
    rows = rows.reset_index(drop=True)
    pd.DataFrame({"id": rows["id"], "centre": rows["centre"]}).to_csv(f"{O}/work/opened_ids.csv", index=False)
    jobs = [(r.id, r.centre, {r.id: files[r.id]}) for r in rows.itertuples()]
    ctx = mp.get_context("spawn")
    # phase 1
    t = time.time()
    with ctx.Pool(a.workers) as pool:
        p1 = pd.DataFrame([x for lst in pool.map(p1_worker, jobs) for x in lst])
    p1.to_csv(f"{O}/work/phase1_mae.csv", index=False)
    rt = pd.read_csv(f"{S}/results_table.csv").set_index("run")
    chk = []
    for name, (_, sname) in MODELS.items():
        mine = p1[p1.model == name]
        pp = pd.read_csv(f"{S}/val_all/per_patient_{sname}.csv").set_index("id")
        dpp = (mine.set_index("id")["mae"] - pp.loc[mine["id"], "mae"]).abs().max()
        chk.append({"model": name, "score_name": sname, "n": int(mine["mae"].notna().sum()),
                    "mae_mine": mine["mae"].mean(), "mae_results_table": rt.loc[sname, "mae"],
                    "abs_diff": abs(mine["mae"].mean() - rt.loc[sname, "mae"]), "max_abs_diff_per_patient": dpp})
    chk = pd.DataFrame(chk)
    chk["pass"] = (chk["abs_diff"] <= 0.01) & (chk["n"] == 34)
    chk.to_csv(f"{O}/extra_metrics_mae_check.csv", index=False)
    print(chk.to_string(), flush=True)
    print(f"phase 1 {time.time() - t:.0f}s", flush=True)
    if not chk["pass"].all():
        print("MAE CHECK FAILED: task 5 stopped", flush=True)
        ok5 = False
    else:
        ok5 = True
    # phase 2 (task 6 and 8 numbers come out of the same pass; task-5 metrics are saved only when ok5)
    t = time.time()
    with ctx.Pool(a.workers) as pool:
        res = pool.map(p2_worker, jobs)
    print(f"phase 2 {time.time() - t:.0f}s", flush=True)
    per = pd.DataFrame([x for r_, _ in res for x in r_])
    ext = pd.DataFrame([e for _, e in res])
    if ok5:
        per.to_csv(f"{O}/extra_metrics_per_patient.csv", index=False)
        g = per.groupby("model", sort=False)[["mae", "mse", "ssim", "lpips"]]
        summ = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
        summ.insert(0, "n", per.groupby("model", sort=False).size())
        summ = summ[["n"] + [c for m in ("mae", "mse", "ssim", "lpips") for c in (f"{m}_mean", f"{m}_sd")]]
        summ.reindex(list(MODELS)).to_csv(f"{O}/extra_metrics_summary.csv")
    ext.to_csv(f"{O}/work/blend_extra_per_patient.csv", index=False)
    pp_blend = pd.read_csv(f"{S}/val_all/per_patient_blend.csv")
    sel = fig_data(rows, files, pp_blend)
    json.dump(sel, open(f"{O}/work/fig4_selection.json", "w"), indent=1, default=str)
    print("selection", sel, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
