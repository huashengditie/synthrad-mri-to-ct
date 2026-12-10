"""Render Fig. 4 (task 7) and centre-C alignment PNGs (task 8) from slices saved by heavy_tasks.py.
Images are shown as stored (no registration, no resampling); display: rows = posterior->down, cols = patient left->right
of the viewer (radiological), pixel aspect from the voxel spacing."""
import json, glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors

R = "/path/to/project"
O = f"{R}/paper_v1"
plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def disp(a):
    return np.asarray(a).T  # (x=L, y=P) -> rows P (anterior up), cols L


def crop_box(body, pad=6):
    b = disp(body)
    r, c = np.flatnonzero(b.any(1)), np.flatnonzero(b.any(0))
    return slice(max(r[0] - pad, 0), r[-1] + 1 + pad), slice(max(c[0] - pad, 0), c[-1] + 1 + pad)


def mri_win(mri, body):
    v = mri[body]
    return np.percentile(v, 1), np.percentile(v, 99)


# ------------------------------------------------------------------ Fig. 4
sel = json.load(open(f"{O}/work/fig4_selection.json"))
pp = pd.read_csv(f"{R}/score_all_26nov/val_all/per_patient_blend.csv").set_index("id")
pu = pd.read_csv(f"{R}/score_all_26nov/val_all/per_patient_unet8.csv").set_index("id")
pq = pd.read_csv(f"{R}/score_all_26nov/val_all/per_patient_unetpp5.csv").set_index("id")
roles = ["typical", "failed"]
D = {r: np.load(f"{O}/work/fig4_{r}.npz") for r in roles}
cols = ["MRI", "Reference CT", "U-Net 54M", "UNet++ 2.5D", "BLEND", "BLEND − CT"]
boxes = {r: crop_box(D[r]["body"]) for r in roles}
hts = [(boxes[r][0].stop - boxes[r][0].start) * float(D[r]["spacing"][1]) for r in roles]
wds = [(boxes[r][1].stop - boxes[r][1].start) * float(D[r]["spacing"][0]) for r in roles]
W = 12.2 / 2.54
panel_w = (W - 0.75) / 6
H = sum(panel_w * h / w for h, w in zip(hts, wds)) + 0.75
fig = plt.figure(figsize=(W, H))
gs = fig.add_gridspec(2, 6, left=0.07, right=0.995, top=1 - 0.17 / H, bottom=0.58 / H, wspace=0.03, hspace=0.06,
                      height_ratios=[h / w for h, w in zip(hts, wds)])
info = [f"Fig. 4 selection (rule, not by eye): {sel['rule']}; n(A+C val) = {sel['n_AC']}",
        "Slice = axial slice with the most reference-CT voxels >= 250 HU inside the body (MRI > -2.999).",
        "Display: CT/sCT window [-1000, 1500] HU; error map BLEND - CT, diverging colormap fixed [-500, 500] HU; "
        "MRI window = 1st-99th percentile of body voxels of the shown slice. Outside the body the error map is grey.", ""]
for i, r in enumerate(roles):
    d = D[r]; pid = str(d["pid"]); body = d["body"]
    rs, cs = boxes[r]
    sx, sy = float(d["spacing"][0]), float(d["spacing"][1])
    lo, hi = mri_win(d["mri"], body)
    err = np.where(body, d["blend"] - d["ct"], np.nan)
    ims = [(d["mri"], "gray", lo, hi), (d["ct"], "gray", -1000, 1500), (d["unet8_rec"], "gray", -1000, 1500),
           (d["unetpp_25d5"], "gray", -1000, 1500), (d["blend"], "gray", -1000, 1500), (err, "RdBu_r", -500, 500)]
    for j, (a, cm, vmin, vmax) in enumerate(ims):
        ax = fig.add_subplot(gs[i, j])
        cmap = plt.get_cmap(cm).copy(); cmap.set_bad("0.6")
        h = ax.imshow(disp(a)[rs, cs], cmap=cmap, vmin=vmin, vmax=vmax, aspect=sy / sx, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_title(cols[j], fontsize=7, pad=2)
        if j == 0:
            ax.set_ylabel(f"{r}\n{pid}", fontsize=7, labelpad=2)
        if j == 5 and i == 1:
            hd = h
        if j == 2 and i == 1:
            hc = h
    c = pp.loc[pid]
    info.append(f"{r}: {pid} centre {c['centre']} axial slice index {int(d['k'])} of {int(d['nz'])} "
                f"(0 = inferior), bone voxels in slice {int(d['bone_vox'])}, spacing {tuple(float(x) for x in d['spacing'])} mm")
    info.append(f"  BLEND: body MAE {c['mae']:.2f} HU, bone MAE {c['mae_bone']:.2f}, soft MAE {c['mae_soft']:.2f}, "
                f"air MAE {c['mae_air']:.2f}, bone Dice {c['bone_dice']:.3f}, bone HD95 {c['bone_hd95_mm']:.2f} mm, ME {c['me']:.2f} HU")
    info.append(f"  U-Net 54M (unet8_rec) body MAE {pu.loc[pid, 'mae']:.2f} HU; UNet++ 2.5D (unetpp_25d5, no TTA) body MAE "
                f"{pq.loc[pid, 'mae']:.2f} HU   (patient-level, all slices; from score_all_26nov/val_all)")
cax = fig.add_axes([0.07 + 4.15 * (0.925 / 6), 0.30 / H, 1.75 * (0.925 / 6), 0.07 / H])
cb = fig.colorbar(hd, cax=cax, orientation="horizontal"); cb.set_ticks([-500, 0, 500]); cb.ax.tick_params(labelsize=7, length=2, pad=1)
cb.set_label("BLEND − CT (HU)", fontsize=7, labelpad=1)
cax2 = fig.add_axes([0.07 + 1.15 * (0.925 / 6), 0.30 / H, 2.6 * (0.925 / 6), 0.07 / H])
cb2 = fig.colorbar(hc, cax=cax2, orientation="horizontal"); cb2.set_ticks([-1000, 0, 1000, 1500]); cb2.ax.tick_params(labelsize=7, length=2, pad=1)
cb2.set_label("CT / sCT (HU)", fontsize=7, labelpad=1)
fig.savefig(f"{O}/fig4_qualitative.pdf"); fig.savefig(f"{O}/fig4_qualitative.png", dpi=300)
open(f"{O}/fig4_info.txt", "w").write("\n".join(info) + "\n")
print("\n".join(info))

# ------------------------------------------------------------------ task 8: centre C alignment check
os.makedirs(f"{O}/alignment_C", exist_ok=True)
for f in sorted(glob.glob(f"{O}/work/fig_alignC_*.npz")):
    d = np.load(f); pid = str(d["pid"])
    assert pid.startswith("1HNC"), pid  # never images of centre D
    sx, sy = float(d["spacing"][0]), float(d["spacing"][1])
    fig, axs = plt.subplots(3, 3, figsize=(12.2 / 2.54, 12.2 / 2.54 * 0.95), constrained_layout=True)
    for i in range(3):
        mri, ct, body = d["mri"][:, :, i], d["ct"][:, :, i], d["body"][:, :, i]
        rs, cs = crop_box(body, pad=10)
        lo, hi = mri_win(mri, body) if body.any() else (mri.min(), mri.max())
        pct = (25, 50, 75)[i]
        for j in range(3):
            ax = axs[i, j]
            if j == 1:
                ax.imshow(disp(ct)[rs, cs], cmap="gray", vmin=-1000, vmax=1500, aspect=sy / sx, interpolation="nearest")
            else:
                ax.imshow(disp(mri)[rs, cs], cmap="gray", vmin=lo, vmax=hi, aspect=sy / sx, interpolation="nearest")
            if j == 2:
                ax.contour(disp(ct >= 250)[rs, cs].astype(float), levels=[0.5], colors=["#E69F00"], linewidths=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(["MRI", "CT [-1000, 1500] HU", "MRI + CT bone (≥250 HU)"][j], fontsize=7)
            if j == 0:
                ax.set_ylabel(f"{pct}% body z\nslice {int(d['ks'][i])}", fontsize=7)
    fig.suptitle(f"{pid} (centre C, validation) — no registration applied", fontsize=7)
    fig.savefig(f"{O}/alignment_C/{pid}_alignment.png", dpi=200)
    plt.close(fig)
print("alignment PNGs:", len(glob.glob(f"{O}/alignment_C/*.png")))
