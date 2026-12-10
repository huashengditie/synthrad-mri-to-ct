"""Blend the predictions of two models, choosing the blend on the VALIDATION cases only, then writing the TEST volumes once.
  A = general model (e.g. kunet_rec), B = specialist (e.g. kunet_bw, better bone).
  candidates: global   out = (1-a)*A + a*B,  a in 0..1 step 0.1
              gated    out = (1-w)*A + w*B,  w = clip((m - lo)/width, 0, 1),  m = (A+B)/2 in HU  (B used where the CT is predicted dense)
Selection criterion: lowest overall MAE on the validation cases (masked by the MRI body mask, clipped to [-1024, HU_MAX]).
  python mri2ct/blend.py select --config C --a_val DIR --b_val DIR --out sel.json
  python mri2ct/blend.py apply  --config C --a_test DIR --b_test DIR --sel sel.json --out_dir DIR
Final numbers always come from the unmodified evaluate.py on the written test volumes."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import HU_MAX, HU_MIN, read_case, read_volume, write_like  # noqa: E402


def candidates():
    c = [{"kind": "global", "alpha": round(a, 2)} for a in np.arange(0.0, 1.01, 0.1)]
    c += [{"kind": "gated", "lo": lo, "width": w} for lo in (0, 100, 200, 300) for w in (100, 300)]
    return c


def blend(a, b, cand):
    a, b = a.astype(np.float32), b.astype(np.float32)
    if cand["kind"] == "global":
        w = cand["alpha"]
    else:
        w = np.clip(((a + b) / 2.0 - cand["lo"]) / cand["width"], 0.0, 1.0)
    return np.clip((1.0 - w) * a + w * b, HU_MIN, HU_MAX)


def tissue_mae(sct, ct, mask):
    m = mask > 0
    ct, sct = np.clip(ct[m], HU_MIN, HU_MAX), np.clip(sct[m], HU_MIN, HU_MAX)
    e = np.abs(sct - ct)
    out = {"mae": float(e.mean())}
    for k, sel in (("air", ct < -500), ("soft", (ct >= -500) & (ct <= 300)), ("bone", ct > 300)):
        out["mae_" + k] = float(e[sel].mean()) if sel.any() else float("nan")
    return out


def rd(d, c):
    return read_volume(os.path.join(d, f"{c}.nii.gz"))


def select(a):
    cfg = yaml.safe_load(open(a.config))
    cases = pd.read_csv(cfg["paths"]["split"]).query("split == 'val'").patient_id.tolist()
    cands = candidates()
    rows = []
    for c in cases:
        d = read_case(cfg["paths"]["raw_data"], c)
        A, B = rd(a.a_val, c), rd(a.b_val, c)
        for i, cand in enumerate(cands):
            rows.append({"case": c, "i": i, **tissue_mae(blend(A, B, cand), d["ct"], d["mask"])})
    df = pd.DataFrame(rows)
    g = df.groupby("i")[["mae", "mae_bone", "mae_soft", "mae_air"]].mean()
    g["cand"] = [json.dumps(cands[i]) for i in g.index]
    print(g.round(2).to_string())
    best = int(g.mae.idxmin())
    print(f"\nselected on {len(cases)} validation cases: {cands[best]}  val MAE {g.mae[best]:.2f}"
          f" (A alone {g.mae[0]:.2f}, B alone {g.mae[10]:.2f})")
    json.dump({"selected": cands[best], "val_table": json.loads(g.round(3).to_json(orient="index"))}, open(a.out, "w"), indent=1)


def apply(a):
    cfg = yaml.safe_load(open(a.config))
    cand = json.load(open(a.sel))["selected"]
    cases = pd.read_csv(cfg["paths"]["split"]).query("split == @a.split").patient_id.tolist()
    for c in cases:
        d = read_case(cfg["paths"]["raw_data"], c)
        out = blend(rd(a.a_test, c), rd(a.b_test, c), cand)
        write_like(np.round(out).astype(np.int16), d["ct_img"], os.path.join(a.out_dir, f"{c}.nii.gz"))
    print(f"wrote {len(cases)} blended {a.split} volumes ({cand}) to {a.out_dir}")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select"); s.add_argument("--config", required=True); s.add_argument("--a_val", required=True)
    s.add_argument("--b_val", required=True); s.add_argument("--out", required=True)
    p = sub.add_parser("apply"); p.add_argument("--config", required=True); p.add_argument("--a_test", required=True)
    p.add_argument("--b_test", required=True); p.add_argument("--sel", required=True); p.add_argument("--out_dir", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"], help="which patients to write (the files given as --a_test/--b_test must hold them)")
    a = ap.parse_args()
    select(a) if a.cmd == "select" else apply(a)


if __name__ == "__main__":
    main()
