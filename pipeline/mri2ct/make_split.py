"""Convert the split of the reference notebook (04) into the v4 split format, so both pipelines train / validate / test on
exactly the same patients.

  python mri2ct/make_split.py --nb04_splits <WORK>/preprocessed_2d/patient_splits.csv --data_dir <SynthRAD2025> --out splits/split_nb04.csv

notebook file: patient_id, group (e.g. 1HNA), split        ->   v4 file: patient_id, centre (A/C/D), split, group
"""
import argparse
import os

import pandas as pd

from common import discover
from split import assert_no_leakage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb04_splits", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="splits/split_nb04.csv")
    ap.add_argument("--smoke", default=None, help="e.g. 2,1,2 = keep only 2 train / 1 val / 2 test patients (one per centre in turn) for a quick end-to-end check")
    a = ap.parse_args()
    sp = pd.read_csv(a.nb04_splits)
    assert {"patient_id", "group", "split"} <= set(sp.columns), f"unexpected columns {list(sp.columns)}"
    assert set(sp.split) == {"train", "val", "test"}, set(sp.split)
    have = set(discover(a.data_dir))
    missing = sorted(set(sp.patient_id) - have)
    assert not missing, f"{len(missing)} patients of the split have no NIfTI pair in {a.data_dir}: {missing[:5]}"
    extra = sorted(have - set(sp.patient_id))
    if extra:
        print(f"note: {len(extra)} patients in the data folder are not in the split and are ignored: {extra[:5]}")
    out = pd.DataFrame({"patient_id": sp.patient_id, "centre": sp.group.str[-1], "split": sp.split, "group": sp.group})
    out = out.sort_values("patient_id")
    if a.smoke:
        keep = []
        for split, n in zip(("train", "val", "test"), map(int, a.smoke.split(","))):
            parts = [g.patient_id.tolist() for _, g in out[out.split == split].groupby("centre")]
            keep += [p for i in range(n) for p in [parts[i % len(parts)][i // len(parts)]]]
        out = out[out.patient_id.isin(keep)]
        print("SMOKE split:", out[["patient_id", "split"]].values.tolist())
    assert_no_leakage(out)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    print(pd.crosstab(out.centre, out.split, margins=True))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
