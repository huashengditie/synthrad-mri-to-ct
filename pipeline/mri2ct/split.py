"""Patient-level 70/15/15 split, stratified by centre (letter after 'HN' in the case id, e.g. 1HNA099 -> A).

Usage: python mri2ct/split.py --data_dir <DATA_DIR> --out splits/split_seed42.csv
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

from common import SEED, discover


def centre_of(case_id):
    m = re.match(r"\d?HN([A-Z])", case_id)
    return m.group(1) if m else "?"


def make_split(cases, seed=SEED, frac=(0.70, 0.15, 0.15)):
    rng = np.random.default_rng(seed)
    rows = []
    df = pd.DataFrame({"patient_id": sorted(cases)})
    df["centre"] = df.patient_id.map(centre_of)
    for centre, g in df.groupby("centre", sort=True):
        ids = g.patient_id.to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        n_test = int(round(frac[2] * n))
        n_val = int(round(frac[1] * n))
        for i, pid in enumerate(ids):
            split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            rows.append((pid, centre, split))
    return pd.DataFrame(rows, columns=["patient_id", "centre", "split"]).sort_values("patient_id")


def assert_no_leakage(split_df):
    """Every patient appears exactly once, in exactly one split."""
    assert split_df.patient_id.is_unique, "patient appears in more than one split row"
    sets = {s: set(g.patient_id) for s, g in split_df.groupby("split")}
    for a in sets:
        for b in sets:
            if a < b:
                assert not (sets[a] & sets[b]), f"leakage between {a} and {b}"
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="splits/split_seed42.csv")
    args = ap.parse_args()
    cases = list(discover(args.data_dir))          # every <id>_MRI.nii.gz / <id>_CT.nii.gz pair
    df = make_split(cases)
    assert_no_leakage(df)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    counts = pd.crosstab(df.centre, df.split, margins=True)
    print(counts)
    counts.to_csv(os.path.join(os.path.dirname(args.out), "split_counts_by_centre.csv"))


if __name__ == "__main__":
    main()
