#!/usr/bin/env python3
"""Split-aware wrapper around score_all_26nov/official/official_metrics.py (UNCHANGED; imported, not copied).
Only the patient list is replaced: --split val (34 ids) or --split test (31 ids, needs an existing --unseal-file).
Usage: official_metrics_split.py --split val|test [--unseal-file F] --out DIR [--workers K] name=dir ...
"""
import csv, os, sys
sys.path.insert(0, "/path/to/project/score_all_26nov/official")
import official_metrics as om  # noqa: E402


def ids_for(split):
    rows = list(csv.DictReader(open(om.SPL)))
    ids = sorted(r["patient_id"] for r in rows if r["split"].strip().lower() == split)
    assert len(ids) == {"val": 34, "test": 31}[split], (split, len(ids))
    return ids


if __name__ == "__main__":
    argv = sys.argv[1:]
    split = argv[argv.index("--split") + 1]; del argv[argv.index("--split"):argv.index("--split") + 2]
    unseal = None
    if "--unseal-file" in argv:
        unseal = argv[argv.index("--unseal-file") + 1]; del argv[argv.index("--unseal-file"):argv.index("--unseal-file") + 2]
    if split not in ("val", "test"):
        raise SystemExit("split must be val or test")
    if split == "test" and not (unseal and os.path.exists(unseal)):
        raise SystemExit("REFUSED: test split is sealed; pass an existing --unseal-file")
    om.val_ids = lambda: ids_for(split)
    sys.argv = [om.__file__] + argv
    om.main()
