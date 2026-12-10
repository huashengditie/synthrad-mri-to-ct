#!/usr/bin/env bash
# OPENS THE SEALED TEST SET: scores the test patients of a finished queue and compares with the notebook models.
#   usage (on the cluster, in the package folder):   CONFIRM=YES bash pbs/score_test.sh [OUT_DIR]
# Submits one job (needs no GPU, but uses the same resource line as the others); result: <OUT>/RESULTS_test.md. Use it once, when the design is final.
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${BASE:-$HOME/project}"; VENV="${VENV:-$BASE/.venv}"; DATA="${DATA:-$BASE/SynthRAD2025}"
SPLIT_SRC="${SPLIT_SRC:-$BASE/work_04/preprocessed_2d/patient_splits.csv}"; NB04_RUNS="${NB04_RUNS:-$BASE/work_04/runs}"
HU_MAX="${HU_MAX:-2000}"; SEL="${SEL:-select=1:ncpus=8:mem=64gb:ngpus=1}"   # same resource line as the other jobs (the scoring itself needs no GPU)
OUT="${1:-$(ls -dt "$BASE"/work_v4/*/ 2>/dev/null | grep -v '_smoke/$' | head -1)}"; OUT="${OUT%/}"
die() { echo "ERROR: $*" >&2; exit 1; }
[ -f "$OUT/RESULTS_val.md" ] || die "$OUT/RESULTS_val.md is missing: the validation finish job has not completed"
[ ! -f "$OUT/RESULTS_test.md" ] || die "$OUT/RESULTS_test.md exists: the test set was already scored for this run"
ls "$NB04_RUNS"/*/eval_test.csv >/dev/null 2>&1 || die "no <model>/eval_test.csv below $NB04_RUNS: the notebook runs to compare with are needed now (set NB04_RUNS=...)"
[ "${CONFIRM:-}" = YES ] || die "this scores the sealed TEST patients. If the design is final, run:  CONFIRM=YES bash pbs/score_test.sh $OUT"
PQ=""; [ -n "${PROJECT:-}" ] && PQ="${PQ}#PBS -P ${PROJECT}"$'\n'; [ -n "${QUEUE:-}" ] && PQ="${PQ}#PBS -q ${QUEUE}"$'\n'
mkdir -p "$OUT/pbs"
{ printf '#!/bin/bash\n#PBS -N s6score\n%s#PBS -j oe\n#PBS -l %s\n#PBS -l walltime=03:00:00\n' "$PQ" "$SEL"
  echo 'cd "${PBS_O_WORKDIR:-.}"'
  echo "export PKG=\"$PKG\" OUT=\"$OUT\" VENV=\"$VENV\" DATA=\"$DATA\" SPLIT_SRC=\"$SPLIT_SRC\" NB04_RUNS=\"$NB04_RUNS\" HU_MAX=\"$HU_MAX\" SCORE_SPLIT=test"
  echo "date '+%F %T' > \"$OUT/TEST_SCORED.txt\""
  echo "bash $PKG/pbs/job_finish.sh"; } > "$OUT/pbs/score_test.pbs"
(cd "$OUT/logs" && qsub "$OUT/pbs/score_test.pbs")
echo "submitted. Result: $OUT/RESULTS_test.md"
