#!/usr/bin/env bash
# ONE COMMAND that queues the whole experiment on a PBS Pro GPU cluster:
#   smoke test (2+1+2 patients, 1 epoch)  ->  prep (split + native-grid cache)  ->  6 training jobs (one GPU each, see pbs/tags.sh)
#   ->  finish (flip-TTA ensemble of 3 UNet++, validation-chosen blend with the bone-weighted one, notebook-04 scoring,
#       LADDER.md = step-by-step paired comparison, comparison with the notebook models)
# Jobs depend on each other (afterok), so nothing starts if an earlier step fails.
#
# usage (on the cluster, inside the unpacked package folder):   bash pbs/submit_all.sh
# options (environment variables, all optional):
#   BASE=$HOME/project          where the notebook run lives (.venv, SynthRAD2025, work_04)
#   VENV, DATA, SPLIT_SRC, NB04_RUNS   override single paths (defaults derive from BASE)
#   HU_MAX=2000                    CT window top; 2000 = v4 recipe, 3000 = the notebook's window
#   EPOCHS=80                      v4 recipe (the notebook models use 50)
#   WALL_H=8                       walltime (hours) of every training job
#   NAME=v6_hu2000_e80             name of this experiment (output folder $BASE/work_v4/NAME)
#   SEQUENTIAL=1                   run the six trainings one after another instead of all at once
#   SCORE_SPLIT=val                finish scores the validation patients (default; test stays sealed). Test: CONFIRM=YES bash pbs/score_test.sh
#   SKIP_SMOKE=1                   skip the smoke test      DRY_RUN=1   write the job files, submit nothing
#   PROJECT=<code> QUEUE=<name>    only if qsub asks for them (see your cluster documentation)
#   SEL="select=1:ncpus=8:mem=64gb:ngpus=1"   PBS resource line of every job
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PKG/pbs/tags.sh"
BASE="${BASE:-$HOME/project}"
VENV="${VENV:-$BASE/.venv}"; DATA="${DATA:-$BASE/SynthRAD2025}"
SPLIT_SRC="${SPLIT_SRC:-$BASE/work_04/preprocessed_2d/patient_splits.csv}"
NB04_RUNS="${NB04_RUNS:-$BASE/work_04/runs}"
HU_MAX="${HU_MAX:-2000}"; EPOCHS="${EPOCHS:-80}"; WALL_H="${WALL_H:-8}"
NAME="${NAME:-v6_hu${HU_MAX}_e${EPOCHS}}"
OUT="${OUT:-$BASE/work_v4/$NAME}"; OUT_SMOKE="${OUT}_smoke"
SEL="${SEL:-select=1:ncpus=8:mem=64gb:ngpus=1}"
PQ=""; [ -n "${PROJECT:-}" ] && PQ="${PQ}#PBS -P ${PROJECT}"$'\n'; [ -n "${QUEUE:-}" ] && PQ="${PQ}#PBS -q ${QUEUE}"$'\n'
die() { echo "ERROR: $*" >&2; exit 1; }

echo "== checks =="
[ -x "$VENV/bin/python" ] || die "no Python environment at $VENV (run the notebook setup first, or set VENV=...)"
[ -d "$DATA" ] || die "no data folder $DATA"
[ -f "$SPLIT_SRC" ] || die "no notebook split file $SPLIT_SRC (it is created by notebook 04; set SPLIT_SRC=...)"
ls "$NB04_RUNS"/*/eval_test.csv >/dev/null 2>&1 || echo "WARNING: no notebook eval_test.csv under $NB04_RUNS (only needed for the final test step; set NB04_RUNS=... then)"
[ ! -f "$OUT/RESULTS_val.md" ] || die "$OUT/RESULTS_val.md exists: this experiment already finished. Use NAME=<other> for a new one."
if command -v qstat >/dev/null && [ "${FORCE:-0}" != 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
  BUSY="$(qstat -u "$USER" 2>/dev/null | awk '$4 ~ /^s6/ && $10 ~ /^[QRHEW]$/' | wc -l)"
  [ "$BUSY" = 0 ] || die "$BUSY s6* job(s) of yours are already queued/running (qstat -u $USER). FORCE=1 overrides."
fi
"$VENV/bin/python" - <<'PY' || { echo "installing missing packages into the environment"; "$VENV/bin/python" -m pip install -q pyyaml nibabel scikit-image scipy pandas tqdm; }
import yaml, nibabel, skimage, scipy, pandas, tqdm, torch   # noqa
PY
"$VENV/bin/python" -c "import torch;print('torch',torch.__version__)"
echo "package:   $PKG"; echo "data:      $DATA"; echo "split:     $SPLIT_SRC"; echo "notebook:  $NB04_RUNS ($(ls "$NB04_RUNS"/*/eval_test.csv 2>/dev/null | wc -l) models with eval_test.csv)"
echo "output:    $OUT   (HU_MAX=$HU_MAX, epochs=$EPOCHS, walltime/train job ${WALL_H} h)"
FREE_DIR="$OUT"; while [ ! -d "$FREE_DIR" ] && [ "$FREE_DIR" != / ]; do FREE_DIR="$(dirname "$FREE_DIR")"; done
echo "disk:      the run needs roughly 10-14 GB (estimate, not measured: slice cache ~3 GB, 6 checkpoints ~1.5 GB, predictions of 6 members + ensembles on val and test ~8 GB); free on $FREE_DIR: $(df -h "$FREE_DIR" 2>/dev/null | awk 'NR==2{print $4}')"
echo "           (if your home quota is tight: OUT=/scratch/$USER/s6_run bash pbs/submit_all.sh)"

mkdir -p "$OUT/pbs" "$OUT/logs" "$OUT_SMOKE/pbs" "$OUT_SMOKE/logs"
env_block() { cat <<EOT
export PKG="$PKG" OUT="$1" VENV="$VENV" DATA="$DATA" SPLIT_SRC="$SPLIT_SRC" NB04_RUNS="$NB04_RUNS" HU_MAX="$HU_MAX" EPOCHS="$EPOCHS" WALL_H="$WALL_H" SCORE_SPLIT="${SCORE_SPLIT:-val}"
EOT
}
mkjob() {  # mkjob <file> <jobname> <walltime> <outdir> <extra env lines> <command>
  { printf '#!/bin/bash\n#PBS -N %s\n%s#PBS -j oe\n#PBS -l %s\n#PBS -l walltime=%s\n' "$2" "$PQ" "$SEL" "$3"
    echo 'cd "${PBS_O_WORKDIR:-.}"'; env_block "$4"; printf '%s\n%s\n' "$5" "$6"; } > "$1"
}
mkjob "$OUT_SMOKE/pbs/smoke.pbs"  s6smoke  02:00:00 "$OUT_SMOKE" "" "bash $PKG/pbs/job_smoke.sh"
mkjob "$OUT/pbs/prep.pbs"         s6prep   02:00:00 "$OUT" "" "bash $PKG/pbs/job_prep.sh"
for t in $TAGS; do
  mkjob "$OUT/pbs/train_$t.pbs" "s6_${t#unetpp_}" "${WALL_H}:00:00" "$OUT" "export TAG=$t" "bash $PKG/pbs/job_member.sh"
done
mkjob "$OUT/pbs/finish.pbs"       s6finish 03:00:00 "$OUT" "" "bash $PKG/pbs/job_finish.sh"

sub() { if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRYRUN-$(basename "${!#}" .pbs)"; else (cd "$1" && shift && qsub "$@") || { echo "qsub failed. Check your cluster's PBS settings, then retry with PROJECT=<code> QUEUE=<name> bash pbs/submit_all.sh" >&2; exit 1; }; fi; }
DEP=""
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  S=$(sub "$OUT_SMOKE/logs" "$OUT_SMOKE/pbs/smoke.pbs"); echo "smoke  : $S"; DEP="-W depend=afterok:$S"
fi
P=$(sub "$OUT/logs" $DEP "$OUT/pbs/prep.pbs"); echo "prep   : $P"
MEMBERS=""; PREV="$P"
for t in $TAGS; do
  [ "${SEQUENTIAL:-0}" = 1 ] && AFTER="$PREV" || AFTER="$P"
  J=$(sub "$OUT/logs" -W depend=afterok:"$AFTER" "$OUT/pbs/train_$t.pbs"); echo "train  : $t -> $J"
  MEMBERS="${MEMBERS:+$MEMBERS:}$J"; PREV="$J"
done
F=$(sub "$OUT/logs" -W depend=afterok:"$MEMBERS" "$OUT/pbs/finish.pbs"); echo "finish : $F"
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo; echo "DRY RUN: the job files are written to $OUT/pbs (and ${OUT_SMOKE}/pbs); nothing was submitted."; exit 0
fi
{ echo "experiment $NAME  (HU_MAX=$HU_MAX epochs=$EPOCHS)  submitted $(date '+%F %T')"; echo "smoke ${S:-none}  prep $P  members $MEMBERS  finish $F"; echo "results: $OUT/RESULTS_val.md (validation patients; test stays sealed)"; } > "$OUT/SUBMITTED.txt"
echo; echo "Queued. Progress:  bash $PKG/pbs/status.sh      Result when done:  $OUT/RESULTS_val.md"
