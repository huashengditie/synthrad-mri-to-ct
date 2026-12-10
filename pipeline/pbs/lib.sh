# Sourced by the job_*.sh scripts. Required env: PKG OUT VENV DATA SPLIT_SRC.  Optional: HU_MAX EPOCHS SMOKE WALL_H NB04_RUNS
set -euo pipefail
: "${PKG:?}" "${OUT:?}" "${VENV:?}" "${DATA:?}" "${SPLIT_SRC:?}"
export PYTHONUNBUFFERED=1 MRI2CT_HU_MAX="${HU_MAX:-2000}"
# shellcheck disable=SC1091
set +u; source "$VENV/bin/activate"; set -u
mkdir -p "$OUT"; cd "$OUT"
B="$PKG/mri2ct"
source "$PKG/pbs/tags.sh"                                   # TAGS ENS BW short()
log() { echo "[$(date '+%F %T')] $*"; }
