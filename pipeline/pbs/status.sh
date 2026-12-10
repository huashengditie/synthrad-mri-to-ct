#!/usr/bin/env bash
# Progress of a submitted queue.  usage: bash pbs/status.sh [OUT_DIR]   (default: the newest folder under $BASE/work_v4)
BASE="${BASE:-$HOME/project}"
OUT="${1:-$(ls -dt "$BASE"/work_v4/*/ 2>/dev/null | grep -v '_smoke/$' | head -1)}"
OUT="${OUT%/}"; [ -f "$OUT/SUBMITTED.txt" ] || { echo "no $OUT/SUBMITTED.txt"; exit 1; }
cat "$OUT/SUBMITTED.txt"; echo; qstat -u "$USER" 2>/dev/null | grep -E "Job id|^-|s6" || echo "(no s6 jobs in the queue)"
for f in "$OUT"/runs/*_full/train.log; do [ -f "$f" ] && printf '%-22s %s\n' "$(basename "$(dirname "$f")")" "$(grep '^epoch' "$f" | tail -1)"; done
for R in "$OUT/RESULTS_val.md" "$OUT/RESULTS_test.md"; do [ -f "$R" ] && { echo; echo "FINISHED -> $R"; sed -n 1,22p "$R"; }; done
