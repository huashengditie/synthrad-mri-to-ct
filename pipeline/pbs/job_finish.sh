#!/usr/bin/env bash
# ENS3 (3 UNet++ members, flip TTA) -> BLEND (alpha chosen on the validation patients, with the bone-weighted member)
# -> notebook-04 scoring -> LADDER (paired tests between design steps) [-> comparison with the notebook models, test only].
#
# SCORE_SPLIT=val   (default)  scores the 34 VALIDATION patients. The test patients stay sealed: their predictions are written
#                              (no scores are looked at) so that the test scoring is one command later.
# SCORE_SPLIT=test             scores the TEST patients and compares with the notebook models. Opens the sealed test set:
#                              start it with  CONFIRM=YES bash pbs/score_test.sh  (writes TEST_SCORED.txt).
source "$(dirname "$0")/lib.sh"
SPLIT="${SCORE_SPLIT:-val}"
case "$SPLIT" in val) PB=results/pred_val;; test) PB=results/predictions;; *) echo "SCORE_SPLIT must be val or test"; exit 1;; esac
S="results/scores_$SPLIT"; CMP="results/compare_$SPLIT"
for t in $TAGS; do [ -f "results/predictions/${t}/unet/timing.csv" ] && [ -f "results/pred_val/${t}/unet/timing.csv" ] && [ -f "runs/${t}_full/DONE" ] || { echo "member $t is not finished (runs/${t}_full/DONE or its predictions missing)"; exit 1; }; done
paths() { local suffix=$1 base=$2 out=""; shift 2; for t in "$@"; do out="$out $base/${t}${suffix}/unet"; done; echo "$out"; }
log "ENS3: mean of [$ENS] (flip TTA), test and val"
python "$B/ensemble.py" --members $(paths _tta results/predictions $ENS) --out results/predictions/ens3/unet
python "$B/ensemble.py" --members $(paths _tta results/pred_val $ENS)    --out results/pred_val/ens3/unet
log "BLEND: ENS3 + $BW, alpha chosen on the validation patients only"
mkdir -p results/blend
python "$B/blend.py" select --config configs/unetpp_25d5.yaml --a_val results/pred_val/ens3/unet --b_val results/pred_val/${BW}_tta/unet --out results/blend/selection.json | tee results/blend/selection.log
python "$B/blend.py" apply --split test --config configs/unetpp_25d5.yaml --a_test results/predictions/ens3/unet --b_test results/predictions/${BW}_tta/unet --sel results/blend/selection.json --out_dir results/predictions/blend/unet
python "$B/blend.py" apply --split val  --config configs/unetpp_25d5.yaml --a_test results/pred_val/ens3/unet     --b_test results/pred_val/${BW}_tta/unet     --sel results/blend/selection.json --out_dir results/pred_val/blend/unet
log "score the $SPLIT patients with the notebook-04 metrics"
sc() { local name=$1 pred=$2; shift 2; python "$B/score_nb04.py" --pred_dir "$pred" --split_csv split.csv --data_dir "$DATA" --split "$SPLIT" --out "$S/${name}_${SPLIT}.csv" --timing "$@"; }
for t in $TAGS; do
  sc "$(short $t)"     "$PB/${t}/unet"     "$PB/${t}/unet/timing.csv"
  sc "$(short $t)_tta" "$PB/${t}_tta/unet" "$PB/${t}_tta/unet/timing.csv"
done
sc v4_ens3  $PB/ens3/unet  $(for t in $ENS;  do echo "$PB/${t}_tta/unet/timing.csv"; done)
sc v4_blend $PB/blend/unet $(for t in $ENS $BW; do echo "$PB/${t}_tta/unet/timing.csv"; done)
log "LADDER: paired tests between the design steps ($SPLIT)"
python "$B/ladder.py" --scores "$S" --suffix "_${SPLIT}" --split_name "$SPLIT" --out "$CMP/LADDER.md"
if [ "$SPLIT" = test ]; then
  log "compare with the notebook-04 models (same test patients)"
  SUB=""; [ "${SMOKE:-0}" = 1 ] && SUB="--subset_ok"
  CANDS=""; for t in $TAGS; do CANDS="$CANDS --cand $(short $t)=$S/$(short $t)_test.csv --cand $(short $t)_tta=$S/$(short $t)_tta_test.csv"; done
  python "$B/compare_nb04.py" --out "$CMP" $CANDS \
    --cand v4_ens3=$S/v4_ens3_test.csv --cand v4_blend=$S/v4_blend_test.csv \
    --paired_with v4_blend v4_ens3 v4_unetpp5 --ref_dir "${NB04_RUNS:?set NB04_RUNS to the notebook runs folder}" $SUB
  { cat "$CMP/LADDER.md"; echo; echo "---"; echo; cat "$CMP/compare_report.md"; } > RESULTS_test.md
  log "finished: $OUT/RESULTS_test.md"
else
  { cat "$CMP/LADDER.md"; echo; echo "---"; echo
    echo "Scored on the VALIDATION patients only (the test patients are sealed; their predictions exist under results/predictions/)."
    echo "Checkpoints were selected on these patients, and the blend weight was chosen on them, so step 8 is in-sample by construction."
    echo "The comparison with the notebook models and the test numbers come from: CONFIRM=YES bash pbs/score_test.sh"; } > RESULTS_val.md
  log "finished: $OUT/RESULTS_val.md  (test patients not scored)"
fi
