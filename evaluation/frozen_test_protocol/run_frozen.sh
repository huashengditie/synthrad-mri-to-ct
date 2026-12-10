#!/bin/bash
# Frozen evaluation pipeline (FREEZE.md). Usage: bash run_frozen.sh val|test OUTDIR [UNSEAL_FILE]
# 1 validate.py evaluate (score_all_26nov scorer, unchanged)   -> OUTDIR/scorer
# 2 official SynthRAD metrics (official_metrics.py, unchanged, via split wrapper) -> OUTDIR/official
# 3 extra metrics MSE/SSIM/LPIPS (heavy_tasks.p2_worker, unchanged, via extra_metrics.py) -> OUTDIR/extra
# 4 frozen_stats.py -> OUTDIR/stats_*.csv, RESULTS.md
set -uo pipefail
SPLIT=$1; OUT=$2; UNSEAL=${3:-}
R=/path/to/project; P=$R/paper_v1
case $SPLIT in val) PD=$R/work_v4/v6_hu2000_e80/results/pred_val;; test) PD=$R/work_v4/v6_hu2000_e80/results/predictions;; *) echo "split?"; exit 1;; esac
US=(); [ "$SPLIT" = test ] && { [ -f "$UNSEAL" ] || { echo "REFUSED: no unseal file"; exit 2; }; US=(--unseal-file "$UNSEAL"); }
RUNS=(unet8=$PD/unet8_rec/unet kunet=$PD/kunet_rec/unet unetpp5_1slice=$PD/unetpp_d1/unet unetpp5=$PD/unetpp_25d5/unet
      unetpp5_s43=$PD/unetpp_25d5_s43/unet unetpp5_bw2=$PD/unetpp_25d5_bw/unet unetpp5_tta=$PD/unetpp_25d5_tta/unet
      unetpp5_bw2_tta=$PD/unetpp_25d5_bw_tta/unet ens3=$PD/ens3/unet blend=$PD/blend/unet)
mkdir -p $OUT/logs
export TORCH_HOME=$P/venv/torch_home OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[$(date +%T)] 1 scorer"
$R/overnight/env/bin/python -I $R/winner_nnsyn/pkg/lab/validate.py evaluate --data $R/SynthRAD2025/SynthRAD2025 \
  --splits $R/patient_splits_candidate_221.csv --split $SPLIT --workers 8 --class-means $R/winner_nnsyn/val_w1/class_means_train.json \
  "${US[@]}" --runs "${RUNS[@]}" --out $OUT/scorer > $OUT/logs/scorer.log 2>&1; echo "scorer rc=$?"
echo "[$(date +%T)] 2 official"
$R/score_all_26nov/official/venv/bin/python -I $P/scripts/official_metrics_split.py --split $SPLIT "${US[@]}" --out $OUT/official --workers 8 "${RUNS[@]}" > $OUT/logs/official.log 2>&1; echo "official rc=$?"
echo "[$(date +%T)] 3 extra"
$P/venv/bin/python -I $P/scripts/extra_metrics.py --split $SPLIT "${US[@]}" --out $OUT/extra --workers 8 "${RUNS[@]}" > $OUT/logs/extra.log 2>&1; echo "extra rc=$?"
echo "[$(date +%T)] 4 stats"
$P/venv/bin/python -I $P/scripts/frozen_stats.py $OUT > $OUT/logs/stats.log 2>&1; echo "stats rc=$?"
echo "[$(date +%T)] end"
