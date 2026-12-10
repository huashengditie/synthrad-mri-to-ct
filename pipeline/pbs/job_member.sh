#!/usr/bin/env bash
# Train one member (v4 recipe), then predict val and test, each with flip TTA and plain. Env: TAG.
# The test predictions are only WRITTEN here; nothing scores the test patients unless SCORE_SPLIT=test is requested later (see job_finish.sh).
# --fill_outside sets voxels outside the body mask to -1024 HU: no effect on any score (all metrics are masked), and the files should compress better (size gain not measured).
source "$(dirname "$0")/lib.sh"
: "${TAG:?}"
RUN="${TAG}_full"; CK="runs/$RUN/checkpoints/unet/best_gen.pt"
mkdir -p "runs/$RUN"
[ ! -e "runs/$RUN/DONE" ] || { echo "runs/$RUN/DONE exists: already trained; set NAME=<new> for a fresh run"; exit 1; }
BS=""; [ "${SMOKE:-0}" = 1 ] && BS="--batch_size 4"          # smoke patients have few slices
HRS=$(( ${WALL_H:-8} - 1 ))                   # training budget; leaves >= 1 h of the walltime for the three inference passes
log "train $TAG (epochs ${EPOCHS:-80}, budget ${HRS} h)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python "$B/train.py" --config "configs/$TAG.yaml" --model unet --run_id "$RUN" --hours "$HRS" $BS 2>&1 | tee "runs/$RUN/train.log"
grep -q '^done\.' "runs/$RUN/train.log" || { echo "training of $TAG did not finish cleanly"; exit 1; }
log "predict val (flip TTA)";  python "$B/infer.py" --config "configs/$TAG.yaml" --model unet --checkpoint "$CK" --split val  --tta flip --fill_outside --out_dir "results/pred_val/${TAG}_tta/unet"
log "predict val (plain)";      python "$B/infer.py" --config "configs/$TAG.yaml" --model unet --checkpoint "$CK" --split val  --tta none --fill_outside --out_dir "results/pred_val/${TAG}/unet"
log "predict test (flip TTA)"; python "$B/infer.py" --config "configs/$TAG.yaml" --model unet --checkpoint "$CK" --split test --tta flip --fill_outside --out_dir "results/predictions/${TAG}_tta/unet"
log "predict test (plain)";    python "$B/infer.py" --config "configs/$TAG.yaml" --model unet --checkpoint "$CK" --split test --tta none --fill_outside --out_dir "results/predictions/${TAG}/unet"
rm -f "runs/$RUN/checkpoints/unet/last.pt"      # v4 train.py cannot resume from it; saves ~0.4 GB per member
touch "runs/$RUN/DONE"; log "member $TAG done"
