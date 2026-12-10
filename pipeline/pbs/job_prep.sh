#!/usr/bin/env bash
# Split (same patients as notebook 04) + run configs + native-grid slice cache (train and val only).
source "$(dirname "$0")/lib.sh"
SM=""; [ "${SMOKE:-0}" = 1 ] && SM="--smoke 2,1,2"
log "split"; python "$B/make_split.py" --nb04_splits "$SPLIT_SRC" --data_dir "$DATA" --out split.csv $SM
log "configs"; python "$B/make_configs.py" --templates "$PKG/configs/templates" --out configs --data_dir "$DATA" --split split.csv --cache cache --epochs "${EPOCHS:-80}"
log "preprocess (HU window top = $MRI2CT_HU_MAX)"
python "$B/preprocess.py" --data_dir "$DATA" --split split.csv --out cache --spatial_mode native_crop --only train,val --config configs/unetpp_25d5.yaml
log "prep done"; du -sh cache
