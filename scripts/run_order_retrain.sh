#!/bin/bash
# 2026-11-13: size-hidden retrain for the text-order experiment (night only: the lab PC is loud when training).
# Same recipe as the main position model (checkpoints/textae_tightbbox_pos_center_canvasnorm_balanced_smoothl1_rawfont,
# 400 epochs ~3.3 h) except: the target text's SIZE is hidden too (--mask-attrs pos,size: predict position and size) and
# the other texts are randomly "placed" or "not placed yet" (--other-texts random-placed: keep k ~ U{0..m} of them,
# remove the rest), as in step-by-step placement. Versions: tightfit render embedding vs no render embedding.
# 2026-11-16: variant norender_spatial = norender + 8x8 DINOv2 patch tokens of the base layers
# (scripts/build_base_layer_patches.py, --patch-features baselayers_dinov2s); a variant may carry its own seed: name@seed.
# START=HH:MM waits until then (night only).
# Usage: VARIANTS="tightfit norender" SEED=42 EPOCHS=400 bash scripts/run_order_retrain.sh   (GPU 1 only)
cd "$(dirname "$0")/.."
PY=/home/song/miniforge3/envs/test/bin/python
export CUDA_VISIBLE_DEVICES=1
SEED=${SEED:-42}; EPOCHS=${EPOCHS:-400}; VARIANTS=${VARIANTS:-"tightfit norender"}; TAG=${TAG:-}; START=${START:-}
LOG=$PWD/evaluations/order_retrain/run.log
note() { echo "$(date '+%m-%d %H:%M') $*" >> "$LOG"; }
n0=$(journalctl -k -b 2>/dev/null | grep -ci xid)
fault() { [ "$(journalctl -k -b 2>/dev/null | grep -ci xid)" -gt "$n0" ]; }
if [ -n "$START" ]; then
  now=$(date +%s); go=$(date -d "today $START" +%s)
  if [ "$now" -lt "$go" ]; then note "waiting until $START"; sleep $((go - now)); fi
fi
common=(--val-split VAL --epochs "$EPOCHS" --batch-size 64 --lr 1e-4 --mask-prob 0.25 --mask-attrs pos,size
  --pos-target-transform center --pos-target-normalization canvas --regression-loss smoothl1 --smoothl1-beta 0.02
  --target-mode balanced-text-slots --balanced-sampling-strength 0.5 --val-one-text-selection random
  --record-mse --mask-gate-font --patience 50 --other-texts random-placed
  --use-wandb --wandb-project poster-element-relations --wandb-mode "${WANDB_MODE_ARG:-online}")
pids=()
for spec in $VARIANTS; do
  v=${spec%@*}; seed=$SEED; [ "$spec" != "$v" ] && seed=${spec#*@}
  case $v in
    tightfit) split=textae_tightfit; extra=() ;;
    norender) split=textae_tighttext; extra=(--drop-text-render) ;;
    norender_spatial) split=textae_tighttext; extra=(--drop-text-render --patch-features baselayers_dinov2s) ;;
    *) echo "unknown variant $v"; exit 1 ;;
  esac
  name=order_sizehidden_${v}_s${seed}${TAG}
  args=("${common[@]/VAL/validation_$split}")
  fault && { note "new GPU fault, not starting $name"; exit 1; }
  note "start $name"
  $PY train.py --split train_$split "${args[@]}" "${extra[@]}" --seed "$seed" --save-dir checkpoints/$name \
    --wandb-run-name "${name//_/-}" > evaluations/order_retrain/$name.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; note "process $p exit $?"; done
fault && note "GPU fault (Xid) seen during the run"
note "all done"
