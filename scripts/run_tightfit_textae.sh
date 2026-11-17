#!/bin/bash
# 2026-11-09: text-render embedding without the size leak, run at night (the lab PC is loud when training).
# Tight crops (elements_letterbox_tighttext) scaled to fit 128 px (--resize fit), so small texts no longer keep their
# real pixel size. Trains a new autoencoder (checkpoints/text_render_autoencoder_tightfit), encodes train/validation/test
# (crello_<split>_elements_per_image_textae_tightfit.parquet + crello_<split>_text_render_embeddings_textae_tightfit.npy),
# then reruns the leak probe (evaluations/probe_text_render_leak.json, variant textae_tightfit).
# Waits until START; GPU 1 only (one GPU at a time); stops on a new GPU fault (Xid). Progress: evaluations/tightfit_textae.log
cd "$(dirname "$0")/.."
START=${START:-20:00}
LOG=$PWD/evaluations/tightfit_textae.log
PY=/home/song/miniforge3/envs/test/bin/python          # env used for training in this repo
PYPROBE=/home/song/miniforge3/envs/ordergol/bin/python # has scikit-learn
export CUDA_VISIBLE_DEVICES=1
mkdir -p evaluations
note() { echo "$(date '+%m-%d %H:%M') $*" >> "$LOG"; }
n0=$(journalctl -k -b 2>/dev/null | grep -ci xid)
fault() { [ "$(journalctl -k -b 2>/dev/null | grep -ci xid)" -gt "$n0" ]; }
now=$(date +%s); go=$(date -d "today $START" +%s)
if [ "$now" -lt "$go" ]; then note "waiting until $START"; sleep $((go - now)); fi
fault && { note "new GPU fault, not starting"; exit 1; }
note "start autoencoder training + encoding"
$PY scripts/train_text_render_autoencoder.py --source-suffix letterbox_tighttext --resize fit \
  --checkpoint checkpoints/text_render_autoencoder_tightfit/best_epoch.pth --output-suffix textae_tightfit \
  >> evaluations/tightfit_textae_train.log 2>&1
rc=$?; note "autoencoder exit $rc"
[ $rc -ne 0 ] && { note "stopping: autoencoder failed"; exit 1; }
$PYPROBE scripts/probe_text_render_leak.py textae_tightfit >> evaluations/tightfit_textae_probe.log 2>&1
note "probe exit $?"
note "all done"
