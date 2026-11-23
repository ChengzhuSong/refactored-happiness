#!/bin/bash
# 2026-11-20: direction 2 step 2 on CPU: pick cut-offs on validation, then test (one random order + every order).
# Log: evaluations/relation_placer/run.log
cd "$(dirname "$0")/.."
PY=/home/song/miniforge3/envs/test/bin/python
export CUDA_VISIBLE_DEVICES=""
mkdir -p evaluations/relation_placer
LOG=evaluations/relation_placer/run.log
note() { echo "$(date '+%m-%d %H:%M') $*" >> "$LOG"; }
note "tune on validation"
OMP_NUM_THREADS=10 $PY scripts/relation_placer.py tune >> evaluations/relation_placer/tune.log 2>&1 || { note "tune failed"; exit 1; }
note "tune done: $(cat evaluations/relation_placer/chosen_cutoffs.json | head -5 | tr -d '\n ')"
OMP_NUM_THREADS=4 $PY scripts/relation_placer.py single > evaluations/relation_placer/single.log 2>&1 & a=$!
OMP_NUM_THREADS=4 $PY scripts/relation_placer.py allorders --tag "model inputs" > evaluations/relation_placer/allorders_model_inputs.log 2>&1 & b=$!
OMP_NUM_THREADS=4 $PY scripts/relation_placer.py allorders --tag "model inputs + style" > evaluations/relation_placer/allorders_style.log 2>&1 & c=$!
wait $a; note "single exit $?"; wait $b; note "allorders model inputs exit $?"; wait $c; note "allorders + style exit $?"
note "all done"
