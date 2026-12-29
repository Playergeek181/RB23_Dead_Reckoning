#!/usr/bin/env bash
# Review-driven experiments: leave-one-trajectory-type-out and channel ablations (rotation backbone), 3 seeds each.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
for s in 0 1 2; do
  $PY -m deadreckon.train --config config.yaml     --folds type --out runs/type_wheels_s$s --seed $s
  $PY -m deadreckon.evaluate --config config.yaml     --folds type --model runs/type_wheels_s$s
  $PY -m deadreckon.train --config config_rot.yaml --folds type --out runs/type_rot_s$s --seed $s
  $PY -m deadreckon.evaluate --config config_rot.yaml --folds type --model runs/type_rot_s$s
done
for k in nocmd nopitch norot nowheels; do
  for s in 0 1 2; do
    $PY -m deadreckon.train --config config_rot_$k.yaml --out runs/abl_${k}_s$s --seed $s
    $PY -m deadreckon.evaluate --config config_rot_$k.yaml --model runs/abl_${k}_s$s
  done
done
echo ALL_DONE
