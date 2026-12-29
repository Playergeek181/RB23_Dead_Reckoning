#!/usr/bin/env bash
# Train + evaluate: wheels and rotation backbones, seeds 0,1,2.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
for s in 0 1 2; do
  $PY -m deadreckon.train --config config.yaml --out runs/wheels_s$s --seed $s
  $PY -m deadreckon.evaluate --config config.yaml --model runs/wheels_s$s
done
for s in 0 1 2; do
  $PY -m deadreckon.train --config config_rot.yaml --out runs/rot_s$s --seed $s
  $PY -m deadreckon.evaluate --config config_rot.yaml --model runs/rot_s$s
done
echo ALL_DONE
