#!/usr/bin/env bash
# Phase 1: step-count pilot (needs approval before running on paid compute).
# Trains one n_init baseline to 200k steps and evaluates every 25k checkpoint on 100 dev seeds.
#   bash scripts/phase1_pilot.sh
set -euo pipefail
CFG="configs/base.yaml configs/experiment/pilot.yaml"
uv run python -m dengine.splits --config $CFG
uv run python -m dengine.train --config $CFG --arm baseline --train-seed 0
for STEP in 25000 50000 75000 100000 125000 150000 175000 200000; do
  uv run python -m dengine.eval --config $CFG --arm baseline --train-seed 0 --seed-set dev --n 100 --step "$STEP"
done
cat runs/pilot/compute.csv
