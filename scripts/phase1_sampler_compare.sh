#!/usr/bin/env bash
# Phase 1: choose the diffusion sampler. Pretrained checkpoint, 200 dev seeds (300000+), three samplers.
# Pick the fastest with no measurable success loss vs DDPM-100; set eval.noise_scheduler /
# eval.inference_steps in configs/base.yaml and log it in docs/decisions.md.
#   bash scripts/phase1_sampler_compare.sh [device]
set -euo pipefail
DEV=${1:-cuda}
if [ ! -f runs/pretrained/checkpoint/config.json ]; then
  uv run python scripts/migrate_checkpoint.py --pretrained-path lerobot/diffusion_pusht \
    --output-dir runs/pretrained/checkpoint
fi
for S in "DDPM 100" "DDIM 25" "DDIM 10"; do
  set -- $S
  uv run python -m dengine.eval --checkpoint runs/pretrained/checkpoint --device "$DEV" \
    --seed-start 300000 --n 200 --noise-scheduler "$1" --inference-steps "$2" \
    --out "runs/pretrained/sampler_compare/$(echo "$1" | tr A-Z a-z)$2"
done
uv run python - <<'PY'
import json, glob
for f in sorted(glob.glob("runs/pretrained/sampler_compare/*/summary.json")):
    s = json.load(open(f))
    lo, hi = s["success_wilson95"]
    print(f"{s['sampler']:>8}: success {s['success_rate']:.3f} [{lo:.3f}, {hi:.3f}]  "
          f"mean max cov {s['mean_max_coverage']:.3f}  {s['s_per_episode']} s/ep")
PY
