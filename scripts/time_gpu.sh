#!/usr/bin/env bash
# Phase 0 §8: time training and inference on the target GPU. Run once on a fresh GPU box:
#   bash scripts/time_gpu.sh            # writes runs/phase0/gpu_timing/
# Then extrapolate with the numbers in summary.txt (see docs/feasibility.md §8).
set -euo pipefail
OUT=runs/phase0/gpu_timing
mkdir -p "$OUT"
export SDL_VIDEODRIVER=dummy

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$OUT/gpu.txt"

# Pretrained checkpoint (gitignored) is needed for the inference timing; convert it once.
if [ ! -f runs/pretrained/checkpoint/config.json ]; then
  uv run python scripts/migrate_checkpoint.py --pretrained-path lerobot/diffusion_pusht \
    --output-dir runs/pretrained/checkpoint
fi

# 50-episode subset (~ n_init) so data loading matches the real baseline.
uv run python scripts/spike_subset.py --n 50 --seed 0 --out runs/phase0/subset50_ds

# 2k training steps with the pinned PushT recipe (docs/decisions.md D3).
/usr/bin/time -p uv run lerobot-train --policy.type=diffusion --policy.push_to_hub=false --policy.device=cuda \
  --policy.horizon=16 --policy.n_action_steps=8 '--policy.crop_shape=[84,84]' --policy.use_group_norm=true \
  --policy.pretrained_backbone_weights=null --policy.use_separate_rgb_encoder_per_camera=false \
  --dataset.repo_id=local/pusht_subset_spike --dataset.root=runs/phase0/subset50_ds \
  --env.type=pusht --eval_steps=0 --steps=2000 --batch_size=64 --log_freq=200 --save_checkpoint=false \
  --num_workers=8 --seed=0 --output_dir="$OUT/train" > "$OUT/train.log" 2>&1

# Inference: pretrained checkpoint, both samplers, two batch sizes.
for B in 10 50; do
  for S in "DDPM 100" "DDIM 10"; do
    set -- $S
    uv run python scripts/profile_inference.py --checkpoint runs/pretrained/checkpoint --device cuda \
      --batch "$B" --steps 33 --scheduler "$1" --inference-steps "$2" --out "$OUT/infer_b${B}_${1}${2}.json"
  done
done

{
  echo "== train (last log lines: step_s = seconds per step) =="
  tr '\r' '\n' < "$OUT/train.log" | grep -E "step:[0-9]+ " | tail -3
  grep -E "^real" "$OUT/train.log" || true
  echo "== inference (est seconds per 300-step episode) =="
  grep -H est_s "$OUT"/infer_*.json
} | tee "$OUT/summary.txt"
