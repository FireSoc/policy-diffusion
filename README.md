# policy-diffusion

Diffusion Policy on PushT (LeRobot), failure analysis, and targeted data retrieval.

## Setup

Requires [uv](https://docs.astral.sh/uv/). LeRobot is pinned to `0.7.0` because its API changes between versions.

```bash
uv sync                # installs lerobot[diffusion,pusht,training]==0.7.0 from uv.lock
uv run lerobot-info    # should report "LeRobot version: 0.7.0"
```

## Baseline eval

Sanity-check the setup by evaluating the pretrained checkpoint on 50 PushT episodes (episode *i* uses seed `1000 + i`).

`lerobot/diffusion_pusht` on the Hub predates lerobot 0.7.0's checkpoint format (it has no `policy_preprocessor.json`),
so convert it locally once first. `scripts/migrate_checkpoint.py` wraps lerobot's own migration script and fixes a bug
in it (list-valued config fields like `crop_shape` failing to save):

```bash
uv run python scripts/migrate_checkpoint.py --pretrained-path lerobot/diffusion_pusht \
  --output-dir outputs/checkpoints/diffusion_pusht_migrated
```

Then evaluate:

```bash
uv run lerobot-eval \
  --policy.path=outputs/checkpoints/diffusion_pusht_migrated \
  --policy.device=mps \
  --env.type=pusht \
  --eval.n_episodes=50 \
  --eval.batch_size=10 \
  --seed=1000 \
  --output_dir=outputs/eval/pretrained_diffusion_pusht
```

Use `--policy.device=cuda` on an NVIDIA GPU or `cpu` otherwise. Results go to
`outputs/eval/pretrained_diffusion_pusht/eval_info.json` (`pc_success`, `avg_max_reward`), and the first 10
episodes are saved as videos in `videos/`. Expect roughly 60-65% success.
