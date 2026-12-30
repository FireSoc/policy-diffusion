# Failure-driven data engine (PushT)

Find where a Diffusion Policy fails on PushT, curate targeted training data for those failures with
FiftyOne + CLIP, and retrain. Core claim under test: **targeted data beats the same amount of random
data.** See `CLAUDE.md` for the full design. Full write-up: [`docs/results.md`](docs/results.md).

Status: Phases 0–6 are implemented and the experiment has run. Findings from Phase 0 are in
`docs/feasibility.md`; decisions are in `docs/decisions.md`.

At 100k steps with 3 seeds × 300 eval episodes, success was baseline 31.1%, random 32.6%,
targeted_clip 35.0% and targeted_state 47.0%. targeted_state beat random by +14.4 pp
(95% CI +10.0 to +18.9). See [`docs/results.md`](docs/results.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/). LeRobot is pinned to `0.7.0` because its API changes between versions.

```bash
make setup        # uv sync (core + curation extras + dev tools) and pre-commit hooks
make test         # fast unit tests
make sim-check    # one headless gym-pusht episode -> runs/sim_check/
```

All outputs (checkpoints, rollouts, frames, evals) go under `runs/`, which is gitignored.

## Pretrained checkpoint (sanity check only)

`lerobot/diffusion_pusht` was trained on all 206 demos, so it is **never** the experiment baseline. It is
only used to check that evaluation works. It predates lerobot 0.7.0's checkpoint format, so convert it once
(`scripts/migrate_checkpoint.py` wraps lerobot's migration script and fixes a bug with list-valued fields):

```bash
uv run python scripts/migrate_checkpoint.py --pretrained-path lerobot/diffusion_pusht \
  --output-dir runs/pretrained/checkpoint

uv run lerobot-eval --policy.path=runs/pretrained/checkpoint --policy.device=cuda \
  --env.type=pusht --eval.n_episodes=50 --eval.batch_size=10 --seed=1000 \
  --output_dir=runs/pretrained/eval_50ep
```

Expect roughly 60-70% success (we measured 68% on seeds 1000-1049).

## GPU timing

On a fresh GPU machine: `make setup && bash scripts/time_gpu.sh`. It writes
`runs/phase0/gpu_timing/summary.txt` with seconds per training step and per eval episode.

## Phase 1 (baseline) commands

```bash
make smoke                                   # local end-to-end plumbing check (Mac/CPU)
bash scripts/phase1_sampler_compare.sh cuda  # choose the sampler on dev seeds (pretrained checkpoint)
bash scripts/phase1_pilot.sh                 # step-count pilot (approval needed on paid compute)

# real baseline, 3 training seeds, then eval on the 300 eval seeds
uv run python -m dengine.train --config configs/base.yaml --arm baseline
uv run python -m dengine.eval  --config configs/base.yaml --arm baseline
```
