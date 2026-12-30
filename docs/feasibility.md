# Phase 0 — Feasibility findings

All numbers measured on 2026-11-28 unless noted. Dev machine: Apple Silicon Mac, macOS 26.6, MPS.
The target CUDA GPU (Nebius / Explorer / EC2) is not provisioned yet; §8 lists what still has to be
measured there and the one script that measures it.

## 1. Package skeleton

`pyproject.toml` (package `dengine`, uv-managed, Python 3.12), `Makefile` (`setup`, `test`, `test-all`,
`lint`, `sim-check`), `.pre-commit-config.yaml` (ruff + black), pytest with a `slow` marker deselected by
default. The curation stack (FiftyOne, open-clip, UMAP, scikit-learn) is an optional extra (`--extra
curation`) so training machines don't need it.

## 2. Versions

```
uv run python -c "import lerobot, torch, ..."; uv pip list
```

| Package | Version |
|---|---|
| Python | 3.12.13 |
| lerobot | 0.7.0 (`[diffusion,pusht,training]`) |
| torch / torchvision | 2.15.0 / 0.29.2 |
| gym-pusht | 0.1.8 |
| gymnasium | 1.4.0 |
| pymunk | 6.11.1 |
| datasets | 5.2.0 |
| fiftyone / fiftyone-brain | 1.22.1 / 0.25.0 |

Exact pins for everything: `uv.lock`.

## 3. Headless episode

```
make sim-check     # = uv run python scripts/sim_check.py --seed 0 --out runs/sim_check
```

Runs headless (`SDL_VIDEODRIVER=dummy`), saves `frame_t0.png` / `frame_last.png` and `summary.json`.
Random actions: 300 steps, truncated, max coverage 0.41, **~880 env steps/s** on one CPU core. Physics and
rendering are not a bottleneck.

**Important API finding.** LeRobot 0.7's `make_env` returns a `LocalVectorEnv` that renames observations to
`observation.image` / `observation.state` and **drops every `info` key except `is_success`**. We need
`block_pose` and `coverage`, so our rollout code builds the raw gym env from LeRobot's own
`PushtEnvConfig` (`gym.make(cfg.gym_id, **cfg.gym_kwargs)`) and maps observations with LeRobot's
`canonical_observation` + `prepare_canonical_observation`. That is exactly the path LeRobot's vector env
and `lerobot-eval` take, so the policy inputs are identical.

## 4. Dataset: `lerobot/pusht`

```
LeRobotDatasetMetadata("lerobot/pusht")
```

- **Episodes: 206**, frames: 25,650, fps 10, LeRobot dataset format v3.0.
- **Keys:** `observation.image` (video, 96×96×3), `observation.state` (float32 ×2, pusher x/y), `action`
  (float32 ×2, target x/y), `episode_index`, `frame_index`, `timestamp`, `next.reward`, `next.done`,
  `next.success`, `index`, `task_index`.
- **Image resolution:** 96×96 RGB.
- **Episode length:** min 49, p10 78, p25 99, median 122, mean 124.5, p75 148, p90 168, max 246.
  So `n_init=50` is ≈ 6.2k frames and a budget of B=25 adds ≈ 3.1k frames on average; lengths vary
  enough (49–246) that per-arm frame accounting matters.
- **Block pose stored: no.** See §7.

## 5. gym-pusht facts (source: `gym_pusht/envs/pusht.py`, v0.1.8)

- **`obs_type` options:** `state` (5-d: agent x, y, block x, y, θ), `environment_state_agent_pos` (16-d
  T keypoints + agent pos), `pixels` (96×96 RGB), `pixels_agent_pos` (pixels + agent pos). LeRobot's
  `PushtEnvConfig` uses `pixels_agent_pos`.
- **Block pose during rollouts:** `info["block_pose"] = [x, y, θ]` is returned on **every** reset/step,
  for **every** `obs_type`, with `pos_agent`, `vel_agent`, `goal_pose`, `n_contacts`, plus
  `coverage` and `is_success` after each step. So the policy keeps `pixels_agent_pos` (image + agent pos
  only) and we read privileged state from `info`; no second `obs_type` is needed. (CLAUDE.md Phase 2 says
  "the state-exposing obs_type"; `info` serves that role.)
- **Goal pose:** fixed, `[256, 256, π/4]`.
- **Coverage:** `area(block ∩ goal) / area(goal)` via shapely polygons.
- **Success:** `coverage > 0.95` (strict). `reward = clip(coverage / 0.95, 0, 1)`.
- **Termination:** the episode **terminates on success**. So "max coverage ≥ 0.95" and gym's success
  agree except exactly at 0.95; we use the env's definition (`> 0.95`) everywhere.
- **Max episode steps:** 300 (gym registration and `PushtEnvConfig.episode_length`), i.e. 30 s at 10 Hz.
- **Initial state:** `reset(seed)` draws agent ∈ [50, 450)², block ∈ [100, 400)², θ ∈ U(−π, π) from the
  env RNG, so env seeds fully determine initial states.

## 6. Critical spike: subset training — **works**

```
uv run python scripts/spike_subset.py --n 10 --seed 0 --out runs/phase0/subset_ds
uv run lerobot-train --policy.type=diffusion --dataset.repo_id=local/pusht_subset_spike \
  --dataset.root=runs/phase0/subset_ds --steps=30 --batch_size=8 --eval_steps=0 ... \
  --output_dir=runs/phase0/train_spike
```

- `lerobot-train --dataset.episodes=[...]` exists, **but** it keeps the source `stats.json` (all 206
  episodes, pool included) for MIN_MAX state/action normalisation. That leaks pool statistics into every
  arm.
- **Mechanism chosen:** `lerobot.datasets.dataset_tools.delete_episodes` writes a local dataset with only
  the chosen episodes and stats re-aggregated from them. 10 episodes: built in 0.3 s (video stream-copied),
  1,310 frames as expected, state and image byte-identical to the source. Episodes are renumbered 0..n-1,
  so original IDs are written to `source_episodes.json`.
- **Training starts on the subset**, and the log shows only the subset was loaded:

  ```
  ot_train.py:792 dataset.num_frames=1310 (1K)
  ot_train.py:793 dataset.num_episodes=10
  step:30 ... loss:0.953
  ```
  Loaded episodes (original IDs): `[3, 8, 15, 35, 53, 61, 101, 126, 167, 205]`.
- Decision recorded as D2 in `decisions.md`.

**Config drift (D3):** LeRobot 0.7.0's `DiffusionConfig` defaults no longer match the PushT recipe
(horizon 64 vs 16, n_action_steps 32 vs 8, no crop vs 84×84, no group norm, ImageNet backbone, separate
encoders; batch 8 vs 64; 100k vs 200k steps). Found by diffing a fresh checkpoint's config with the
published `lerobot/diffusion_pusht` `config.json` / `train_config.json`. `train.py` will pin the recipe.

## 7. Critical spike: demo block pose — **path (a) works**

```
uv run python scripts/spike_demo_pose.py --n-check 300 --seed 0
```

```
[align] observation.state: max abs diff = 0.000e+00
[align] action: max abs diff = 0.000e+00
[align] episode_index: max abs diff = 0.000e+00
[align] frame_index: max abs diff = 0.000e+00
[fit] rms residual px: median=1.66e-05 max=6.24e-05
[render] mean abs pixel err (0-255) over 300 frames: median=0.59 p95=0.98 max=1.26
[render] reference: unrelated-frame mean abs err = 5.05
```

`lerobot/pusht_keypoints` is frame-aligned with `lerobot/pusht` and stores the T's 8 corners; a rigid fit
recovers (x, y, θ) exactly, and re-rendering at the recovered pose reproduces the recorded frames
(examples: `runs/phase0/pose_render_*.png`). `targeted_state` gets full per-frame pool state. Decision D1.

## 8. Compute timing

### Measured on the Mac (MPS) — lower bound only

**Training** (full PushT recipe, batch 64, 263M params, `runs/phase0/train_time_mps.log`):
~1.2 s/step → 200k steps ≈ 67 h. Not viable locally; this is only a sanity number.

**Inference.** `lerobot-eval` on the pretrained checkpoint (50 episodes, batch 10, seeds 1000–1049):

| Sampler | Success | 95% CI | Mean max coverage | s / episode |
|---|---|---|---|---|
| DDPM-100 (recipe) | 68% | 54–79% | 0.930 | 36.4 |
| DDIM-10 | 56% | 42–69% | 0.929 | 11.4 |

Our own loop (`scripts/profile_inference.py`: lockstep raw envs, no videos), per 300-step episode:

| Device / batch | Sampler | s / episode | Denoiser share | One replan call |
|---|---|---|---|---|
| MPS / 10 | DDIM-10 | 3.1 | 86% | 0.72 s |
| MPS / 10 | DDPM-100 | 28.7 | ~98% | 7.5 s |
| MPS / 50 | DDPM-100 | 25.3 | ~98% | 33 s |

Takeaways:
- **The denoiser is the whole cost.** Env stepping is ~1% of the time and observation prep ~0.2%. The policy
  replans every 8 steps, and the queued steps in between cost ~0.2 ms.
- **`lerobot-eval` adds ~3.6× overhead** at DDIM-10 (11.4 vs 3.1 s/episode), mostly video rendering and its
  per-step bookkeeping. Our runner (needed anyway for per-step logging) avoids it.
- MPS is compute-bound: batch 50 is no cheaper per episode than batch 10. A CUDA GPU should scale with
  batch far better; this must be measured.
- **DDIM-10 vs DDPM-100 is unresolved.** Same mean max coverage (0.929 vs 0.930) but 12 points lower
  success; with n=50 the CIs overlap heavily. Plan: in Phase 1, with our runner, compare DDPM-100, DDIM-25
  and DDIM-10 on 200 seeds and pick the fastest sampler with no measurable success loss. That sampler is
  then used for every checkpoint. Until then the default stays DDPM-100.

### Still to measure on the target GPU

```
make setup && bash scripts/time_gpu.sh      # → runs/phase0/gpu_timing/summary.txt
```

It times 2k training steps at batch 64 on a 50-episode subset, and inference for DDPM-100 / DDIM-10 at batch
10 and 50.

### Budget arithmetic (fill in from `summary.txt`)

Core experiment = 4 arms × 3 seeds = **12 training runs** (the 3 baseline runs are 3 of these 12).

- Training GPU-h ≈ 12 × steps × (s/step) / 3600
- Eval episodes ≈ 12 checkpoints × 300 eval seeds + 200 selection rollouts = **3,800 episodes**, plus ~600
  for the Phase 1 sampler comparison. Eval GPU-h ≈ episodes × (s/episode) / 3600.

### Step-count proposal (needs approval)

At the recipe's 200k steps × batch 64, a 50-demo baseline sees ≈ 12.8M samples ≈ 2,000 epochs of ~6.2k
frames. That is very likely more than needed for this data size, and it is 12× the run cost. Proposal:

1. **Pilot (1 run):** train the baseline once for 200k steps, saving checkpoints at 25k, 50k, 100k, 150k
   and 200k. Evaluate each on 100 eval seeds with the chosen sampler.
2. **Pick the step count** as the earliest checkpoint whose success is within noise of the best one.
   Use it for **all 12 runs** (and all arms), and log it in `decisions.md`.
3. The pilot also checks that baseline success lands in the 20–60% target for `n_init=50`.

Pilot cost ≈ 1 full run + ~500 eval episodes. If the GPU number makes even one 200k run too expensive,
fall back to a fixed 100k steps for everything.

## 9. Phase 2: rollout logger acceptance check

Pretrained `lerobot/diffusion_pusht` (sanity only, never a result), DDIM-10, **dev seeds 300000–300049**,
batch 50, torch seed 0, Mac MPS:

```
CK=<main checkout>/runs/pretrained/checkpoint
uv run python -m dengine.eval --checkpoint $CK --seed-start 300000 --n 50 \
    --out runs/phase2_check/eval_dev_ddim10 --noise-scheduler DDIM --inference-steps 10
uv run python -m dengine.rollout.logger --checkpoint $CK --arm pretrained --seed-set dev \
    --seed-start 300000 --n 50 --out runs/phase2_check --noise-scheduler DDIM --inference-steps 10
```

| | eval.py | logger |
|---|---|---|
| Success | 27/50 = 54% (Wilson 40–67%) | 27/50 = 54% |
| Mean max coverage | 0.8947 | 0.8947 |
| Wall time (50 episodes) | 304 s (6.1 s/ep) | 281 s (5.6 s/ep) |

Per episode, compared by env seed:
- `success`, `t_max_coverage`, `episode_length` and `init_*` are **identical** on all 50 episodes.
- `max_coverage` / `final_coverage` agree to within **3.3e-16** (1 ulp). 6 of 50 episodes are not
  bit-equal.

The 1-ulp jitter does not come from the logger. **Two runs of `eval.py` itself** on dev seeds 300000–300009
differ by the same amount (max 6.7e-16), with identical success, t_max and lengths. gym-pusht with
scripted actions is bit-reproducible both within a process and across processes. So the jitter is
float nondeterminism in the policy forward pass on MPS. It changes no discrete outcome, and it is far
below anything that matters. Expect the same on CUDA unless deterministic kernels are forced.

Outputs: `episodes.parquet` (50 rows) and `steps.parquet` (11,372 rows) pass `validate_episodes`,
`validate_steps` and `validate_consistency`. With `frame_every=10` and `tail_every=4`, the run saved
1,841 PNG frames (7.2 MB). Logging adds no measurable time: the denoiser dominates (§8).

Frame spot-check (viewed): failed seed 300049 shows the start, the best state at `t_max=162` (block
rotated off the target, coverage 0.52), and the final frame stuck in the same place. Successful seed
300000's last frame (t=176) has the block on the target. Seed 300034 never touches the block (max
coverage 0.0 for 300 steps), which is an early example of `timeout_low`.

**Not yet met:** "a 200-episode logged rollout completes on the target GPU". No GPU is provisioned yet.
Run it on the target GPU with the trained baseline:
`uv run python -m dengine.rollout.logger --config configs/base.yaml --arm baseline --train-seed 0 --seed-set selection`.
The local estimate at DDIM-10 on MPS is ≈ 200 × 5.6 s ≈ 19 min.

---

## 10. Phase 3: FiftyOne ingest, CLIP embeddings, failure clustering

Measured on 2026-12-08, same Mac (MPS). fiftyone 1.22.1, fiftyone-brain 0.25.0, open-clip-torch 4.2.2,
scikit-learn 1.9.1, umap-learn 0.6.0. Design choices: `decisions.md`, Phase 3 entries.

### Pipeline

```
uv run python -m dengine.analysis.fo_ingest --config <cfgs>   # [--only pool|rollouts]  -> FiftyOne datasets
uv run python -m dengine.analysis.embed     --config <cfgs>   # [--only pool|rollouts]  -> embeddings/<model>/<kind>.npz
uv run python -m dengine.analysis.cluster   --config <cfgs>   # [--run-id baseline_s0]  -> analysis/failure_clusters.parquet
```

Each step is idempotent: ingest rebuilds its FiftyOne dataset from disk (pool frames already extracted are
skipped), embed only runs the model on new or changed frames, cluster overwrites its outputs.

### Real retrieval pool (smoke split, n_init = 10 → 196 pool demos)

```
uv run python -m dengine.splits --config configs/base.yaml configs/experiment/smoke.yaml   # runs/smoke/split.json
uv run python -m dengine.analysis.fo_ingest --config configs/base.yaml configs/experiment/smoke.yaml --only pool
uv run python -m dengine.analysis.embed     --config configs/base.yaml configs/experiment/smoke.yaml --only pool
```

| Step | Result | Wall time |
|---|---|---|
| Extract + ingest pool | 24,289 frames, 196 episodes (= 25,650 total − 1,361 init frames), 95 MB of PNGs | 29 s |
| Re-ingest (frames already extracted) | same dataset rebuilt | 14 s |
| CLIP embed, first run | 24,289 × 512 float32, ViT-B/32 on MPS, batch 64 | 114 s in the loop (≈ 214 frames/s), 121 s total |
| CLIP embed, re-run | 0 frames embedded, all 24,289 from cache; arrays bit-identical to the first run | 14 s (hashing + FiftyOne write) |

The base split (n_init = 50) has a smaller pool (156 demos, ~19.4k frames), so expect ~1.5 min. The full
Phase 3 for a 200-episode selection rollout (≤ 60k saved frames at most) is minutes on the Mac; no GPU
needed.

### Synthetic rollouts end to end (real CLIP)

Real rollouts don't exist yet (Phase 2 runs in parallel). `tests/synthetic_rollouts.py` writes
schema-conformant `episodes.parquet` / `steps.parquet` and PNG frames: 5 selection episodes (1 success,
2 "red" and 2 "blue" failures) plus 1 eval episode. Run through the real CLIs with `analysis.n_clusters: 2`:

- ingest: 33 frames, 6 episodes, 20 failure frames;
- embed: 33 frames with CLIP on MPS, 4.4 s;
- cluster: 17 failure frames (selection set only; the eval episode is correctly excluded), clusters
  {0: 13 frames / 2 episodes, 1: 4 frames / 2 episodes}; both red episodes land in one cluster and both
  blue in the other; FiftyOne got `cluster_id` on the 17 frames, brain run `clip_umap_failures`, saved
  views `by_episode`, `failure_frames`, `failure_clusters`.

Tests: `tests/test_fo_ingest.py`, `tests/test_embed.py`, `tests/test_cluster.py` (stub embedder, no
download). The `slow` ones (real FiftyOne DB, CLIP download, `lerobot/pusht` decoding, full
ingest → embed → cluster → UMAP) pass locally: `uv run pytest -m slow tests/test_fo_ingest.py tests/test_embed.py tests/test_cluster.py`.

### Still to do (needs real baseline failures and a human)

Once Phase 2 has written `runs/<exp>/rollouts/baseline_s0/selection/`:

1. Run the three commands above (without `--only`). Choose `analysis.n_clusters` by looking at the clusters
   (try e.g. 4–8; or `cluster_method: hdbscan`) and log the final value in `decisions.md`.
2. `uv run python -c "import fiftyone as fo; s = fo.launch_app(fo.load_dataset('dengine__<exp>__rollouts')); s.wait()"`.
   Load the saved view `failure_clusters`, open the Embeddings panel with brain key `clip_umap_failures`,
   colour by `cluster_id`, and browse each cluster (the `by_episode` view shows whole episodes in t order).
3. Write a one-line description per cluster in `docs/taxonomy.md` and save screenshots under `docs/`.
