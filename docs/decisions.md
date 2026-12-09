# Design decisions

Running log. Newest at the bottom. Each entry: what was decided, why, and what it affects.

---

### D1. Demo block pose comes from `lerobot/pusht_keypoints` (Phase 0, 2026-11-28)

**Decision:** path (a). `targeted_state` uses full per-frame block pose for every pool demo.

**Why:** `lerobot/pusht` stores no block pose. `lerobot/pusht_keypoints` has the same 206 episodes / 25,650
frames, and `observation.state`, `action`, `episode_index`, `frame_index` are identical at every index
(max abs diff 0). Its `observation.environment_state` holds the T's 8 corners in the same order as
`PushTEnv.get_keypoints`, so a 2D rigid (Kabsch) fit against the T's local corners recovers (x, y, θ)
exactly (RMS residual ≤ 6e-5 px). Re-rendering the sim at the recovered pose reproduces the recorded
96×96 frames (mean abs error 0.59/255, vs 5.05/255 between unrelated frames; the residual is video
compression). Replay (path b) is not needed.

**Convention:** the recovered pose is the pymunk body origin + angle, which is exactly what
`info["block_pose"]` reports during rollouts, so demo states and rollout states are in the same frame.
Note `reset_to_state` does *not* place the block at that pose (it sets position before angle, rotating
about the centre of gravity); to place a block exactly, set `block.angle` then `block.position`.

Evidence: `scripts/spike_demo_pose.py`.

### D2. Subset training uses a local LeRobot dataset with subset-only stats (Phase 0, 2026-11-28)

**Decision:** each arm's training set is materialised with `lerobot.datasets.dataset_tools.delete_episodes`
into `runs/<exp>/datasets/<arm>/`, and `lerobot-train` is pointed at it with `--dataset.root`. The
original episode IDs are saved alongside (`source_episodes.json`), because the new dataset renumbers
episodes 0..n-1.

**Why not `--dataset.episodes`:** it filters frames correctly but keeps the source `stats.json`, computed
over all 206 episodes. Under MIN_MAX normalisation of state and action that leaks the retrieval pool's
ranges into every arm, including the baseline. `delete_episodes` aggregates stats from the kept episodes
only, stream-copies video (0.3 s for 10 episodes) and the frames are byte-identical to the source.

**Consequence:** each arm normalises with stats from its own training episodes. That is what a real data
engine would do. The ranges differ slightly between arms (e.g. 10 random episodes: action y-min 40 vs 25
over all 206). Images use ImageNet stats (`use_imagenet_stats=true`, the recipe default), so only
state/action are affected.

Evidence: `scripts/spike_subset.py`.

### D3. "Default LeRobot PushT config" = the published `lerobot/diffusion_pusht` training recipe (Phase 0, 2026-11-28)

**Decision:** `train.py` pins the policy and training settings from the published checkpoint's
`train_config.json`, rather than relying on LeRobot 0.7.0's `DiffusionConfig` defaults.

**Why:** the 0.7.0 defaults have drifted from the PushT recipe. Fields that differ:

| Field | 0.7.0 default | PushT recipe (pinned) |
|---|---|---|
| `horizon` | 64 | 16 |
| `n_action_steps` | 32 | 8 |
| `crop_shape` | None | (84, 84) |
| `use_group_norm` | False | True |
| `pretrained_backbone_weights` | ResNet18 ImageNet | None |
| `use_separate_rgb_encoder_per_camera` | True | False |
| `batch_size` | 8 | 64 |
| `steps` | 100k | 200k |

Optimiser (Adam 1e-4, betas 0.95/0.999, wd 1e-6, grad clip 10), cosine schedule with 500 warmup steps,
DDPM with 100 train timesteps, and MIN_MAX state/action normalisation already match.

Step count may still be reduced for compute (identical across arms; needs approval, see feasibility §8).

### D4. Our own batched rollout runner for all evaluation (Phase 1, 2026-11-28)

**Decision:** `eval.py` uses `dengine/rollout/runner.py`, not `lerobot-eval`.

**Why:** LeRobot 0.7's vector env drops `info["coverage"]` and `info["block_pose"]`, which Phase 2 needs, and
`lerobot-eval` spends ~3.6× extra time on videos/bookkeeping (feasibility §8). The runner builds raw envs
from LeRobot's `PushtEnvConfig` and uses LeRobot's own observation path, preprocessor, `select_action` and
postprocessor, so policy behaviour is unchanged. Sanity check (pretrained, DDIM-10, seeds 1000–1049): 62% with
our runner vs 56% with `lerobot-eval`, the same within noise. Success = gym-pusht's `is_success` (coverage
> 0.95, terminates); checked to equal `max_coverage > 0.95` on every episode.

**Reproducibility:** diffusion noise comes from torch's global RNG, seeded per eval call (`torch_seed=0`).
Results are reproducible for a fixed (checkpoint, seeds, batch size, device). Changing the eval batch size
changes the noise draws, so `eval.batch_size` is fixed in config and identical for all arms.

### D5. A third, disjoint seed block for tuning ("dev seeds") (Phase 1, 2026-11-28)

**Decision:** env seeds 300000+ (`seeds.dev_*`) are used only for tuning decisions: the sampler choice and
the step-count pilot. Eval seeds (100000+) are only used for reported results, selection seeds (200000+)
only for curation rollouts. All three blocks are unit-tested to be disjoint.

**Why:** picking the sampler or the step count on the eval seeds would tune on the test set.

### Observation: many failures are near misses (Phase 1, 2026-11-28)

On the pretrained checkpoint (DDIM-10, 50 episodes), the 19 failures have median max coverage 0.935
(IQR 0.918–0.947). Success therefore depends heavily on final precision. This likely explains why
DDIM-10 kept mean max coverage but lost success, so the sampler comparison has to look at success, not
coverage. It is also a first hint for the Phase 4 taxonomy (fine rotation/translation errors near the goal).

### D6. Rollout logger: frames, sampler and re-run rules (Phase 2, 2026-12-08)

**Decisions:**
- **Frames saved:** every `rollout.frame_every` = 10th step (1 s at 10 Hz), every `rollout.tail_every` = 4th
  step from `t_max_coverage` to the end, and always the last step. Every step is still in `steps.parquet`;
  only the PNGs are subsampled. The last frame is an addition to the CLAUDE.md spec: it shows where a
  failed episode ended up, which `push_away` and `stall` need, and costs one PNG.
- **Same sampler, batch size and torch seed as eval.** The logger loads the checkpoint through
  `eval.load_actor` and steps with `eval.batch_size`, so on the same seeds it produces exactly the episodes
  `eval.py` reports (verified: feasibility §9). Episode rows are built from the runner's `EpisodeResult`,
  not recomputed from the step rows.
- **Privileged state comes from `info`** (`pos_agent`, `block_pose`, `coverage`), with the policy still on
  `pixels_agent_pos`; no second `obs_type` (feasibility §5).
- **Re-runs:** `rollouts/<run_id>/<seed_set>/` has room for one version only, so a re-run with identical
  inputs (checkpoint, seeds, sampler, batch size, device, torch seed, frame settings; stored in `meta.json`)
  is skipped, and one with different inputs raises instead of overwriting. `episodes.parquet` is written
  last and marks completion. Each episode's frame dir is cleared before its frames are written.
- **Seed-set guard:** the logger refuses env seeds outside the named seed block, so dev seeds cannot be
  logged as `selection` or `eval`.

**Why:** Phase 3–5 read these files, and the selection rollouts must describe the same policy behaviour
that eval measures.
