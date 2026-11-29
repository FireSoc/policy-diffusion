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
