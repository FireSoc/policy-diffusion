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

### D7. CLIP variant: open_clip ViT-B/32 (OpenAI weights) via the FiftyOne zoo (Phase 3, 2026-12-08)

**Decision:** embeddings come from the FiftyOne zoo model `open-clip-torch` with `clip_model: ViT-B-32`,
`clip_pretrained: openai` (`analysis.*` in config). The variant is part of the cache path
(`embeddings/open_clip__ViT-B-32__openai/`), so changing it can never mix embeddings from two models.

**Why not the zoo's `clip-vit-base32-torch`:** it is the same OpenAI weights as a TorchScript file, and
loading it on MPS fails (`Cannot convert a MPS Tensor to float64`). The open_clip build runs on CPU, MPS and
CUDA. ViT-B/32 is the smallest standard CLIP; the 96×96 frames are upsampled to 224 by its preprocessing
anyway, so a larger variant is unlikely to see more detail. DINOv2 is the Phase 8 ablation.

**Storage and distance:** the cache holds raw embeddings (float32, D = 512). Clustering L2-normalises them
first, so k-means groups by cosine similarity, which is how CLIP embeddings are meant to be compared. The
Phase 5 selectors should also use cosine similarity (normalise, then dot product).

**Device:** MPS and CPU give slightly different floats for the same image. The cache does not record the
device, so an experiment should embed everything on one device (in practice: the machine that runs Phase 3).

### D8. Pool frames are extracted to PNGs, one dir per demo (Phase 3, 2026-12-08)

**Decision:** `runs/<exp>/pool_frames/<episode_id:03d>/<t:04d>.png`, where `episode_id` is the original
`lerobot/pusht` episode index and `t` its `frame_index`. It mirrors the rollout layout
`frames/<episode_id>/<t:04d>.png`. Frames are decoded with `LeRobotDataset` (torchcodec) and written
losslessly; an episode dir is written to a temp dir and renamed, and complete dirs are skipped.

**Why:** FiftyOne samples need image files. Lossless PNG of the decoded video frame means the embedding sees
exactly what the policy trains on. Pool frames therefore carry the dataset's video-compression noise, while
rollout frames are rendered directly by the sim (D1 measured the difference: 0.59/255 mean abs error); this
is small, but it is a systematic domain gap between the two sides of the kNN search.

### D9. Frame keys, not FiftyOne ids, identify frames; FiftyOne is a view of the files (Phase 3, 2026-12-08)

**Decision:** every frame is identified by its path relative to the experiment dir (`frame_key`, e.g.
`pool_frames/017/0005.png`). Embedding caches, the cluster table and the FiftyOne samples all carry it.
The plain files are the contract for downstream code; FiftyOne is for humans.

- FiftyOne datasets are `dengine__<exp>__rollouts` and `dengine__<exp>__pool`, persistent. **Re-ingest
  overwrites** (delete and rebuild from disk), so FiftyOne never drifts from the parquet/PNG sources.
  Re-running `embed` and `cluster` afterwards re-attaches `clip_embedding` and `cluster_id` from the caches
  in seconds.
- The embedding cache re-embeds a frame only if its key is new or its PNG bytes changed (sha1 digest), so
  re-rolling an episode with the same `episode_id` cannot leave a stale embedding behind.
- Caveat: the FiftyOne database is per user, not per worktree. Two worktrees ingesting the same experiment
  name overwrite each other's datasets (and the samples point at one worktree's files). Use distinct
  experiment names when ingesting from parallel checkouts.

### D10. Failure clustering inputs and output (Phase 3, 2026-12-08)

**Decision:**
- **Input:** the failure frames (failed episode, `t >= t_max_coverage`) of one rollout set, by default the
  selection rollouts of `baseline_s<train.seeds[0]>` (CLAUDE.md Phase 6: one baseline seed drives
  selection). `analysis.failure_frame_stride` keeps steps `t_max, t_max + k, ...` of the frames the logger
  saved; the default 1 uses every saved failure frame, since the logger already subsamples.
- **Method:** k-means (`n_init=10`, `random_state=cfg.seed`) on L2-normalised CLIP embeddings, default
  k = 6, a placeholder until real failures exist; HDBSCAN is available via `analysis.cluster_method`.
  Never on the UMAP projection, which only exists for inspection.
- **Labels:** relabelled by size (0 = largest), so ids are stable under k-means' arbitrary numbering.
  HDBSCAN noise is -1; the Phase 5 budget allocation should ignore it.
- **Output:** `runs/<exp>/analysis/failure_clusters.parquet` (`episode_id, run_id, seed_set, t,
  frame_key, cluster_id`, one row per clustered frame) plus `failure_clusters.json` (parameters, per-cluster
  frame and episode counts).

### D11. Failure-type heuristics: error measure, precedence, provisional thresholds (Phase 4, 2026-12-08)

**Decision:** `dengine/analysis/heuristics.py` types each failed episode from the rollout state tables.
Pose error is measured against gym-pusht's fixed goal `[256, 256, π/4]` (verified against
`info["goal_pose"]` in a slow test), position at the block's centre of gravity, angle wrapped to
[−180°, 180°). Primary type precedence: `timeout_low` > `push_away` > `wrong_orientation` >
`rotation_error` / `translation_error` > `stall`, with `unclassified` when no rule holds. Rotation vs
translation, when both hold, goes to the larger error relative to its minimum.

**Why:** measuring at the CoG keeps a pure rotation from looking like translation (the body origin is 45 px
from the CoG). `timeout_low` first because pose error at the peak means nothing if the block never got
close; `push_away` next because it dominates the failure frames (t* to end) that curation targets;
rotation/translation before stall because they say *what* data is missing, while stalling is a symptom
that accompanies most near misses. `unclassified` is reported rather than forced.

**Thresholds are PROVISIONAL** (`heuristics:` in `configs/base.yaml`): set from the env's coverage
geometry and a 100-episode pretrained-checkpoint rollout on dev seeds (docs/taxonomy.md has the numbers).
Two changed after looking at that rollout: `position_near_px` 10 → 30 (a wrong-orientation local optimum
at ~110–120° with the CoG up to ~27 px off) and `push_away_drop` 0.1 → 0.2 (separates dithering from
clear regressions). They must be re-set from the baseline's own selection rollouts and checked against the
hand labels (target ≥ ~70% primary accuracy) before any reported number uses them.

### D12. `wrong_orientation` is its own failure type, split from `rotation_error` at 45° (Phase 4, 2026-12-08)

**Decision:** a sixth type, `wrong_orientation`: at the peak the block is on the target area (CoG within
`position_near_px`) but its angle error exceeds `wrong_orientation_min_deg` (45°). `rotation_error` now
covers 1°–45°, so the two never both fire. Precedence: after `push_away`, before rotation/translation.
Extends the CLAUDE.md taxonomy, which says to refine it after inspecting rollouts.

**Why:** on the pretrained checkpoint's dev-seed rollout, 9/45 failures settle with the T rotated
85–120° (a ~110–120° T still covers ~0.67 of the target), while near misses are ≤ 4.5° off. These are a
different failure, needing different demos (large re-orientation) than a fine rotation miss, and
lumping them together would blur the per-type success rates the experiment reports. 45° sits in the
middle of the empty gap; like the other thresholds it is provisional.

### D13. Cluster–type agreement is computed per failure frame by default (Phase 4, 2026-12-08)

**Decision:** `agreement.cluster_type_agreement` gives each CLIP-clustered failure frame its episode's
primary heuristic type and computes the contingency table and adjusted Rand index over frames.
`level="episode"` (majority cluster per episode, ties to the smallest id) is the robustness check.
HDBSCAN noise (−1) counts as a cluster unless filtered by the caller.

**Why:** clusters are per frame and the targeted selectors allocate budget by failure-frame counts, so an
episode should weigh in proportion to its frames. ARI is computed from the contingency table in our own
code (tested against scikit-learn) so the core package does not need the curation extra.

### D14. Demo states: frame t is pre-action, rollout step t is post-action (Phase 4, 2026-12-08)

**Decision:** `dengine/data/demo_state.py` returns, per lerobot/pusht frame, `agent_pos` from
`observation.state` and `block_pose` from a Kabsch fit to `pusht_keypoints` (D1), keyed by
`(episode_index, t = frame_index)`. Frame t is the state *before* action t (LeRobot's convention), unlike
rollout step t (after action t). Not shifted, because `targeted_state` only does nearest-neighbour search
over states, where the offset is irrelevant. All 206 episodes take ~6 s to compute (max fit residual
1.5e-5 px) and are cached as parquet when `cache_dir` is given. Demo θ is in (−π, π]; rollout θ is
unbounded, which `state_vector`'s sin/cos absorbs.

### D15. Selector interface and inputs (Phase 5, 2026-12-08)

**Decision:** every selector (`dengine/select/{random,targeted_clip,targeted_state}.py`) exposes
`select(pool_lengths, failures, pool_frames, budget, seed, cfg) -> Selection`. Inputs are plain numpy
arrays, one row per frame: `FailureFrames(episode_id, t, cluster_id, embedding (N, D), state (N, 6))` and
`PoolFrames(episode_id, t, embedding (M, D) | None, state (M, 6) | None)`. `pool_lengths` maps each pool
episode id to its frame count and replaces the spec's `pool_ids`, because the log must report frames added.

**Why:** keeps the selectors independent of FiftyOne, CLIP and the simulator, so Phases 3/4 can change how
features are made without touching selection. Failure frames must carry both features, so both targeted
arms vote with the same frames and get the same allocation. Pool features are optional, so the pool's
CLIP and state rows need not be aligned (the orchestrator can pass two `PoolFrames`). Selectors reject
pool frames from non-pool episodes, so the initial train set can never be selected.

### D16. Budget allocation: largest remainder with pinned minimums (Phase 5, 2026-12-08)

**Decision:** B is split across failure clusters in proportion to failure-frame count, by largest
remainder (Hamilton). Clusters with at least `select.min_cluster_size` frames (default 5) get at least 1:
any whose quota is below 1 is pinned to 1 and the rest of B is re-apportioned over the others, repeating
until stable. Smaller clusters and HDBSCAN noise (`cluster_id = -1`) get 0. If B is smaller than the
number of eligible clusters, the B largest get 1 each. Ties: larger cluster first, then smaller id.

**Why:** the allocation always sums exactly to B and is seed-independent. Pinning before rounding keeps the
large clusters as close to proportional as possible (rounding first and then patching zeros takes
seats from them arbitrarily).

### D17. kNN vote: cluster order, fallback and tie-breaking (Phase 5, 2026-12-08)

**Decision:**
- Each failure frame votes for its `select.k_neighbors` (default 10) nearest pool frames; an episode's
  score is its hit count. Clusters pick **round-robin**: one episode per cluster per round, each taking
  its best-scoring episode not yet chosen. Within a round the cluster with the smallest allocation goes
  first (ties: smaller id).
- **Fallback:** if a cluster runs out of episodes with at least one hit, the leftover slots are filled
  after all clusters have picked, from the remaining pool ranked by hits from *all* failure frames
  (noise and small clusters included), then by zero-hit episodes. Every fallback pick is logged in
  `fallback`, and each cluster logs its `shortfall`.
- **Ties** between episodes with equal hits are broken by a seeded random permutation of the pool (not by
  episode id, which would bias towards low ids). Neighbour ties are broken by pool row order after a
  canonical sort by (episode, t), so results don't depend on how the caller ordered the frames.

**Why:** the total is always exactly B and fully reproducible from (inputs, config, seed). Round-robin
instead of each cluster filling its whole allocation in turn: with greedy largest-first picking, a large
cluster could take the demo a 1-slot cluster ranked first, leaving that failure mode with a worse demo.
Smallest-first within a round resolves contested demos in favour of the cluster that can least afford to
lose one (user decision, 2026-12-08).

### D18. State-space normalisation for `targeted_state` (Phase 5, 2026-12-08)

**Decision:** each of the 6 state dimensions `[agent_x, agent_y, block_x, block_y, sin θ, cos θ]` is
z-scored with the mean and std of the **pool frames**, applied to both failure and pool frames; distance is
Euclidean. The mean and std are written to the selection log (`params.norm_mean`, `params.norm_std`).

**Why:** raw positions span 0–512 px while sin/cos span [−1, 1], so unnormalised distances would ignore
the angle, which matters for the rotation failures seen in Phase 1. The pool is the fixed set being
searched; failure-frame statistics are a skewed sample that would change with every baseline. Known
trade-off: z-scoring sin and cos separately weights angle as two dimensions, slightly unevenly around the
circle.

### D19. Frame-budget check and selection logs (Phase 5, 2026-12-08)

**Decision:** each selection log (`runs/<exp>/selections/<arm>.json`) records `frames_added`.
`selection.frame_imbalance(frames_by_arm, select.frame_tolerance)` returns every pair of arms whose added
frame counts differ by more than 15% relative to the smaller one; Phase 6 should record any flagged pair
here. `selection.jaccard` measures the overlap between the two targeted arms' picks.

### D20. Untuned curation defaults are kept until the real baseline exists (Phase 5, 2026-12-08)

**Decision:** keep these defaults as placeholders. Don't tune them on the pretrained checkpoint:

| Setting | Default | Re-set from |
|---|---|---|
| `rollout.frame_every` / `rollout.tail_every` | 10 / 4 steps | failure-frame counts per cluster in the baseline's selection rollouts |
| `analysis.n_clusters` | 6 | the baseline's failure frames (cluster inspection in the App, agreement with heuristic types) |
| `select.k_neighbors` | 10 | the baseline's pool hit distribution (enough distinct hit episodes per cluster, little fallback) |
| `select.min_cluster_size` | 5 frames | the baseline's cluster sizes |
| `select.frame_tolerance` | 0.15 | fixed by CLAUDE.md (~15%) |

The `heuristics:` thresholds are provisional on the same terms (D11).

**Why:** the pretrained checkpoint was trained on every demo, so its failures are not the baseline's.
Tuning on it would fit the curation to the wrong policy. Every value is re-set once, from the
baseline's *selection* rollouts (never the eval seeds), before any arm is selected, and logged here.
