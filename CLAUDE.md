# CLAUDE.md — Failure-Driven Data Engine (PushT)

## Project summary

Use FiftyOne and CLIP to find where a diffusion policy fails on PushT, curate targeted training data for those failures, and retrain. The core claim:

> **Targeted data beats the same amount of random data.**

Secondary question: does curation driven by visual embeddings (CLIP) work as well as curation driven by privileged simulator state?

Everything runs in simulation. No hardware.

- **Benchmark:** PushT via `gym-pusht`. A circular pusher moves on a 2D table and must push a T-shaped block onto a target outline.
- **Data:** `lerobot/pusht`, ~200 human demos (verify the exact count in Phase 0). Each step has a 96×96 image, the pusher position (x, y), and an action (target x, y).
- **Policy:** Diffusion Policy from LeRobot: ResNet-18 vision encoder and a 1D U-Net denoiser. Default LeRobot PushT config.
- **Curation:** FiftyOne (open source) and CLIP embeddings.
- **CLIP is not part of the policy.** It is only the curation tool.

## Working rules

1. **Plan before coding.** For each phase, propose the plan, then implement.
2. **Use LeRobot, don't rewrite it.** Use `lerobot-train`, `LeRobotDataset`, LeRobot's env construction, and its policy loading. Write only the glue.
3. **Acceptance criteria are gates.** Don't start the next phase until the current phase's criteria pass. If a criterion can't be met, stop and report what's blocking.
4. **Determinism.** Every script takes a seed. Every split, selection, training run, and eval must be reproducible from config and seed.
5. **Small, reviewable changes.** One logical change per commit. Commit messages say what and why.
6. **Test our logic, not LeRobot.** Unit-test schemas, heuristics, selectors, splits, and CI math with synthetic data. Mark GPU or full-sim tests `@pytest.mark.slow`.
7. **Explain PyTorch.** The developer is new to PyTorch. Comment tensor shapes and non-obvious choices briefly.
8. **Compute discipline.** Develop and debug locally (Mac: CPU/MPS) for unit tests and smoke runs. Code targets a CUDA GPU (Nebius, Northeastern Explorer, or AWS EC2 — to be decided); device is auto-detected/configurable. Never launch a paid run without explicit approval. Log GPU-hours per run.
9. **No silent scope creep.** Implement Phase 8 extensions only when asked.
10. **Verify, don't assume.** Anything marked *(verify)* must be checked against the installed versions and recorded in `docs/feasibility.md` before code depends on it.

## Repository layout

```
.
├── CLAUDE.md
├── README.md                 # results-first writeup (Phase 7)
├── pyproject.toml
├── Makefile
├── configs/
│   ├── base.yaml             # split sizes, budget, seeds, eval settings, paths
│   └── experiment/*.yaml     # overrides per experiment
├── dengine/
│   ├── config.py             # dataclass configs + YAML loading
│   ├── splits.py             # initial-train / retrieval-pool split; eval & selection seeds
│   ├── data/
│   │   ├── subset.py         # build a LeRobot-loadable dataset from episode IDs
│   │   ├── schema.py         # rollout record schemas + validation
│   │   └── demo_state.py     # recover block pose for demos (Phase 0 decides method)
│   ├── rollout/
│   │   ├── runner.py         # custom rollout loop w/ per-step logging
│   │   └── logger.py         # parquet + frames
│   ├── analysis/
│   │   ├── heuristics.py     # rule-based failure typing from state
│   │   ├── embed.py          # CLIP embeddings (rollout frames + pool frames)
│   │   ├── fo_ingest.py      # rollouts + pool -> FiftyOne datasets
│   │   └── cluster.py        # failure clustering in CLIP space
│   ├── select/
│   │   ├── random.py         # random baseline
│   │   ├── targeted_clip.py  # nearest pool demos in CLIP space
│   │   └── targeted_state.py # nearest pool demos in sim-state space
│   ├── eval.py               # fixed-seed eval: coverage, success, CIs
│   ├── train.py              # thin wrapper over lerobot-train
│   └── loop.py               # orchestrator
├── scripts/                  # slurm templates, one-off utilities
├── notebooks/                # analysis only, no core logic
├── tests/
├── docs/
│   ├── feasibility.md        # Phase 0 findings
│   ├── taxonomy.md           # PushT failure taxonomy (Phase 4)
│   └── decisions.md          # running log of design decisions + why
└── runs/                     # gitignored outputs
```

## Experimental design (fixed — don't change without asking)

### Split

- Seeded split of all demos into an **initial train set** (`n_init`, default 50) and a **retrieval pool** (the rest). Save it to `runs/<exp>/split.json`.
- Tune `n_init` in Phase 1 so baseline success leaves room to improve (target ~20–60%). Log the final value in `docs/decisions.md`.
- Selectors may only draw from the pool.

### Arms

All arms start from the same initial set, add the same budget `B` (default 25 demos), and use identical training config and steps. Each arm is retrained from scratch.

| Arm | Training data |
|---|---|
| `baseline` | initial set |
| `random` | initial + B uniformly random pool demos |
| `targeted_clip` | initial + B pool demos nearest to failure clusters in CLIP space |
| `targeted_state` | initial + B pool demos nearest to failure states in sim-state space |

- **Seeds:** 3 training seeds per arm, so 12 training runs for the core result.
- **Budget accounting:** demos vary in length. Log the total frames each arm adds. If frame counts differ by more than ~15% between arms, flag it in `docs/decisions.md`.
- **Priority if compute is tight:** drop `targeted_state` first. `targeted_clip` vs. `random` is the core comparison.
- **Iterations:** 1 round by default. Multi-round (re-roll out, re-select, retrain) is a config flag (`iterations`), Phase 8.

### Seeds: eval vs. selection

- **Eval seeds:** a fixed list of env reset seeds, identical for every checkpoint. Default 300 episodes.
- **Selection seeds:** a separate, disjoint list, used only for the rollouts that drive curation. Default 200 episodes.
- Unit-test the disjointness.

### Metrics

- **Coverage:** the maximum overlap between the T-block and the target during an episode, from 0 to 1.
- **Success:** max coverage ≥ 0.95 *(verify against gym-pusht's success definition and max episode steps)*.
- **Reporting, per arm:**
  - Success rate with a 95% Wilson CI per training seed
  - Mean ± std across seeds
  - Pooled bootstrap CI
  - Mean max coverage
  - Success rate per failure type: does targeting reduce the targeted failure type specifically?

### Targeting method (v1)

1. **Find failures.** Roll out the baseline on selection seeds. Failed episode: max coverage < 0.95.
2. **Failure frames.** For each failed episode, let `t*` be the step of max coverage. Take frames from `t*` to the end of the episode (subsample every k steps). These are the states where the policy got stuck or regressed.
3. **Discovery (FiftyOne + CLIP).** Embed the failure frames with CLIP and run UMAP in FiftyOne. Cluster the embeddings (k-means or HDBSCAN on the CLIP embeddings, not on the UMAP projection). Cross-check clusters against the heuristic failure types from Phase 4 and record the agreement.
4. **Allocate budget.** Split `B` across clusters in proportion to cluster size (minimum 1 demo per cluster above a size threshold). Use the same allocation for both targeted arms.
5. **`targeted_clip`.**
   - Embed every pool frame with CLIP.
   - For each failure frame in a cluster, find its k nearest pool frames (cosine similarity).
   - Score each pool episode by its count of nearest-neighbor hits.
   - Take the top-scoring episodes up to that cluster's allocation, without duplicates across clusters.
6. **`targeted_state`.** Same procedure, but the distance is on the state vector `[agent_x, agent_y, block_x, block_y, sin θ, cos θ]`, normalized per dimension. This requires block pose for pool demos (see Phase 0).
7. **Log every selection:** the cluster, the scores, and the chosen episode IDs, written to `runs/<exp>/selections/<arm>.json`.

## Phase 0 — Environment and feasibility spikes

**Goal:** prove the risky pieces work before writing project code.

Tasks:
1. Package skeleton: `pyproject.toml`, `Makefile`, pre-commit (ruff, black), pytest.
2. Install LeRobot with the PushT extra (`gym-pusht`). Record exact versions.
3. Run one gym-pusht episode headless. Save a frame.
4. Load `lerobot/pusht` with `LeRobotDataset`. Document:
   - Episode count
   - Observation keys
   - Image resolution
   - Episode length distribution
   - Whether block pose is stored
5. Document gym-pusht's `obs_type` options *(verify)*, which one exposes block pose (x, y, θ) during rollouts, the success threshold, and max episode steps.
6. **Critical spike: subset training.** Determine how to run `lerobot-train` on a specific list of episode IDs (an episode filter option, or a new local `LeRobotDataset`). Prototype it and confirm training starts on the subset.
7. **Critical spike: demo block pose.** If `lerobot/pusht` doesn't store block pose, try these in order:
   - (a) `lerobot/pusht_keypoints` or another variant that stores environment state
   - (b) reset the env to the demo's initial state and replay its actions, checking that replayed frames match the recorded ones
   - (c) if neither works, `targeted_state` falls back to initial-state-only nearest neighbors, or is dropped

   Record the outcome in `docs/decisions.md`.
8. Time a short Diffusion training run (e.g. 2k steps) and eval episodes on the target GPU and extrapolate full-run cost. If 12 full runs don't fit the compute budget, propose a reduced step count (identical across all arms) and get approval. Faster inference (fewer denoising steps, e.g. DDIM) is pre-approved if applied identically to all arms.

Acceptance criteria:
- `docs/feasibility.md` answers all points above with commands and outputs.
- A training run that demonstrably uses only a chosen subset (its loaded episode IDs are logged).
- The demo block pose decision is recorded.

`make` targets: `make setup`, `make test`, `make sim-check`.

## Phase 1 — Baseline policy

**Goal:** a reproducible baseline that fails often enough to analyze.

Tasks:
1. `config.py`: dataclass configs loaded from YAML.
2. `splits.py`: seeded split plus eval and selection seed lists, saved as JSON. Unit-test determinism and disjointness.
3. `data/subset.py`: build a trainable dataset from episode IDs, using the Phase 0 mechanism.
4. `train.py`: wrapper calling `lerobot-train` with the default Diffusion PushT config, the subset, and an output dir under `runs/`.
5. `eval.py`: fixed-seed eval returning per-episode max coverage and success, plus CIs.
6. Train the baseline on `n_init` demos and evaluate it.

**Do not use the pretrained `lerobot/diffusion_pusht` checkpoint as the baseline.** It was trained on all demos, including the pool. It may be used only as a sanity check that eval works (it should score near published numbers).

Acceptance criteria:
- Baseline success is roughly 20–60%. Adjust `n_init` if not, and log the change.
- Re-running with the same seed reproduces the split exactly, and the success rate is within noise.
- Tests pass for splits, config loading, and the CI math.

## Phase 2 — Rollout logger

**Goal:** structured per-episode and per-step records for every rollout.

Tasks:
1. `data/schema.py`: record schemas and validation.
2. `rollout/runner.py`: a custom loop that loads a checkpoint, steps gym-pusht with the state-exposing `obs_type` (the policy still receives only image and agent position), and records each step.
3. `rollout/logger.py`: writes the outputs.

Per-episode record (`episodes.parquet`):
- `episode_id`, `run_id`, `arm`, `train_seed`, `env_seed`, `seed_set` (eval or selection)
- `success`, `max_coverage`, `t_max_coverage`, `final_coverage`, `episode_length`
- `init_agent_pos`, `init_block_pose`

Per-step record (`steps.parquet`):
- `episode_id`, `t`, `agent_pos`, `block_pose`, `action`, `coverage`

Frames: save every k-th frame plus all frames from `t_max_coverage` onward (subsampled) as PNG under `runs/<exp>/frames/<episode_id>/`.

Acceptance criteria:
- The logged success rate matches `eval.py` on the same checkpoint and seeds.
- Schema tests pass on synthetic records.
- A 200-episode logged rollout completes on the target GPU. Record the runtime.

## Phase 3 — FiftyOne ingest and CLIP embeddings

**Goal:** failures are visible, searchable, and clustered.

Tasks:
1. `analysis/fo_ingest.py`:
   - **Rollouts dataset:** one sample per saved frame, grouped by episode, with all episode metadata plus `t`, `coverage`, and an `is_failure_frame` flag.
   - **Pool dataset:** one sample per pool frame, with `episode_id` and `t`.
2. `analysis/embed.py`: compute CLIP embeddings via the FiftyOne model zoo for both datasets, and cache them to disk keyed by frame. Record the CLIP variant in config.
3. `analysis/cluster.py`: cluster the failure-frame embeddings, write cluster IDs back to FiftyOne, and run `compute_visualization` (UMAP) for inspection.
4. Spot-check in the FiftyOne App: browse each cluster, write a one-line description, and save screenshots to `docs/`.

Acceptance criteria:
- Both datasets load in the App with correct metadata.
- Embeddings are cached and reproducible.
- Each cluster has a human-written description in `docs/taxonomy.md`.

## Phase 4 — Failure taxonomy and heuristics

**Goal:** label failure types from state, independent of CLIP.

Initial taxonomy (refine after inspecting real rollouts):

| Type | Heuristic (thresholds set from data, logged in `decisions.md`) |
|---|---|
| `rotation_error` | block position near target, angle error above threshold at `t_max_coverage` |
| `translation_error` | angle near target, position error above threshold |
| `stall` | low action variance and low block motion over N consecutive steps |
| `push_away` | coverage drops by more than X after `t_max_coverage` |
| `timeout_low` | max coverage below a low threshold for the whole episode |

Tasks:
1. `analysis/heuristics.py`: assign each failed episode a primary type (and optional secondary types).
2. Hand-label 50 failures in the FiftyOne App using tags, and measure heuristic accuracy against them.
3. Compute agreement between CLIP clusters and heuristic types (a contingency table and adjusted Rand index). Report it as a finding.

Acceptance criteria:
- Heuristic accuracy against hand labels is reported. Iterate the heuristics if accuracy is below ~70%.
- `docs/taxonomy.md` has definitions, thresholds, examples, and the cluster–type agreement table.

## Phase 5 — Selectors

**Goal:** three selectors with identical interfaces and budgets.

Interface: `select(pool_ids, failures, budget, seed) -> list[episode_id]`, plus a selection log.

Tasks:
1. `select/random.py`
2. `select/targeted_clip.py`: the frame-level kNN vote described above.
3. `select/targeted_state.py`: the same procedure on normalized state vectors.
4. Shared budget allocation across clusters, so both targeted arms use the same allocation.

Acceptance criteria:
- Unit tests on synthetic data: no duplicates, only pool IDs returned, exact budget, deterministic under a seed.
- A test where planted failure clusters are recovered by the targeted selectors.
- Selection logs are written for every arm.
- Report the overlap between the two targeted arms' selections (Jaccard).

## Phase 6 — Experiment orchestration

**Goal:** one command runs the full experiment.

`loop.py` runs these steps:
1. Split
2. Train baseline (×3 seeds)
3. Selection rollouts on the baseline
4. Ingest, embed, cluster, apply heuristics
5. Select for each arm
6. Train each arm (×3 seeds)
7. Eval everything on eval seeds

Requirements:
- Resumable: skip any step whose outputs already exist and match the config hash.
- Launch templates in `scripts/` (Slurm for Explorer; plain shell for Nebius/EC2 VMs).
- Per-run GPU-hours logged to `runs/<exp>/compute.csv`.
- Selection rollouts use one baseline seed by default (configurable), and the same selections feed every training seed of an arm.

Acceptance criteria:
- A dry run with tiny step counts completes end to end.
- Final runs are launched only after approval if they use paid compute.

## Phase 7 — Analysis and writeup

Deliverables:
- **Main figure:** success rate per arm with CIs.
- **Secondary figures:**
  - Mean max coverage per arm
  - Per-failure-type success rates per arm
  - The CLIP vs. state comparison
- **FiftyOne screenshots:** failure clusters and selected pool demos next to the failures they target.
- **README:** results first, then method, then limitations, and the honest version of the numbers.

Limitations to state explicitly:
- A single task
- 2D simulation
- A small number of training seeds
- CLIP on 96×96 synthetic frames
- State-based selection uses privileged information that isn't available in the real world

## Phase 8 — Extensions (only when asked)

- **Multi-round iterations:** re-roll out each arm, re-select, retrain. Plot success per iteration for targeted vs. random.
- **Embedding ablation:** DINOv2 vs. CLIP for `targeted_clip`.
- **Auto-tagging classifier:** a small model trained on the hand labels to tag new rollouts.
- **LIBERO port:** rerun the pipeline on 3 LIBERO tasks (requires headless MuJoCo/EGL on Explorer).
- **Small world model:** VAE + RNN on PushT, then test whether its prediction error rises before failures (an early-warning signal).
- **GR00T zero-shot eval** on LIBERO through the same FiftyOne taxonomy, using Nebius credit.
