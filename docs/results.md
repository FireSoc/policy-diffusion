# Policy Diffusion Results (base)

- **Updated:** 2026-12-30 12:02 PST (2026-12-30 20:02 UTC)
- **Seed set:** `eval` (300 fixed eval seeds, 100000-100299) | **Sampler:** `ddpm100`
- **Reported checkpoint step:** `100,000` (200k-step recipe/LR schedule truncated at 100,000)
- **Seeds completed so far:** `baseline`: 3/3, `random`: 3/3, `targeted_clip`: 3/3, `targeted_state`: 3/3

## Pooled Summary by Arm

| Arm | Seeds | Pooled k/n | Pooled Success | 95% Bootstrap CI | Seed Mean +/- Std | Mean Max Coverage |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| `baseline` | 0,1,2 (3) | 280/900 | 31.1% | [28.1%, 34.1%] | 31.1% +/- 1.5% | 0.691 |
| `random` | 0,1,2 (3) | 293/900 | 32.6% | [29.4%, 35.6%] | 32.6% +/- 5.2% | 0.780 |
| `targeted_clip` | 0,1,2 (3) | 315/900 | 35.0% | [32.0%, 38.1%] | 35.0% +/- 5.5% | 0.783 |
| `targeted_state` | 0,1,2 (3) | 423/900 | 47.0% | [43.8%, 50.3%] | 47.0% +/- 2.3% | 0.812 |

## Per-Seed Results

| Arm | Seed | k/n | Success Rate | 95% Wilson CI | Mean Max Coverage |
| --- | ---: | ---: | ---: | --- | ---: |
| `baseline` | 0 | 88/300 | 29.3% | [24.5%, 34.7%] | 0.717 |
| `baseline` | 1 | 96/300 | 32.0% | [27.0%, 37.5%] | 0.650 |
| `baseline` | 2 | 96/300 | 32.0% | [27.0%, 37.5%] | 0.706 |
| `random` | 0 | 85/300 | 28.3% | [23.5%, 33.7%] | 0.777 |
| `random` | 1 | 115/300 | 38.3% | [33.0%, 43.9%] | 0.780 |
| `random` | 2 | 93/300 | 31.0% | [26.0%, 36.4%] | 0.782 |
| `targeted_clip` | 0 | 115/300 | 38.3% | [33.0%, 43.9%] | 0.813 |
| `targeted_clip` | 1 | 86/300 | 28.7% | [23.8%, 34.0%] | 0.766 |
| `targeted_clip` | 2 | 114/300 | 38.0% | [32.7%, 43.6%] | 0.769 |
| `targeted_state` | 0 | 141/300 | 47.0% | [41.4%, 52.6%] | 0.820 |
| `targeted_state` | 1 | 148/300 | 49.3% | [43.7%, 55.0%] | 0.816 |
| `targeted_state` | 2 | 134/300 | 44.7% | [39.1%, 50.3%] | 0.801 |

## Pairwise Comparisons (Stratified Bootstrap)

| Comparison | Diff (pp) | 95% Bootstrap CI (pp) | Significant (95%) |
| --- | ---: | --- | --- |
| `random_minus_baseline` | +1.44 | [-2.78, +5.78] | No |
| `targeted_clip_minus_baseline` | +3.89 | [-0.56, +8.22] | No |
| `targeted_state_minus_baseline` | +15.89 | [+11.44, +20.33] | Yes |
| `baseline_minus_random` | -1.44 | [-5.67, +2.67] | No |
| `targeted_clip_minus_random` | +2.44 | [-1.89, +6.67] | No |
| `targeted_state_minus_random` | +14.44 | [+10.00, +18.89] | Yes |

## Side Note: Baseline Seed 0 at 200k Steps (Pre-Truncation Reference)

Before switching to the 100k-step budget, `baseline` seed 0 completed the full 200,000-step schedule and was evaluated on the same 300 eval seeds: **36.0%** (108/300, 95% Wilson CI [30.8%, 41.6%], mean max coverage 0.707). This run is kept for reference only and is excluded from the 100k arm comparison tables above.

## Experimental Notes & Deviations

- **100k-step budget (truncated 200k schedule):** Every arm is trained with the pinned 200k-step PushT recipe and cosine LR schedule (`steps=200000`, initial LR `1e-4`, LR at step 100k ~`5.02e-5`) and stopped cleanly once `checkpoints/100000` is saved. All reported evaluations use `checkpoints/100000`. Selection rollouts, clustering, heuristics, and selectors were re-run from `baseline` seed 0's 100k checkpoint so that curation targets the 100k baseline (the earlier 200k-driven selection is archived in `runs/base/archive_200k/`).
- **2026-12-29 billing outage (what was lost vs. reused):** The Nebius H100 VM was stopped by a billing cutoff on 2026-12-29 (~10:48 AM PST / 18:48 UTC) while training `baseline` s1 (at 175k) and `random` s0 (at 50k). **Reused:** `baseline` s0 and s1 `checkpoints/100000`, `random` s0 `checkpoints/050000` (resumed to 100k after verifying the deterministic random selection is unchanged), pool CLIP embeddings (`pool.npz`), and cached `lerobot/pusht_keypoints` demo states. **Discarded/redone:** `baseline` s1 steps 100k-175k (not needed under the 100k budget) and the 200k-driven selection rollouts/analysis.
- **Hand-label gate skipped:** The manual FiftyOne hand-labeling audit of failure taxonomy was skipped to allow autonomous execution.
- **Provisional D20 settings kept:** Failure clustering (`kmeans`, `n_clusters=6`), kNN voting (`k_neighbors=10`, `min_cluster_size=5`), and heuristic thresholds remain at their provisional `configs/base.yaml` values without retuning on baseline rollouts.
- **Completion status:** `baseline`: 3/3, `random`: 3/3, `targeted_clip`: 3/3, `targeted_state`: 3/3 (target: 3 training seeds per arm, 300 eval episodes each).
- **Statistical caveats:** With at most 3 training seeds per arm (and fewer while runs are in progress), between-seed variance is imprecisely estimated. The pooled stratified bootstrap CIs primarily reflect episode-level sampling uncertainty across the 300 fixed eval seeds and do not fully capture training-seed randomness. Small or overlapping differences between arms should be treated as inconclusive.

## Conclusions

Choosing demonstrations based on simulator state was the only approach that clearly outperformed adding the same number of random demonstrations. `targeted_state` reached 47.0% success, 14.44 percentage points above random (95% CI +10.00 to +18.89) and 15.89 points above baseline (95% CI +11.44 to +20.33). `targeted_clip` reached 35.0%, 2.44 points above random, but that difference is not statistically significant (95% CI -1.89 to +6.67). In this experiment, CLIP image similarity did not match the benefit of selecting by simulator state.

## Failure Analysis and Selection

The baseline seed 0 policy failed in 124 of 200 selection rollouts. Of these, 60 were wrong orientation, 31 were timeouts with low coverage, 13 pushed the block away, 13 were translation errors, and 7 were rotation errors. CLIP k-means (6 clusters, 4,592 failure frames) agreed only partly with these heuristic types: adjusted Rand index 0.436 at the frame level and 0.322 at the episode level.

Each augmented arm added 25 demonstrations, but the number of added frames differed: random 2,904, `targeted_clip` 3,405 (+17.3%), and `targeted_state` 3,486 (+20.0%). Both targeted arms exceeded the 15% frame-balance tolerance. Extra frames may account for part of the state-targeted gain, although CLIP-targeted selection added a similar number of frames without the same improvement. Jaccard overlap between selected demonstrations was 0.220 for the two targeted arms, 0.064 for CLIP-targeted and random, and 0.087 for state-targeted and random.

The per-episode bootstrap intervals above should not be read as fully independent across seeds, because every checkpoint was evaluated on the same 300 environment seeds and each arm used a single selected set of demonstrations.
