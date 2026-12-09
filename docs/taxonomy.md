# PushT failure taxonomy (Phase 4)

Status: **definitions and provisional thresholds.** Thresholds are set from gym-pusht's coverage geometry
and one pretrained-checkpoint rollout on dev seeds (below), not yet from the baseline's own rollouts.
Examples, hand-label accuracy and the cluster–type agreement table are placeholders until the Phase 2
baseline rollouts and the Phase 3 clusters exist.

Code: `dengine/analysis/heuristics.py` (typing), `dengine/analysis/agreement.py` (accuracy, agreement).
Thresholds: `heuristics:` in `configs/base.yaml`.

## Measuring error against the goal

The goal pose is fixed in gym-pusht 0.1.8: `info["goal_pose"] = [256, 256, π/4]`, in the same convention as
`block_pose` (pymunk body origin + angle). Verified against the installed env by
`tests/test_geometry.py::test_constants_match_gym_pusht`.

- **Position error** is the distance between the block's centre of gravity and the goal's (local CoG
  `(0, 45)`), not between body origins. Physics rotates the block about its CoG, so measuring at the origin
  would count a pure rotation as ~0.8 px of translation per degree.
- **Angle error** is `|wrap(θ − π/4)|` in degrees, wrapped to [−180°, 180°). `block.angle` is unbounded
  in pymunk, so wrapping is required. The T has no rotational symmetry, so there is no ambiguity.

Coverage is very sensitive to both. Each error alone, from the env's own coverage function:

| Error | 1 | 2 | 3 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|---|---|
| Translation (px), worst direction | 0.973 | 0.947 | 0.921 | 0.869 | 0.747 | 0.525 | 0.335 |
| Rotation about CoG (deg) | 0.980 | 0.960 | 0.940 | 0.901 | 0.810 | 0.642 | 0.499 |

So success (coverage > 0.95) needs the block within ~2 px and ~2.5° of the goal at once. Roughly, 1 px of
translation costs as much coverage as 1° of rotation (~0.025 vs ~0.02 per unit).

## Types

Each **failed** episode (max coverage ≤ 0.95) gets every type whose rule holds; the primary type is chosen
by precedence. "At the peak" means at step `t_max_coverage`.

| Type | Rule | Default (provisional) |
|---|---|---|
| `timeout_low` | max coverage < `timeout_low_max_coverage` | 0.5 |
| `push_away` | max − final coverage > `push_away_drop` | 0.2 |
| `wrong_orientation` | at the peak: position error ≤ `position_near_px` and angle error > `wrong_orientation_min_deg` | 30 px, 45° |
| `rotation_error` | at the peak: position error ≤ `position_near_px` and `rotation_min_deg` < angle error ≤ `wrong_orientation_min_deg` | 30 px, 1°–45° |
| `translation_error` | at the peak: position error > `translation_min_px` and angle error ≤ `angle_near_deg` | 1 px, 10° |
| `stall` | some `stall_window` consecutive steps with action spread < `stall_action_std_px` and block motion < `stall_block_motion_px` | 20 steps, 5 px, 2 px |
| `unclassified` | no rule holds (reported, not forced into a type) | |

Action spread is the root of the summed per-axis variance of the action over the window (px). Block motion
is the path length of the block's fastest-moving corner over the window (px), so it captures rotation in
place as well as translation.

**Primary type precedence:** `timeout_low` > `push_away` > `wrong_orientation` > `rotation_error` /
`translation_error` > `stall` > `unclassified`. When both rotation and translation hold, the larger of
`ang_err / rotation_min_deg` and `pos_err / translation_min_px` wins (rotation on an exact tie).
Rationale in `docs/decisions.md`.

## Provisional calibration: pretrained checkpoint on dev seeds

`lerobot/diffusion_pusht` (trained on all demos, so *not* our baseline), DDIM-10, dev seeds
300000–300099, MPS, batch 50, `torch_seed=0`. 55/100 succeed; the 45 failures have median max coverage
0.922 (IQR 0.803–0.943). Logged peak poses reproduce the logged coverage exactly through the env's own
coverage function (max abs diff 2e-16), which confirms the goal pose and pose convention.

What the data showed, and the threshold it set:

- **Near misses dominate.** 30/45 failures peak at coverage ≥ 0.9, with the block 1–5 px and 0.1–4.5° off.
  Successful episodes peak at a median 1.6 px / 0.9°. Almost every near miss has *both* errors above 1 px
  and 1°, so the 1 px / 1° minimums make the tie-break (dominant error) decide between rotation and
  translation. A minimum of ~2 px / 2.5° (the error that alone still allows success) would leave many
  combined near misses with no type.
- **A wrong-orientation local optimum.** 9/45 failures peak with the block rotated 85–120° from the goal.
  Rotated ~110–120°, the T can still reach 0.66–0.69 coverage (best over CoG offsets up to 40 px), and the
  policy settles there with the CoG 1–39 px (8 of 9 within 27 px) from the goal's. `position_near_px`
  was raised from 10 to **30 px** so these count as on the target area rather than `unclassified`. They
  are a distinct mode worth targeting, so they get their own type, `wrong_orientation`, split from
  `rotation_error` at **45°**: the middle of the empty gap between near misses (≤ 4.5°) and this
  optimum (≥ 85°).
- **Push-away drops have no clean gap.** Drops of 0.10–0.16 are near misses that dithered off
  (e.g. 0.94 → 0.81), while ≥ 0.21 are clear regressions (to 0.30–0.80, or 0 in one case). The largest gap
  in the upper range is 0.159 → 0.214, so `push_away_drop` was raised from 0.1 to **0.2**.
- **Stall is driven by the action spread.** The block sits still for 20 steps at some point in *every*
  failure (it rests whenever it is not being pushed), so the block-motion test rarely discriminates and the
  action spread does: its per-episode minimum over windows has quartiles 4.3 / 7.3 / 13.1 px. At 5 px,
  13/45 failures stall, all as a secondary type.

Resulting distribution (primary), measured before `wrong_orientation` existed: translation_error 19,
rotation_error 16, push_away 8, timeout_low 2, stall 0, unclassified 0. Secondary: rotation_error 20,
translation_error 14, stall 13. Up to 8 of those 16 `rotation_error` episodes (the 85–120° cases within
30 px) now classify as `wrong_orientation`; not re-measured, since the thresholds are re-set from the
baseline anyway.

## Examples

Placeholder: one FiftyOne screenshot per type from the baseline's selection rollouts.

## Hand-label accuracy

Placeholder: 50 hand-labelled failures (FiftyOne tags), `agreement.label_accuracy`. Target ≥ ~70% primary
accuracy; iterate the thresholds if below.

## Cluster–type agreement

Placeholder: `agreement.cluster_type_agreement` contingency table and ARI between the Phase 3 CLIP clusters
and the primary types, at frame level (each failure frame takes its episode's type) and at episode level
(majority cluster per episode).

## Cluster descriptions

Placeholder: one human-written line per CLIP cluster (Phase 3).
