"""Data selectors: pick B retrieval-pool demos to add to the initial train set.

Every selector module (`random`, `targeted_clip`, `targeted_state`) exposes `ARM` and one function with
the same signature, so the orchestrator can call any of them the same way:

    select(pool_lengths, failures, pool_frames, budget, seed, cfg) -> Selection

- pool_lengths: {pool episode id: number of frames}. Its keys are the pool from split.json; the lengths
  are used for frame-budget accounting.
- failures: `FailureFrames` (ignored by `random`).
- pool_frames: `PoolFrames` (ignored by `random`; `targeted_clip` needs `embedding`, `targeted_state`
  needs `state`).
- budget: B, the exact number of episodes returned.
- seed: drives the random draw and all tie-breaking.
- cfg: `dengine.config.SelectConfig`.

Write the result with `selection.write_selection_log(sel, exp_dir)` -> runs/<exp>/selections/<arm>.json.
"""
