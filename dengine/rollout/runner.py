"""Batched PushT rollouts with full simulator info.

Why not `lerobot-eval`: LeRobot 0.7's vector env drops `info["coverage"]` / `info["block_pose"]`, and its
eval loop spends ~3.6x extra time on videos/bookkeeping (docs/feasibility.md §3, §8). This loop builds
raw gym envs from LeRobot's `PushtEnvConfig` and feeds the policy through the same observation path
LeRobot uses (canonical_observation -> prepare_canonical_observation -> preprocessor), so policy inputs
are identical: the 96x96 image and the pusher position only.

`batch_size` envs advance in lockstep, one policy call per step for the whole batch. An env that has
finished keeps contributing its last observation (its action is ignored) until the batch is done, like
LeRobot's own eval.

Per-step logging (Phase 2, `dengine/rollout/logger.py`) attaches through two optional hooks: `on_step` sees
every env step of an active episode, and `on_episode_end` receives each episode's `EpisodeResult` as soon as
that env finishes, so a logger can flush the episode without waiting for the rest of the batch.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # headless pygame


@dataclass
class EpisodeResult:
    env_seed: int
    success: bool  # gym-pusht's is_success: coverage > 0.95 at some step (episode then terminates)
    max_coverage: float
    t_max_coverage: int  # step index (0-based, after the action) at which max coverage occurred
    final_coverage: float
    episode_length: int  # number of env steps taken
    init_agent_pos: list[float]
    init_block_pose: list[float]  # [x, y, theta]


class Actor(Protocol):
    """Maps a batch of raw gym observations to a batch of actions."""

    def reset(self) -> None: ...

    def __call__(self, raw_obs: Sequence[dict[str, Any]]) -> np.ndarray: ...  # (B, 2) sim pixels


# on_step(env_seed, t, action, obs_after, info_after) for every *active* env and step. `obs_after` and
# `info_after` are what env.step(action) returned, matching the schema's time convention (row/frame t =
# state after action t).
StepCallback = Callable[[int, int, np.ndarray, dict[str, Any], dict[str, Any]], None]
EpisodeCallback = Callable[[EpisodeResult], None]


def make_pusht_env():
    """One raw gym-pusht env, configured exactly like LeRobot's PushtEnvConfig."""
    import gym_pusht  # noqa: F401  (registers the env id)
    import gymnasium as gym
    from lerobot.envs.configs import PushtEnvConfig

    cfg = PushtEnvConfig()
    return gym.make(cfg.gym_id, disable_env_checker=True, **cfg.gym_kwargs)


def run_episodes(
    actor: Actor,
    env_seeds: Sequence[int],
    batch_size: int,
    make_env: Callable[[], Any] = make_pusht_env,
    on_step: StepCallback | None = None,
    on_episode_end: EpisodeCallback | None = None,
) -> list[EpisodeResult]:
    """Roll out one episode per env seed, `batch_size` at a time. Results are in `env_seeds` order."""
    envs = [make_env() for _ in range(min(batch_size, len(env_seeds)))]
    results: list[EpisodeResult] = []
    try:
        for start in range(0, len(env_seeds), batch_size):
            chunk = list(env_seeds[start : start + batch_size])
            results.extend(_run_chunk(actor, envs[: len(chunk)], chunk, on_step, on_episode_end))
    finally:
        for e in envs:
            e.close()
    return results


def _run_chunk(
    actor: Actor,
    envs: list,
    seeds: list[int],
    on_step: StepCallback | None,
    on_episode_end: EpisodeCallback | None,
) -> list[EpisodeResult]:
    n = len(envs)
    obs, infos = zip(*(e.reset(seed=s) for e, s in zip(envs, seeds, strict=True)), strict=True)
    obs = list(obs)
    actor.reset()  # clears the policy's observation/action queues

    active = np.ones(n, dtype=bool)
    max_cov = np.zeros(n)
    t_max = np.zeros(n, dtype=int)
    last_cov = np.zeros(n)
    success = np.zeros(n, dtype=bool)
    init_agent = [np.asarray(i["pos_agent"], dtype=float).tolist() for i in infos]
    init_block = [np.asarray(i["block_pose"], dtype=float).tolist() for i in infos]

    results: list[EpisodeResult | None] = [None] * n
    t = 0
    while active.any():
        actions = np.asarray(actor(obs))  # (n, 2); rows of finished envs are ignored
        for i in np.flatnonzero(active):
            new_obs, _, terminated, truncated, info = envs[i].step(actions[i])
            if on_step is not None:
                on_step(seeds[i], t, actions[i], new_obs, info)
            obs[i] = new_obs
            cov = float(info["coverage"])
            if cov > max_cov[i]:
                max_cov[i], t_max[i] = cov, t
            last_cov[i] = cov
            success[i] |= bool(info["is_success"])
            if terminated or truncated:
                active[i] = False
                results[i] = EpisodeResult(
                    env_seed=int(seeds[i]),
                    success=bool(success[i]),
                    max_coverage=float(max_cov[i]),
                    t_max_coverage=int(t_max[i]),
                    final_coverage=float(last_cov[i]),
                    episode_length=t + 1,
                    init_agent_pos=init_agent[i],
                    init_block_pose=init_block[i],
                )
                if on_episode_end is not None:
                    on_episode_end(results[i])
        t += 1

    return results


class LeRobotActor:
    """A LeRobot policy checkpoint behind the `Actor` interface.

    Optionally overrides the diffusion sampler (e.g. DDIM with 10 steps) for faster inference; the weights
    are unchanged, only the reverse-diffusion schedule at inference time differs.
    """

    def __init__(
        self,
        checkpoint: str | os.PathLike,
        device: str,
        noise_scheduler: str | None = None,
        inference_steps: int | None = None,
    ):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.configs import PushtEnvConfig
        from lerobot.policies import make_policy, make_pre_post_processors

        self.torch = torch
        checkpoint = str(checkpoint)
        cfg = PreTrainedConfig.from_pretrained(checkpoint)
        cfg.pretrained_path = checkpoint
        cfg.device = device
        if noise_scheduler is not None:
            cfg.noise_scheduler_type = noise_scheduler
        if inference_steps is not None:
            cfg.num_inference_steps = inference_steps
        self.policy = make_policy(cfg, env_cfg=PushtEnvConfig())
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": device}},
        )

    def reset(self) -> None:
        self.policy.reset()

    def __call__(self, raw_obs: Sequence[dict[str, Any]]) -> np.ndarray:
        from lerobot.envs.utils import prepare_canonical_observation
        from lerobot.sim.integrations.utils import canonical_observation

        obs = [canonical_observation(o) for o in raw_obs]
        # Stack per-env dicts: observation.image (B, 96, 96, 3) uint8, observation.state (B, 2) float32.
        batch = {k: np.stack([o[k] for o in obs]) for k in obs[0]}
        batch = prepare_canonical_observation(batch)  # image -> (B, 3, 96, 96) float in [0, 1]
        batch["task"] = [""] * len(obs)
        with self.torch.inference_mode():
            batch = self.pre(batch)  # normalise with the checkpoint's stats, move to device
            action = self.policy.select_action(batch)  # (B, 2) normalised; denoises every 8th call
            action = self.post(action)  # un-normalise to sim pixels
        return action.cpu().numpy()
