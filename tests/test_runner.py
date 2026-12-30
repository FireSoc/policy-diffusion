"""Runner bookkeeping on a scripted fake env (no simulator, no policy)."""

import numpy as np
import pytest

from dengine.rollout.runner import run_episodes


class FakeEnv:
    """Coverage follows a per-seed script; terminates when coverage > 0.95, truncates at the end."""

    SCRIPTS = {
        0: [0.1, 0.5, 0.97],  # success at t=2
        1: [0.2, 0.8, 0.6, 0.4],  # peak at t=1, then pushed away; truncated at t=3
        2: [0.3, 0.3],  # short truncation
    }

    def reset(self, seed):
        self.seed, self.t = seed, 0
        return {"pixels": seed, "agent_pos": np.zeros(2)}, {
            "pos_agent": [seed, 0.0],
            "block_pose": [1.0, 2.0, 0.5],
        }

    def step(self, action):
        cov = self.SCRIPTS[self.seed][self.t]
        self.t += 1
        ok = cov > 0.95
        trunc = self.t == len(self.SCRIPTS[self.seed]) and not ok
        info = {"coverage": cov, "is_success": ok, "block_pose": [0, 0, 0], "pos_agent": [0, 0]}
        # "t" tags the obs with the step that produced it, so tests can check which obs a hook saw.
        obs = {"pixels": self.seed, "agent_pos": np.zeros(2), "t": self.t - 1}
        return obs, cov, ok, trunc, info

    def close(self):
        pass


class CountingActor:
    def __init__(self):
        self.calls, self.resets, self.batch_sizes = 0, 0, []

    def reset(self):
        self.resets += 1

    def __call__(self, raw_obs):
        self.calls += 1
        self.batch_sizes.append(len(raw_obs))
        return np.zeros((len(raw_obs), 2))


@pytest.mark.parametrize("batch_size", [1, 2, 3, 8])
def test_episode_bookkeeping_independent_of_batching(batch_size):
    actor = CountingActor()
    res = run_episodes(actor, [0, 1, 2], batch_size=batch_size, make_env=FakeEnv)
    assert [r.env_seed for r in res] == [0, 1, 2]
    r0, r1, r2 = res
    assert r0.success and r0.episode_length == 3 and r0.t_max_coverage == 2 and r0.max_coverage == 0.97
    assert not r1.success and r1.episode_length == 4 and r1.t_max_coverage == 1
    assert r1.max_coverage == 0.8 and r1.final_coverage == 0.4
    assert not r2.success and r2.episode_length == 2 and r2.t_max_coverage == 0
    assert r0.init_agent_pos == [0.0, 0.0] and r2.init_block_pose == [1.0, 2.0, 0.5]
    assert actor.resets == -(-3 // batch_size)  # one policy reset per chunk


def test_on_step_called_only_for_active_envs():
    seen = []
    run_episodes(
        CountingActor(),
        [0, 2],
        batch_size=2,
        make_env=FakeEnv,
        on_step=lambda seed, t, a, obs, info: seen.append((seed, t)),
    )
    assert seen == [(0, 0), (2, 0), (0, 1), (2, 1), (0, 2)]


def test_on_step_sees_the_obs_returned_by_that_step():
    seen = []
    run_episodes(
        CountingActor(),
        [1],
        batch_size=1,
        make_env=FakeEnv,
        on_step=lambda seed, t, a, obs, info: seen.append((t, obs["t"], info["coverage"])),
    )
    assert seen == [(0, 0, 0.2), (1, 1, 0.8), (2, 2, 0.6), (3, 3, 0.4)]


def test_on_episode_end_fires_when_each_env_finishes():
    events = []
    res = run_episodes(
        CountingActor(),
        [0, 1, 2],
        batch_size=3,
        make_env=FakeEnv,
        on_step=lambda seed, t, a, obs, info: events.append(("step", seed, t)),
        on_episode_end=lambda r: events.append(("end", r.env_seed, r.episode_length)),
    )
    ends = [e for e in events if e[0] == "end"]
    assert ends == [("end", 2, 2), ("end", 0, 3), ("end", 1, 4)]  # finishing order, not seed order
    # Each episode's end comes right after its last step, before any later step of the batch.
    assert events.index(("end", 2, 2)) == events.index(("step", 2, 1)) + 1
    assert [r.env_seed for r in res] == [0, 1, 2]
