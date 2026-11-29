import pytest

from dengine.config import SeedsConfig, config_from_dict
from dengine.splits import env_seed_lists, load_split, make_split, save_split, split_episodes


def test_split_is_deterministic_and_partitions():
    a = split_episodes(206, 50, seed=0)
    b = split_episodes(206, 50, seed=0)
    assert a == b
    init, pool = a
    assert len(init) == 50 and len(pool) == 156
    assert set(init).isdisjoint(pool)
    assert set(init) | set(pool) == set(range(206))


def test_different_seed_gives_different_split():
    assert split_episodes(206, 50, seed=0) != split_episodes(206, 50, seed=1)


@pytest.mark.parametrize("n_init", [0, 206, -1])
def test_invalid_n_init(n_init):
    with pytest.raises(ValueError):
        split_episodes(206, n_init, seed=0)


def test_default_seed_blocks_disjoint():
    ev, sel, dev = env_seed_lists(SeedsConfig())
    assert len(ev) == 300 and len(sel) == 200 and len(dev) == 200
    assert set(ev).isdisjoint(sel) and set(ev).isdisjoint(dev) and set(sel).isdisjoint(dev)


def test_overlapping_seed_ranges_raise():
    with pytest.raises(ValueError, match="overlap"):
        env_seed_lists(SeedsConfig(eval_start=0, eval_n=10, selection_start=5, selection_n=10))
    with pytest.raises(ValueError, match="overlap"):
        env_seed_lists(SeedsConfig(selection_start=0, selection_n=10, dev_start=9, dev_n=10))


def test_split_roundtrip(tmp_path):
    split = make_split(config_from_dict({}), 206)
    save_split(split, tmp_path / "split.json")
    assert load_split(tmp_path / "split.json") == split
