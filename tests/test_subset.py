import json

import pytest

from dengine.data.subset import MANIFEST, build_subset


def test_build_subset_reuses_up_to_date_manifest(tmp_path):
    # An existing, matching manifest means no rebuild (and no LeRobot dataset access).
    root = tmp_path / "ds"
    root.mkdir()
    m = {"source": "lerobot/pusht", "repo_id": "local/x", "episodes": [1, 5, 9], "n_frames": 321}
    (root / MANIFEST).write_text(json.dumps(m))
    info = build_subset("lerobot/pusht", [9, 1, 5], root, "local/x")
    assert info.episodes == (1, 5, 9) and info.n_frames == 321


def test_duplicate_ids_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        build_subset("lerobot/pusht", [1, 1, 2], tmp_path / "ds", "local/x")


@pytest.mark.slow
def test_build_real_subset(tmp_path):
    info = build_subset("lerobot/pusht", [3, 8, 15], tmp_path / "ds", "local/pusht_test")
    assert info.episodes == (3, 8, 15)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/pusht_test", root=tmp_path / "ds")
    assert ds.meta.total_episodes == 3 and ds.meta.total_frames == info.n_frames
