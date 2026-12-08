import numpy as np
import pytest
from synthetic_rollouts import MeanRGBEmbedder, make_experiment

from dengine.analysis.embed import cache_path, embed_frames, load_embeddings, model_tag
from dengine.analysis.fo_ingest import rollout_frame_table
from dengine.config import AnalysisConfig


@pytest.fixture
def frames(tmp_path):
    make_experiment(tmp_path)
    return rollout_frame_table(tmp_path)


def test_second_run_is_a_cache_hit_with_identical_arrays(tmp_path, frames):
    cache = cache_path(tmp_path, AnalysisConfig(), "rollouts")
    stub = MeanRGBEmbedder()
    keys1, emb1, n1 = embed_frames(frames, tmp_path, cache, stub, batch_size=4)
    assert n1 == len(frames) == stub.n_images
    assert emb1.shape == (len(frames), 3) and emb1.dtype == np.float32
    assert keys1.tolist() == frames["frame_key"].tolist()

    keys2, emb2, n2 = embed_frames(frames, tmp_path, cache, stub, batch_size=4)
    assert n2 == 0 and stub.n_images == len(frames)  # model not called again
    np.testing.assert_array_equal(emb1, emb2)
    assert keys1.tolist() == keys2.tolist()


def test_changed_or_new_frames_are_reembedded_and_deleted_ones_dropped(tmp_path, frames):
    from PIL import Image

    cache = tmp_path / "cache.npz"
    embed_frames(frames, tmp_path, cache, MeanRGBEmbedder())

    changed = frames["filepath"].iloc[0]
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(changed)
    stub = MeanRGBEmbedder()
    _, emb, n = embed_frames(frames, tmp_path, cache, stub)
    assert n == 1 and np.allclose(emb[0], 0.0)  # only the edited frame went through the model

    gone = tmp_path / frames["frame_key"].iloc[-1]
    gone.unlink()
    embed_frames(frames.iloc[:-1], tmp_path, cache, stub)
    keys, _ = load_embeddings(cache)
    assert frames["frame_key"].iloc[-1] not in set(keys)


def test_load_embeddings_by_key(tmp_path, frames):
    cache = tmp_path / "cache.npz"
    keys, emb, _ = embed_frames(frames, tmp_path, cache, MeanRGBEmbedder())
    all_keys, all_emb = load_embeddings(cache)
    assert all_keys.tolist() == sorted(keys.tolist())  # whole cache comes back sorted by key
    want = [keys[3], keys[0]]
    got_keys, got = load_embeddings(cache, want)
    assert got_keys.tolist() == want
    np.testing.assert_array_equal(got, emb[[3, 0]])
    with pytest.raises(KeyError):
        load_embeddings(cache, ["frames/nope/0000.png"])


def test_model_tag_separates_variants():
    a = model_tag(AnalysisConfig())
    b = model_tag(AnalysisConfig(clip_model="ViT-L-14", clip_pretrained="laion2b_s32b_b82k"))
    assert a == "open_clip__ViT-B-32__openai" and a != b


@pytest.mark.slow
def test_real_clip_embedder(tmp_path, frames):
    from dengine.analysis.embed import ZooClipEmbedder

    embedder = ZooClipEmbedder(AnalysisConfig())
    _, emb, _ = embed_frames(frames.iloc[:3], tmp_path, tmp_path / "c.npz", embedder)
    assert emb.shape == (3, 512) and np.isfinite(emb).all()
    _, emb2, _ = embed_frames(frames.iloc[:3], tmp_path, tmp_path / "c2.npz", embedder)
    np.testing.assert_allclose(emb, emb2, atol=1e-5)  # same device, same inputs -> same output
