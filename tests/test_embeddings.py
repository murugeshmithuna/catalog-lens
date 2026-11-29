"""CLIP embedding tests. Loads the model (downloads ~600MB once); skipped in CI via -m 'not slow'."""
import numpy as np
import pytest
from PIL import Image

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def clip():
    from catalog_lens.embeddings import clip_embed
    return clip_embed


def test_image_shape_norm_determinism(clip):
    imgs = [Image.new("RGB", (60, 80), c) for c in ["red", "blue", "white"]]
    a, b = clip.embed_images(imgs), clip.embed_images(imgs)
    assert a.shape == (3, 512)
    assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-4)
    assert np.allclose(a, b, atol=1e-5)


def test_text_shape_norm_determinism(clip):
    t = ["Nike Men Black Running Shoes", "Women Red Kurta"]
    a, b = clip.embed_texts(t), clip.embed_texts(t)
    assert a.shape == (2, 512)
    assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-4)
    assert np.allclose(a, b, atol=1e-5)
