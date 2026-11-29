import catalog_lens
from catalog_lens.config import load_config
from catalog_lens.utils import get_device, set_seed


def test_import():
    assert catalog_lens.__version__


def test_config_loads():
    cfg = load_config()
    assert cfg["dataset"] == "ashraq/fashion-product-images-small"
    assert cfg["target"] == "usage"
    assert abs(sum(cfg["split"].values()) - 1.0) < 1e-9
    assert cfg["paths"]["results"].is_absolute()


def test_utils():
    set_seed(42)
    assert get_device().type in {"cuda", "mps", "cpu"}
