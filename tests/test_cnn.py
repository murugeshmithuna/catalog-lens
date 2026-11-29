import numpy as np
import torch

from catalog_lens.models.finetune_cnn import build_model, class_weights


def test_forward_shape():
    m = build_model("resnet18", 5, pretrained=False).eval()
    with torch.no_grad():
        out = m(torch.randn(4, 3, 128, 128))
    assert out.shape == (4, 5)


def test_class_weights():
    y = np.array([0] * 90 + [1] * 9 + [2] * 1)
    w = class_weights(y, 3)
    assert torch.isclose(w.sum(), torch.tensor(3.0))
    assert w[2] > w[1] > w[0]
    assert torch.isclose(w[2] / w[0], torch.tensor(90.0))


def test_class_weight_power():
    y = np.array([0] * 100 + [1] * 1)
    assert torch.isclose(class_weights(y, 2, power=0.5)[1] / class_weights(y, 2, power=0.5)[0], torch.tensor(10.0))
    assert torch.allclose(class_weights(y, 2, power=0.0), torch.ones(2))
