import pytest
import torch

from data.download_data import CLASSES
from src.models.classifier import WasteClassifier
from src.train import js_loss


@pytest.mark.parametrize("architecture", ["mobilenet_v3_small", "resnet18"])
def test_model_forward(architecture):
    torch.set_num_threads(1)
    model = WasteClassifier(architecture, pretrained=False)
    logits = model(torch.zeros(2, 3, 128, 128))
    assert logits.shape == (2, len(CLASSES))
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert model.head.weight.grad is not None


def test_consistency_is_symmetric_and_zero_for_equal_distributions():
    a = torch.tensor([[2., 0., -1.]])
    b = torch.tensor([[0., 2., -1.]])
    assert js_loss(a, a).abs() < 1e-6
    assert js_loss(a, b) > 0
    assert torch.allclose(js_loss(a, b), js_loss(b, a))
