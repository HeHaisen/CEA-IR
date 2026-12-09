import pytest
import torch

from cea_ir.inference import restore
from cea_ir.models import CEAIR
from cea_ir.models.adapter import CrossAttentionHyperAdapter
from cea_ir.objectives import reconstruction_loss


@pytest.mark.parametrize("scale", ["small", "base"])
def test_forward_and_padding(scale):
    model = CEAIR(scale)
    image = torch.rand(1, 3, 13, 19)
    with pytest.raises(ValueError, match="divisible"):
        model(image)
    result = restore(model, image)
    assert result.shape == image.shape
    assert (result >= 0).all() and (result <= 1).all()
    assert sum(isinstance(m, CrossAttentionHyperAdapter) for m in model.modules()) == 5


def test_factorized_qk_matches_dense_update_and_preserves_gradients():
    torch.manual_seed(7)
    adapter = CrossAttentionHyperAdapter(32)
    torch.nn.init.normal_(adapter.direction.weight)
    features = torch.randn(2, 32, 8, 8, requires_grad=True)
    normalized = torch.randn_like(features, requires_grad=True)
    ta, tb = adapter.probe(features).chunk(2, 1)
    a, b = adapter.basis(ta), adapter.direction(tb)
    a = a / (a.norm(dim=-1, keepdim=True) + 1e-6)
    b = b / (b.norm(dim=-1, keepdim=True) + 1e-6)
    dense = torch.bmm(a.transpose(1, 2), b)
    expected = (normalized.flatten(2).transpose(1, 2) @ dense).transpose(1, 2).reshape(2, 64, 8, 8) / 8
    output = adapter(features, normalized)
    torch.testing.assert_close(output, expected)
    output.square().mean().backward()
    assert features.grad is None
    for grad in (normalized.grad, adapter.probe.queries.grad):
        assert grad.isfinite().all() and grad.abs().sum() > 0


def test_objective():
    x = torch.rand(1, 3, 16, 16, requires_grad=True)
    target = torch.rand_like(x)
    assert reconstruction_loss(target, target, 0.1).item() == 0
    reconstruction_loss(x, target, 0.1).backward()
    assert x.grad.isfinite().all()
