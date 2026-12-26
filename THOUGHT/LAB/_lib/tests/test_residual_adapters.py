import pytest
import torch
from torch import nn

from _lib.numerics.adapters import residual_adapters


class Packed(nn.Module):
    def __init__(self, tail):
        super().__init__()
        self.tail = tail

    def forward(self, x):
        return (x, *self.tail)


@pytest.mark.parametrize("tail", [(), (None,), (object(), object())])
def test_residual_preserves_tuple_and_auxiliaries(tail):
    layer = Packed(tail)
    state = torch.tensor([[1., 3.]], requires_grad=True)
    adapter = lambda hidden: hidden * 2
    with residual_adapters([(layer, adapter)]):
        out = layer(state)
        assert type(out) is tuple and len(out) == len(tail) + 1
        assert all(a is b for a, b in zip(out[1:], tail, strict=True))
        assert torch.equal(out[0], state + 0.1 * adapter(state))
        out[0].sum().backward()
        assert torch.equal(state.grad, torch.full_like(state, 1.2))
    assert layer(state)[0] is state


def test_existing_hooks_survive_body_and_partial_install_failures(monkeypatch):
    first, second = nn.Identity(), nn.Identity()
    existing = first.register_forward_hook(lambda m, i, out: out + 1)
    x = torch.tensor(2.)
    pairs = [(first, torch.ones_like), (second, torch.zeros_like)]
    def reject(fn):
        raise RuntimeError("install")
    try:
        with monkeypatch.context() as patch:
            patch.setattr(second, "register_forward_hook", reject)
            with pytest.raises(RuntimeError, match="install"), residual_adapters(pairs):
                pytest.fail("entered partial scope")
        assert first(x).item() == 3
        with pytest.raises(RuntimeError, match="body"), residual_adapters(pairs, scale=2):
            assert first(x).item() == 5 and second(x).item() == 2
            with pytest.raises(ValueError), residual_adapters(pairs):
                pytest.fail("stacked")
            raise RuntimeError("body")
        assert first(x).item() == 3
    finally:
        existing.remove()
    assert first(x) is x


@pytest.mark.parametrize("fn", [lambda x: x[:1], lambda x: x.double(),
                                lambda x: x.to("meta"), lambda x: (x,)])
def test_reject_broadcast_cast_device_and_wrapped_delta(fn):
    layer = nn.Identity()
    x = torch.tensor([1., 2.])
    with pytest.raises(ValueError, match="shape"), residual_adapters([(layer, fn)]):
        layer(x)
    assert layer(x) is x


def test_no_silent_invalid_hooks():
    layer = nn.Identity()
    pair = (layer, torch.ones_like)
    for pairs in [[], [pair, pair], [(layer, layer)], [(layer, None)]]:
        with pytest.raises(ValueError), residual_adapters(pairs):
            pytest.fail("invalid layer")
    for scale in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError), residual_adapters([pair], scale=scale):
            pytest.fail("invalid scale")
    with residual_adapters([pair]):
        for invalid in ((), {}, torch.tensor(1)):
            with pytest.raises(ValueError):
                layer(invalid)
