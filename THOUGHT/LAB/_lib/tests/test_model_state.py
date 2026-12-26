from copy import deepcopy

import pytest
import torch

from _lib.numerics.model_state import Difference, differences, require_same_state


def fixture():
    module = torch.nn.Module()
    module.parameters12 = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(1)) for _ in range(12)])
    module.register_buffer("cayley_q", torch.eye(3).T)
    module.register_buffer("cache", torch.zeros(65537), persistent=False)
    module.register_buffer("scalar", torch.tensor(float("nan")))
    module.register_buffer("empty", torch.empty(0))
    return module


def test_unchanged_trainable_weights_do_not_clear_buffer_or_late_state_changes():
    x = fixture()
    y = deepcopy(x)
    require_same_state(x, y)
    y.cayley_q[1, 0] = 1
    assert all(torch.equal(p, q) for p, q in zip(x.parameters(), y.parameters(), strict=True))
    assert differences(x, y) == (Difference("cayley_q", "buffer bytes", 3),)
    y.cache[-1] = -0.0
    with torch.no_grad():
        y.parameters12[11].fill_(0)
    assert differences(x, y) == (Difference("cache", "buffer bytes", 65536),
                                 Difference("cayley_q", "buffer bytes", 3),
                                 Difference("parameters12.11", "parameter bytes", 0))
    with pytest.raises(ValueError, match="parameters12.11"):
        require_same_state(x, y)


def test_metadata_names_and_tied_parameters():
    x = fixture()
    y = deepcopy(x)
    y.parameters12[0] = y.parameters12[1]
    y.cayley_q = y.cayley_q.double()
    y.register_buffer("cache", y.cache)
    y.register_buffer("new", torch.tensor(1))
    y.empty = None
    y.scalar = y.scalar[None]
    assert {d.reason for d in differences(x, y)} == {
        "tied name", "dtype", "persistence", "added", "missing", "shape"}


def test_unsupported_state_fails_closed():
    for layer in (torch.nn.Module(), torch.nn.Linear(2, 1, device="meta")):
        with pytest.raises(ValueError):
            require_same_state(layer, layer)


def test_graph_finds_state_operations_without_claiming_equivalence():
    import ast
    from _tools.lab_inventory import model_state
    rows = list(model_state("m.py", ast.parse("""
model.register_buffer('q', x)
model.register_buffer('b', b)
other.named_parameters()
model.state_dict()
"""), {}))
    assert [r["name"] for r in rows] == ["register_buffer", "named_parameters", "state_dict"]
    assert all(r["target"] == "_lib/numerics/model_state.py" for r in rows)
