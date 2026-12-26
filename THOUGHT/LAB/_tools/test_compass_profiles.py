"""Check exact bodies, policy constants and immutable profile inputs."""
import ast

import pytest

from _tools import compass_profiles as profiles
from _tools.lab_drift import git
from _tools.lab_inventory import functions


def test_only_confirmed_profiles_resolve_and_collisions_are_errors():
    files = {name: pin for name, (pin, _) in profiles.EXAMPLES.items()}
    head = git("rev-parse", "HEAD").decode().strip()
    routes = profiles.merged(head, files, {})
    assert len(routes) == sum(len(wanted) for _, wanted in profiles.EXAMPLES.values())
    with pytest.raises(ValueError, match="Duplicate"):
        profiles.merged(head, files, routes)
    with pytest.raises(ValueError, match="changed"):
        profiles.routes(head, {})


def test_guest_profiles_require_both_reviewed_patterns():
    def identity(instruction, symbol):
        tree = ast.parse(f"BANNED_INSN_RE = {instruction!r}\nSHM_SYM_RE = {symbol!r}\n"
                         "def count(x): return BANNED_INSN_RE.search(x), SHM_SYM_RE.findall(x)")
        row, = functions("x", tree, {"x": "test"}, numeric=False)
        return row["signature"]
    assert len({identity("a", "b"), identity("a", "c"), identity("d", "b")}) == 3


def test_figure_recommendation_preserves_color_and_weight_order():
    from _tools.adapter_links import for_driver

    example = profiles.INSTRUMENTS + "one_digit/plot290.py"
    assert (profiles.PANELS, "InstrumentFigure.txt (bold then color)") in for_driver(example)
    assert (profiles.FIGURES, "Figure.rect") in for_driver(profiles.INSTRUMENTS + "anonymous_angles/plot.py")
