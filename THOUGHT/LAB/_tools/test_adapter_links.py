import ast

import pytest

from _tools import adapter_links as registry
from _tools.lab_drift import git
from _tools.lab_inventory import LAB, functions
from hashlib import sha256


def test_pinned_examples_resolve_exactly_once_and_fail_closed_on_drift():
    files = {p: sha256((LAB / p).read_bytes()).hexdigest() for p in registry.EXAMPLES}
    head = git("rev-parse", "HEAD").decode().strip()
    routes = registry.signatures(head, files)
    assert len(routes) == sum(len(r[1]) for r in registry.EXAMPLES.values())
    with pytest.raises(ValueError, match="changed"):
        registry.signatures(head, {})


def test_routes_compare_full_body_not_name():
    files = {"x.py": "h", "adapter.py": "j"}
    def parse(name, value):
        return ast.parse(f"def {name}(v): return f(v) + {value}")
    fn, = functions("x.py", parse("old", 1), files, numeric=False)
    routes = {fn["signature"]: ("adapter.py", "new", "x.py")}
    rows = list(registry.links([("x.py", parse("old", 2)), ("x.py", parse("renamed", 1))], files, routes))
    assert [(r["name"], r["reuse"]) for r in rows] == [("renamed", "new")]
