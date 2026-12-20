"""Exercise root expressions alone. No hardware, authority or experiment imports."""
import ast
from pathlib import Path
from unittest.mock import patch

import pytest

from _refactor import phase6_paths as review

GATE = review.lab_root() / review.GATE
TOOLS = (
    GATE.parent / "verify_acquisition_authority_candidate.py",
    GATE / "verify_gate_a_plan_bindings.py",
    GATE / "verify_gate_a_smoke_candidate.py",
    GATE / "adapter/build_gate_a_execution_bundle.py",
    GATE / "frequency_preparation/build_gate_a_frequency_preparation_bundle.py",
)


def lookup(path):
    tree = ast.parse(path.read_bytes())
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "repo_root":
            body.append(node)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in ("REPO", "REPO_ROOT"):
            body.append(node)
        if isinstance(node, ast.For) and ast.unparse(node.iter) == "REPO_ROOT.parents":
            body.append(node)
    scope = {"Path": Path, "__file__": str(path), "HERE": path.parent}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    if "repo_root" in scope:
        return scope["repo_root"]()
    return scope.get("REPO", scope.get("REPO_ROOT"))


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("marker", [".git", ".git/HEAD"])
def test_skip_empty_lab_mount(tool, marker):
    root = review.repo_root()
    with patch.object(Path, "is_file", lambda path: path == root / marker), \
         patch.object(Path, "exists", lambda path: path.name == ".git"):
        assert lookup(tool) == root


def test_frozen_adapter_and_three_changed_sources():
    checked = list(review.audit())
    assert len(checked) == 26
    assert (Path("phase6b6/acquisition/gate_a/adapter/gate_a_hardware_adapter.py"), "exact") in checked
    assert {p.name for p, state in checked if state == "historical-only"} == {
        "gate_a_worker.c", "gate_a_engineering_smoke_runtime.c", "gate_a_engineering_smoke_runtime.h"}


def test_reject_missing_or_unreviewed_identity():
    with pytest.raises(ValueError, match="Invalid source"):
        review.check_entry(dict(source_repository_path=review.PREFIX + "../outside", git_blob_sha1="HEAD"))
    with patch.object(review, "MANIFESTS", {next(iter(review.MANIFESTS)): "0" * 64}):
        with pytest.raises(ValueError, match="Unreviewed"):
            list(review.audit())
