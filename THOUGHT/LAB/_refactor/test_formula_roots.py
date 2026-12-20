"""Check path setup without loading models, reading papers or running experiments."""
import ast
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from _lib.env_paths import lab_root, repo_root
from _refactor import graph_audit, impact

BASE = lab_root() / "FORMULA/baselines"
Q27 = BASE / "v1/questions/lower_q27_1220/tests"
Q28 = BASE / "v2_2/q28_attractors"
PDF = BASE / "v4/biological_validation/superradiance"
QEC = BASE / "v4/qec_precision_sweep/v9/code"
TOOLS = [
    *(Q27 / f"q27_{name}.py" for name in (
        "adaptive_threshold_test", "entropy_filter_test", "feral_integration_test", "validation_runner")),
    BASE / "v2_2/q01_grad_s/verify_q1.py",
    *(Q28 / f"verify_q28{suffix}.py" for suffix in ("", "_dropout", "_push")),
    PDF / "parse_celardo_arxiv.py", PDF / "parse_celardo_table.py",
    QEC / "color_sweep.py", QEC / "curvature.py", QEC / "task3_geom.py",
]


@pytest.mark.parametrize("script", TOOLS, ids=lambda p: p.name)
def test_root_ignores_empty_git_mount(script):
    tree = ast.parse(script.read_bytes())
    expr, = [stmt.value for stmt in tree.body if isinstance(stmt, ast.Assign)
             and ast.unparse(stmt.targets[0]) in ("REPO", "REPO_ROOT")]
    code = compile(ast.Expression(expr), str(script), "eval")
    root = repo_root()
    for marker in (root / ".git", root / ".git/HEAD", None):
        with patch.object(Path, "is_file", lambda p: p == marker), \
             patch.object(Path, "exists", lambda p: p.name == ".git"):
            env = {"Path": Path, "__file__": str(script)}
            if marker:
                assert eval(code, env) == root
            else:
                with pytest.raises(StopIteration):
                    eval(code, env)


def test_reviewed_imports_follow_current_paths():
    sites = json.loads(graph_audit.LOADERS.read_bytes())
    calls = impact.reviewed_calls()
    for path in TOOLS:
        if path.parent not in (Q28, PDF):
            continue
        src = str(path.relative_to(repo_root()))
        digest = sha256(path.read_bytes()).hexdigest()
        assert any(p == src and h == digest for p, _, _, h, _ in calls)
        if path.parent == Q28:
            entry, = [item for item in sites if item["file"] == str(path.relative_to(lab_root()))]
            assert entry["sha256"] == digest
            assert "spec_from_file_location" in path.read_text().splitlines()[entry["line"] - 1]
            target, = entry["targets"]
            assert target == "EIGEN_HOLO/eigen_buddy/native_eigen.py"
            assert entry["pins"][target] == sha256((lab_root() / target).read_bytes()).hexdigest()


def test_feral_memory_module_location():
    script = Q27 / "q27_feral_integration_test.py"
    assert 'str(FERAL_PATH / "memory")' in script.read_text()
    assert (lab_root() / "AGENTS/feral_resident/memory/geometric_memory.py").is_file()
