"""Check the hosted fixture prerequisites even when the local host supplies them."""
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
SKILL = ROOT / "CAPABILITY/SKILLS/agents/formalgen-verify"
EXPECTED = SKILL / "fixtures/basic/expected.json"


def test_contract_workflow_provisions_formalgen_before_fixtures():
    workflow = yaml.safe_load((ROOT / ".github/workflows/contracts.yml").read_text())
    steps = workflow["jobs"]["verify"]["steps"]
    fixtures = next(s for s in steps if "python LAW/CONTRACTS/runner.py" in s.get("run", ""))
    setup = steps[:steps.index(fixtures)]
    deps = next(s for s in setup if s.get("name") == "Install base dependencies")
    lean = next(s for s in setup if s.get("name") == "Install pinned Lean for FormalGen")
    assert deps["if"] == lean["if"] == fixtures["if"] == "steps.scope.outputs.route != 'LAB_PAYLOAD'"
    installs = [line for line in deps["run"].splitlines() if "pip install" in line]
    assert installs and all("-r requirements.txt" in line for line in installs)
    assert re.search(r"(?im)^scipy>=\d", (ROOT / "requirements.txt").read_text())
    pin = (ROOT / "THOUGHT/LAB/CAT_CAS/_lib/lean/lean-toolchain").read_text().strip()
    assert pin == "leanprover/lean4:v" + lean["env"]["LEAN_VERSION"]
    assert re.fullmatch(r"[0-9a-f]{64}", lean["env"]["LEAN_SHA256"])
    script = lean["run"]
    assert script.index("sha256sum --check") < script.index("tar --zstd")
    assert 'echo "THOUGHT_LEAN_BIN=$lean" >> "$GITHUB_ENV"' in script
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_missing_kernel_fails_even_with_local_lean(tmp_path):
    env = dict(os.environ, THOUGHT_LEAN_BIN=str(tmp_path / "absent-lean"))
    proc = subprocess.run(
        [sys.executable, "THOUGHT/LAB/FORMALGEN/cli.py", "certify", "cat_cas_xor_tape", "--json"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode != 0
    result = json.loads(proc.stdout)
    assert result["passed"] is False
    assert result["lean"]["status"] == "audited_no_lean_binary"


@pytest.mark.parametrize("kernel, passed, code", [
    (True, True, 0), (False, True, 1), (None, True, 1), (1, True, 1), (True, False, 1),
])
def test_wrapper_success_requires_kernel_evidence(tmp_path, kernel, passed, code):
    validate = runpy.run_path(str(SKILL / "validate.py"))["main"]
    actual = json.loads(EXPECTED.read_text())
    assert actual["action"] == "certify" and actual["passed"] is True
    actual["result"] = {"passed": passed}
    if kernel is not None:
        actual["result"]["lean_kernel_verified"] = kernel
    output = tmp_path / "actual.json"
    output.write_text(json.dumps(actual))
    assert validate(output, EXPECTED) == code
