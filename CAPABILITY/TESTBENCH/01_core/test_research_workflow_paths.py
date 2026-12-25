"""Validate the checkout-relative paths used by the research workflows."""

import re
import shlex
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / ".github/workflows"


@pytest.mark.parametrize("name", [
    "cat-cas-constraint-relational-trace", "cat-cas-jacobian-holonomy-bridge",
    "cat-cas-wall-record", "phase6-legacy-regression",
])
def test_research_workflow_paths(name):
    data = yaml.load((WORKFLOWS / f"{name}.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    for event in data["on"].values():
        for pattern in (event or {}).get("paths", []):
            target = ROOT / pattern.removesuffix("/**")
            assert target.exists(), (name, pattern)
    frontier = data.get("env", {}).get("FRONTIER_ROOT", "")
    for job in data["jobs"].values():
        default = job.get("defaults", {}).get("run", {}).get("working-directory", ".")
        for step in job["steps"]:
            if "run" not in step:
                continue
            directory = ROOT / step.get("working-directory", default)
            assert directory.is_dir(), (name, directory)
            script = step["run"].replace("$FRONTIER_ROOT", frontier)
            script = script.replace("$GITHUB_WORKSPACE", str(ROOT))
            for line in script.splitlines():
                for token in shlex.split(line):
                    item = token.partition("::")[0]
                    if item.startswith("THOUGHT/LAB/") or item.endswith((".py", "requirements.txt")):
                        if "*" in item:
                            assert list(directory.glob(item)), (directory, item)
                        else:
                            assert (directory / item).exists(), (directory, item)


@pytest.mark.parametrize("dependency", ["requirements.txt", "THOUGHT/LAB/_lib/env_paths.py"])
def test_phase6_shared_input_alone_triggers_workflow(dependency):
    workflow = WORKFLOWS / "phase6-legacy-regression.yml"
    events = yaml.load(workflow.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)["on"]
    # These inputs live outside the watched experiment directories.
    assert "main" in events["pull_request"]["branches"]
    assert dependency in events["pull_request"]["paths"]


def test_qualification_subject_is_pinned_to_the_recorded_tree():
    path = "THOUGHT/LAB/CAT_CAS/active/small_wall_phase6/phase6b6/qualification"
    schema = yaml.safe_load((ROOT / path / "schemas/trusted_snapshot_binding.schema.json").read_text())
    workflow = (WORKFLOWS / "phase6-legacy-regression.yml").read_text()
    for field in ("commit", "tree"):
        pin = schema["properties"][f"snapshot_subject_{field}"]["const"]
        assert re.fullmatch("[0-9a-f]{40}", pin)
        assert pin in workflow


def test_workflows_running_critic_install_critic_dependencies():
    """Every workflow invoking critic.py must provision jsonschema and pyyaml."""
    for workflow_path in sorted(WORKFLOWS.glob("*.yml")):
        data = yaml.load(workflow_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        for job_name, job in (data.get("jobs") or {}).items():
            steps = job.get("steps") or []
            runs_critic = any(
                "CAPABILITY/TOOLS/governance/critic.py" in (step.get("run") or "")
                for step in steps
            )
            if not runs_critic:
                continue
            dep_blob = []
            for step in steps:
                script = step.get("run") or ""
                if "pip install" not in script:
                    continue
                dep_blob.append(script.lower())
                for req_match in re.findall(r"-r\s+([^\s]+)", script):
                    req_file = ROOT / req_match
                    if req_file.is_file():
                        dep_blob.append(req_file.read_text(encoding="utf-8").lower())
            combined = "\n".join(dep_blob)
            assert "jsonschema" in combined, f"{workflow_path.name}:{job_name} runs critic.py without jsonschema"
            assert "pyyaml" in combined, f"{workflow_path.name}:{job_name} runs critic.py without pyyaml"
