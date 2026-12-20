"""Check D07 offline readers without invoking the output writer."""
import json
import math
from pathlib import Path
import runpy

import pytest

LAB = Path(__file__).resolve().parents[1]
D07 = LAB / "CAT_CAS/dormant_gold/d07_pmu_carrier_tomography"
PAIR = D07 / "official/family10h_holonomy_integration_v1/i2b_pair_design.py"
AUDIT = D07 / "orbit_coupling/orbitstate_gain_covariant_audit/gain_covariant_adjudication.py"


@pytest.mark.parametrize("script,lookup", [(PAIR, "find_repo_root"), (AUDIT, "repo_root_from_here")])
@pytest.mark.parametrize("linked", [False, True])
def test_skip_empty_git_marker(tmp_path, script, lookup, linked):
    root = tmp_path.resolve()
    shadow = root / "THOUGHT/LAB"
    (shadow / ".git").mkdir(parents=True)
    (shadow / "THOUGHT").mkdir()
    if linked:
        (root / ".git").write_text("gitdir: ../metadata\n")
    else:
        (root / ".git").mkdir()
        (root / ".git/HEAD").write_text("ref: refs/heads/main\n")
    find = runpy.run_path(str(script))[lookup]
    find.__globals__["__file__"] = str(shadow / script.name)
    assert find() == root


def test_offline_replay_matches_retained_evidence():
    audit = runpy.run_path(str(AUDIT))
    root = audit["repo_root_from_here"]()
    assert root == LAB.parents[1]
    result = audit["build_result"](root)
    assert Path(result["evidence_root"]) == D07 / "orbit_coupling/runs/orbitstate_independent_v2_1"
    expected = json.loads((AUDIT.parent / "GAIN_COVARIANT_ADJUDICATION.json").read_bytes())
    saved_test = json.loads((AUDIT.parent / "GAIN_COVARIANT_SELF_TEST.json").read_bytes())
    assert saved_test["passed"] and audit["build_self_test"](result) == saved_test

    # Validate both original digests before comparing machine-dependent fields.
    for record in (result, expected):
        assert record.pop("gain_covariant_adjudication_sha256") == audit["digest"](record)
        record.pop("evidence_root")
    def vector(record):
        return record["gain_covariant_geometry"]["replicate_1"]["vectors"]["Z_d"]

    for field in ("orthogonal_residual", "relative_vector_residual"):
        value = vector(result).pop(field)
        reference = vector(expected).pop(field)
        assert abs(value - reference) <= 4 * math.ulp(reference)
    assert result == expected
