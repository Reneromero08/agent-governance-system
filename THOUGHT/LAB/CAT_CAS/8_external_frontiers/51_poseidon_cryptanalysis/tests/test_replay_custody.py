from __future__ import annotations

import json
from pathlib import Path
import sys


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from evidence_paths import artifact_output_path  # noqa: E402
from replay_exp51 import (  # noqa: E402
    SPECIFICATION_DIGEST,
    payload_digest,
    validate_artifact,
)


def test_artifact_output_override_is_filename_scoped(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("EXP51_ARTIFACT_ROOT", str(tmp_path))
    assert artifact_output_path("example_run") == tmp_path / "example_run.json"


def test_payload_digest_excludes_its_own_field() -> None:
    payload = {"value": 7, "artifact_digest": "ignored"}
    first = payload_digest(payload, "artifact_digest")
    payload["artifact_digest"] = first
    assert payload_digest(payload, "artifact_digest") == first


def test_validate_artifact_binds_clean_exact_head(tmp_path: Path) -> None:
    commit = "a" * 40
    payload = {
        "schema_version": "test",
        "specification_digest": SPECIFICATION_DIGEST,
        "repository": {
            "commit": commit,
            "branch": "test",
            "working_tree_clean_before_artifact": True,
        },
        "result_class": "TEST_RESULT",
        "claim_ceiling": "TEST_ONLY",
    }
    payload["artifact_digest"] = payload_digest(payload, "artifact_digest")
    path = tmp_path / "artifact.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    record = validate_artifact(path, commit)
    assert record["artifact_digest"] == payload["artifact_digest"]
    assert record["result_class"] == "TEST_RESULT"
