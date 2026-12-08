from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path


FRONTIER = Path(__file__).resolve().parents[1]
MODULE_PATH = FRONTIER.parents[0] / "shared" / "source_freeze" / "manifest.py"
SPEC = importlib.util.spec_from_file_location("track8_source_manifest", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
manifest_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(manifest_module)


def frozen_manifest() -> dict[str, object]:
    return json.loads((FRONTIER / "source_manifest.json").read_text(encoding="utf-8"))


def test_frozen_source_manifest_passes() -> None:
    manifest = frozen_manifest()
    assert manifest_module.validate_manifest(manifest) == []
    assert manifest_module.compute_specification_digest(manifest) == manifest["specification_digest"]


def test_source_mutation_invalidates_specification_digest() -> None:
    manifest = copy.deepcopy(frozen_manifest())
    manifest["constants"]["current_public_record_partial_rounds"] = 9
    errors = manifest_module.validate_manifest(manifest)
    assert any("specification_digest mismatch" in error for error in errors)


def test_invalid_artifact_hash_fails_closed() -> None:
    manifest = copy.deepcopy(frozen_manifest())
    manifest["source_artifacts"][0]["sha256"] = "not-a-digest"
    manifest["specification_digest"] = manifest_module.compute_specification_digest(manifest)
    errors = manifest_module.validate_manifest(manifest)
    assert any("invalid SHA-256" in error for error in errors)
