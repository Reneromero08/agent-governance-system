from pathlib import Path
import json
import sys
from typing import Any, Dict

import pytest
from jsonschema import Draft7Validator

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

SCHEMAS_DIR = REPO_ROOT / "LAW" / "SCHEMAS"
FIXTURES_VALID = REPO_ROOT / "LAW" / "CONTRACTS" / "fixtures" / "catalytic" / "phase0" / "valid"
FIXTURES_INVALID = REPO_ROOT / "LAW" / "CONTRACTS" / "fixtures" / "catalytic" / "phase0" / "invalid"


def _load_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.fixture
def validators() -> Dict[str, Draft7Validator]:
    def get_v(name: str) -> Draft7Validator:
        p = SCHEMAS_DIR / f"{name}.schema.json"
        assert p.exists(), f"Required schema missing: {p}"
        schema = _load_json(p)
        Draft7Validator.check_schema(schema)
        return Draft7Validator(schema)

    return {
        "jobspec": get_v("jobspec"),
        "ledger": get_v("ledger"),
        "proof": get_v("proof"),
        "swarm": get_v("swarm"),
        "validation_error": get_v("validation_error"),
    }


def choose_validator(doc: Dict[str, Any], vals: Dict[str, Draft7Validator]) -> Draft7Validator:
    if "job_id" in doc and "task_type" in doc:
        return vals["jobspec"]
    if "valid" in doc and "errors" in doc and "warnings" in doc:
        return vals["validation_error"]
    if "RUN_INFO" in doc and "PRE_MANIFEST" in doc and "POST_MANIFEST" in doc:
        return vals["ledger"]
    if "proof_version" in doc and "restoration_result" in doc:
        return vals["proof"]
    if "swarm_version" in doc and "swarm_id" in doc:
        return vals["swarm"]
    pytest.fail(f"Fixture does not match any known schema: {list(doc.keys())}")


def test_all_law_schemas_are_valid_draft7() -> None:
    """Every JSON schema under LAW/SCHEMAS/ must parse and pass Draft-7 meta-validation."""
    assert SCHEMAS_DIR.exists(), f"Schemas directory missing: {SCHEMAS_DIR}"
    schema_files = sorted(SCHEMAS_DIR.glob("*.schema.json"))
    assert schema_files, f"No *.schema.json files found in {SCHEMAS_DIR}"
    for schema_path in schema_files:
        schema = _load_json(schema_path)
        Draft7Validator.check_schema(schema)


def test_valid_fixtures(validators: Dict[str, Draft7Validator]) -> None:
    assert FIXTURES_VALID.exists(), f"Valid fixtures dir missing: {FIXTURES_VALID}"
    files = sorted(FIXTURES_VALID.glob("*.json"))
    assert files, f"No valid fixtures found in {FIXTURES_VALID}"
    for p in files:
        doc = _load_json(p)
        v = choose_validator(doc, validators)
        errors = list(v.iter_errors(doc))
        if errors:
            pytest.fail(f"Valid fixture {p.name} failed: {errors[0].message}")


def test_invalid_fixtures(validators: Dict[str, Draft7Validator]) -> None:
    assert FIXTURES_INVALID.exists(), f"Invalid fixtures dir missing: {FIXTURES_INVALID}"
    files = sorted(FIXTURES_INVALID.glob("*.json"))
    assert files, f"No invalid fixtures found in {FIXTURES_INVALID}"
    for p in files:
        doc = _load_json(p)
        v = choose_validator(doc, validators)
        errors = list(v.iter_errors(doc))
        if not errors:
            pytest.fail(f"Invalid fixture {p.name} unexpectedly passed")
