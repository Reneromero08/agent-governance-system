"""Distribution review is bound to exact evidence, never a directory."""
from pathlib import Path

import pytest

from CAPABILITY.PRIMITIVES.protected_inventory import ProtectedInventory, get_default_inventory
from CAPABILITY.PRIMITIVES.protected_scanner import ProtectedScanner

ROOT = Path(__file__).resolve().parents[3]
PROOF = Path("NAVIGATION/PROOFS/COMPRESSION")
REVIEWED = [PROOF / name for name in (
    "COMPRESSION_PROOF_DATA.json", "COMPRESSION_PROOF_DATA_V2.json",
    "L3_L4_PROOF_DATA.json", "LLM_BENCHMARK_RESULTS.json", "SCL_PROOF_RECEIPT.json",
)] + [Path("NAVIGATION/CORTEX/network/cassettes.json")]


def test_public_inventory_is_auditable():
    inventory = get_default_inventory()
    restored = ProtectedInventory.from_json(inventory.to_json())
    assert restored.hash() == inventory.hash()
    assert {Path(k) for p in restored.patterns for k in p.reviewed_public} == set(REVIEWED)
    result = ProtectedScanner(restored, ROOT).scan_file_list(REVIEWED, context="public")
    assert result.verdict == "PASS"
    assert len(result.matches) == 6
    for match in result.matches:
        assert match.sha256 and match.distribution_policy == "plaintext_allowed"
        assert restored.requires_sealing(match.path)
        assert not restored.requires_sealing(match.path, sha256=match.sha256)
        assert restored.requires_sealing(match.path, sha256="0" * 64)


@pytest.mark.parametrize("path", REVIEWED)
def test_one_extra_byte_requires_review(tmp_path, path):
    scanner = ProtectedScanner(repo_root=tmp_path)
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    data = (ROOT / path).read_bytes()
    target.write_bytes(data)
    assert scanner.scan_directory(context="public").verdict == "PASS"
    target.write_bytes(data + b" ")
    for result in (scanner.scan_file_list([path], context="public"),
                   scanner.scan_directory(context="public")):
        assert result.verdict == "FAIL"
        assert len(result.violations) == 1


def test_unreviewed_artifacts_stay_protected(tmp_path):
    paths = [PROOF / "copy.json", Path("NAVIGATION/CORTEX/_generated/elo_scores.db"),
             Path("NAVIGATION/CORTEX/_generated/vectors.db")]
    for path in paths:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / REVIEWED[0]).read_bytes())
    result = ProtectedScanner(repo_root=tmp_path).scan_file_list(paths, context="public")
    assert result.verdict == "FAIL"
    assert len(result.violations) == len(paths)
