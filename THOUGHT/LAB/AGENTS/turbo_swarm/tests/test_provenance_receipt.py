"""
Canonical receipt bridge tests.

Covers:
- ProvenanceLedger.emit_canonical_receipt() emits a valid
  thought.catalytic_receipt.v1 receipt with parent hash chaining.
- feral_resident Receipt.to_canonical_thought_receipt() round-trips through
  THOUGHT/LAB/_lib/receipt.py, including the R3 pure_catalytic rejection.

Run with:
  PYTHONDONTWRITEBYTECODE=1 python3 -m pytest \
      AGENTS/turbo_swarm/tests/test_provenance_receipt.py -v
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWARM_PATH = HERE.parent                      # AGENTS/turbo_swarm
LAB_ROOT = SWARM_PATH.parents[1]              # THOUGHT/LAB
FERAL_PATH = LAB_ROOT / "AGENTS" / "feral_resident"

if str(SWARM_PATH) not in sys.path:
    sys.path.insert(0, str(SWARM_PATH))
if str(FERAL_PATH) not in sys.path:
    sys.path.insert(0, str(FERAL_PATH))

from provenance_ledger import ProvenanceLedger  # noqa: E402
from agency.catalytic_closure import (  # noqa: E402
    Receipt,
    verify_canonical_thought_receipt,
)


def _load_receipt_lib():
    """Load THOUGHT/LAB/_lib/receipt.py by path under a private module name."""
    mod_name = "lab_receipt_under_test"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = LAB_ROOT / "_lib" / "receipt.py"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# =============================================================================
# turbo_swarm: ProvenanceLedger.emit_canonical_receipt
# =============================================================================

def test_ledger_emits_valid_canonical_receipt(tmp_path):
    db_path = tmp_path / "provenance.db"
    ledger = ProvenanceLedger(db_path=db_path)
    try:
        ledger.log_run("run-1", "agent-7", "build the death star")
        ledger.log_task("task-a", "run-1", "procure crystals")
        ledger.log_task("task-b", "run-1", "align dish")
        ledger.update_task_result("task-a", "crystals obtained")
        ledger.update_task_result("task-b", "dish aligned")

        receipt = ledger.emit_canonical_receipt("run-1")
        lib = _load_receipt_lib()

        assert lib.verify_receipt(receipt) == []
        assert receipt["schema"] == "thought.catalytic_receipt.v1"
        assert receipt["layer"] == "conversation_bundle"
        assert receipt["operation"] == "swarm_run"
        assert receipt["metadata"]["producer"] == "turbo_swarm"
        assert receipt["metadata"]["run_id"] == "run-1"
        assert receipt["metadata"]["agent_id"] == "agent-7"
        assert receipt["metadata"]["task_count"] == 2
        assert receipt["parent_receipt_hash"] == ""
        assert receipt["pre_sha256"] == _sha("build the death star")

        # Parent-hash chaining stays intact on a follow-up receipt.
        parent = receipt["receipt_hash"]
        child = ledger.emit_canonical_receipt("run-1", parent_receipt_hash=parent)
        assert child["parent_receipt_hash"] == parent
        assert lib.verify_receipt(child) == []
    finally:
        ledger.close()


def test_ledger_receipt_falls_back_to_prompt_hash_without_completed_tasks(tmp_path):
    db_path = tmp_path / "provenance_no_tasks.db"
    ledger = ProvenanceLedger(db_path=db_path)
    try:
        ledger.log_run("run-empty", "agent-9", "no work yet")
        receipt = ledger.emit_canonical_receipt("run-empty")
        lib = _load_receipt_lib()

        assert lib.verify_receipt(receipt) == []
        assert receipt["pre_sha256"] == receipt["post_sha256"]
        assert receipt["pure_catalytic"] is False
        assert lib.verify_receipt(
            ledger.emit_canonical_receipt("run-empty", pure_catalytic=True)
        ) == []
    finally:
        ledger.close()


# =============================================================================
# feral_resident: Receipt.to_canonical_thought_receipt
# =============================================================================

def test_feral_receipt_canonical_roundtrip():
    lib = _load_receipt_lib()
    before = _sha("before-state")
    after = _sha("after-state")

    local = Receipt(
        operation="append_turn",
        timestamp="2026-01-01T00:00:00+00:00",
        receipt_hash="deadbeefdeadbeef",
    )

    canonical = local.to_canonical_thought_receipt(before, after)
    assert lib.verify_receipt(canonical) == []
    assert verify_canonical_thought_receipt(canonical) == []
    assert canonical["schema"] == "thought.catalytic_receipt.v1"
    assert canonical["layer"] == "conversation_bundle"
    assert canonical["operation"] == "append_turn"
    assert canonical["metadata"]["producer"] == "feral_resident"
    assert canonical["metadata"]["local_receipt_hash"] == "deadbeefdeadbeef"
    assert canonical["metadata"]["timestamp"] == "2026-01-01T00:00:00+00:00"
    assert canonical["restored"] is False

    # Restoration case: pure_catalytic is valid when pre == post.
    restored = local.to_canonical_thought_receipt(before, before, pure_catalytic=True)
    assert lib.verify_receipt(restored) == []
    assert restored["restored"] is True

    # R3 rejection: pure_catalytic claim with pre != post.
    bad = local.to_canonical_thought_receipt(before, after, pure_catalytic=True)
    errors = lib.verify_receipt(bad)
    assert any(err.startswith("R3:") for err in errors)
    assert verify_canonical_thought_receipt(bad) == errors
