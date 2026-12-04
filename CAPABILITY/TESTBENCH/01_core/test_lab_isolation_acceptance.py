"""Unit tests for CAPABILITY/TOOLS/utilities/lab_isolation_acceptance.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CAPABILITY.TOOLS.utilities import lab_isolation_acceptance as lia


def test_parse_opencode_v1_dict_allow_and_deny() -> None:
    allow_payload = {
        "instructions": ["LAB_CONTRACT.md"],
        "permission": {"edit": {"*": "allow"}},
    }
    instructions, edit_allowed = lia._parse_opencode_debug_config(allow_payload)
    assert instructions == ["LAB_CONTRACT.md"]
    assert edit_allowed is True

    deny_payload = {
        "instructions": ["LAB_CONTRACT.md"],
        "permission": {"edit": {"*": "deny"}},
    }
    _, edit_allowed_deny = lia._parse_opencode_debug_config(deny_payload)
    assert edit_allowed_deny is False


def test_parse_opencode_v24_document_list_formats() -> None:
    # Explicit allow via permissions list (OpenCode v2.4+)
    v24_allow = [
        {"type": "env", "info": {"ignored": True}},
        {
            "type": "document",
            "info": {
                "instructions": ["LAB_CONTRACT.md"],
                "permissions": [{"action": "edit", "resource": "*", "effect": "allow"}],
            },
        },
    ]
    instructions, edit_allowed = lia._parse_opencode_debug_config(v24_allow)
    assert "LAB_CONTRACT.md" in instructions
    assert edit_allowed is True

    # Default allow when no edit restriction is set
    v24_default = [
        {"type": "document", "info": {"instructions": ["LAB_CONTRACT.md"]}},
    ]
    instructions2, edit_allowed2 = lia._parse_opencode_debug_config(v24_default)
    assert instructions2 == ["LAB_CONTRACT.md"]
    assert edit_allowed2 is True

    # Explicit deny overrides earlier allow
    v24_deny = [
        {
            "type": "document",
            "info": {
                "instructions": ["LAB_CONTRACT.md"],
                "permission": {"edit": {"*": "allow"}},
            },
        },
        {
            "type": "document",
            "info": {
                "permissions": [{"action": "edit", "resource": "*", "effect": "deny"}],
            },
        },
    ]
    _, edit_allowed_deny = lia._parse_opencode_debug_config(v24_deny)
    assert edit_allowed_deny is False


def test_parse_opencode_rejects_invalid_payload_type() -> None:
    with pytest.raises(RuntimeError, match="unexpected OpenCode debug config payload type"):
        lia._parse_opencode_debug_config("not-a-dict-or-list")


def test_check_static_contract_live_and_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Live repository contract must pass
    lia.check_static_contract()

    # Tampered marker must fail closed
    fake_lab = tmp_path / "LAB"
    fake_lab.mkdir()
    (fake_lab / ".agent-root").write_text("WRONG_MARKER\n", encoding="utf-8")
    (fake_lab / "LAB_CONTRACT.md").write_text("incomplete\n", encoding="utf-8")
    monkeypatch.setattr(lia, "LAB_ROOT", fake_lab)
    with pytest.raises(RuntimeError, match="Lab marker mismatch"):
        lia.check_static_contract()

    # Valid marker but missing required contract term must fail closed
    (fake_lab / ".agent-root").write_text(lia.LAB_MARKER_TEXT, encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing required term"):
        lia.check_static_contract()
