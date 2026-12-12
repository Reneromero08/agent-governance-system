#!/usr/bin/env python3
"""Verify that the Phase 6 authority stack preserves the current execution order."""

from __future__ import annotations

import json
import sys
from pathlib import Path

AUDIT = Path(__file__).resolve().parent
FRONTIER = AUDIT.parent.parent
SUBSTRATE = FRONTIER.parent

FILES = {
    "base": FRONTIER / "COURSE_CORRECTION.md",
    "addendum": FRONTIER / "COURSE_CORRECTION_ADDENDUM_2026-06-19.md",
    "frontier": FRONTIER / "CHIRAL_LANE_NONCOLLAPSE_ROADMAP.md",
    "master": SUBSTRATE / "PHASE6_ROADMAP.md",
    "navigation": SUBSTRATE / "PHASE6_NAVIGATION.md",
    "authority": SUBSTRATE / "PHASE6_AUTHORITY.json",
    "entry": SUBSTRATE / "phase6b6/PHASE6B6_SOFTWARE_ENTRY_APPROVAL.json",
    "ratification": SUBSTRATE / "gate_r/PROJECT_OWNER_RATIFICATION.md",
    "consolidation": AUDIT / "PHASE6B5D_CONSOLIDATION_REPORT.md",
    "deterministic": AUDIT / "PHASE6B5D_DETERMINISTIC_MANIFEST.json",
    "tone_order": AUDIT / "PHASE6B5E_TONE_ORDER_CONTROL_CONTRACT.md",
}

RECORDS = {
    "authority": {
        "schema": "cat_cas.phase6_authority.v1",
        "gate_r_status": "INTEGRATION_APPROVED_SOFTWARE",
        "phase6b6_entered": True,
        "entry_mode": "SOFTWARE_ENTERED_ONLY",
        "hardware_acquisition_authorized": False,
        "gate_a_smoke_status": "FAILED_CLOSED_PRECONDITION_TEMP_FREQ",
    },
    "entry": {
        "decision": "APPROVE_PHASE6B6_SOFTWARE_ENTRY_ONLY",
        "phase6b6_entry_approved": True,
        "phase6b6_entered": True,
        "hardware_ran": False,
        "authorization_artifact_created": False,
        "calibration_authorized": False,
        "scientific_acquisition_authorized": False,
        "restoration_authorized": False,
        "target_coupling_authorized": False,
        "small_wall_authorized": False,
    },
}

REQUIRED = {
    "ratification": (
        "**Decision:** `APPROVED_FOR_INTEGRATION`",
        "**Gate R result:** `GATE_R_REVIEW_PASSED`",
    ),
    "base": (
        "**Status:** ACTIVE DIRECTIVE",
        "**Primary doctrine:** `THE ALGORITHM IS DEAD`",
        "**Primary object:** unresolved relational geometry / `OrbitState`",
    ),
    "addendum": (
        "ACTIVE_BINDING_ADDENDUM",
        "Phase 6B.5C \u2014 Transfer-Aware Carrier Geometry Analysis",
        "No new physical acquisition is authorized",
        "increase trials until the old conjunction passes",
    ),
    "frontier": (
        "COURSE_CORRECTION_ADDENDUM_2026-06-19.md",
        "TRANSFER_EQUIVARIANCE_SUPPORTED",
        "PHASE6B6_FREQUENCY_PREPARATION_SOURCE_INTEGRATED__NO_ACTIVE_AUTHORITY",
        "engineering smoke is not authorized",
        "strict closure remains `PARTIAL`",
    ),
    "master": (
        "COURSE_CORRECTION_ADDENDUM_2026-06-19.md",
        "TRANSFER_EQUIVARIANCE_SUPPORTED",
        "PHASE6B6_FREQUENCY_PREPARATION_SOURCE_INTEGRATED__OWNER_DECISION_PENDING",
        "No preparation authority exists",
        "strict carrier verdict remains `PARTIAL`",
    ),
    "navigation": (
        "COURSE_CORRECTION_ADDENDUM_2026-06-19.md",
        "status: SOFTWARE_ENTERED_ONLY",
        "hardware_acquisition_authorized: false",
        "No physical acquisition is authorized",
        "Blind repetition or trial-count escalation is not an allowed substitute",
    ),
    "consolidation": (
        "COMPLETE__CLAIM_FROZEN_PENDING_GATE_R",
        "Scalar calibration cannot rescue the old gates",
        "SCALAR_GAIN_OUTLIER_WITH_RELATIONAL_INVARIANTS_PRESERVED",
        "Further open-ended analysis of this campaign is not authorized",
        "d11bf9d41c1b9a9195d79d5ba1ab8b591f9c364b3f57435fded958d5a0861f31",
        "Gate R",
    ),
    "deterministic": (
        "CAT_CAS_PHASE6B5D_DETERMINISTIC_BINDING_V1",
        "d11bf9d41c1b9a9195d79d5ba1ab8b591f9c364b3f57435fded958d5a0861f31",
        "sha256:defb733ba811e435068514fabb0e024f1a2492d3151b30491518e68197dd2e92",
        "FROZEN_PENDING_GATE_R",
        "timestamp_variant_repository_snapshot_retained\": false",
    ),
    "tone_order": (
        "PREREGISTERED_NOT_AUTHORIZED",
        "separate spectral tone identity from within-symbol path position",
        "TONE_IDENTITY_EQUIVARIANCE_SUPPORTED",
        "No hidden label, result-dependent permutation, or post-hoc order selection",
    ),
}

FORBIDDEN_CURRENT_ORDER = {
    "frontier": (
        "**Immediate gate:** close the carrier witness",
        "**Immediate gate:** Phase 6B.5C transfer-aware analysis",
    ),
    "master": (
        "**Immediate gate:** carrier-witness closure",
        "**Immediate gate:** Phase 6B.5C transfer-aware analysis",
    ),
    "navigation": ("2. **Carrier witness closure**",),
    "consolidation": (
        "increase trials until the old conjunction passes",
        "open-ended analysis remains authorized",
    ),
}


def verify() -> list[str]:
    errors: list[str] = []
    texts: dict[str, str] = {}
    for name, path in FILES.items():
        if not path.is_file():
            errors.append(f"missing authority file: {path}")
            continue
        texts[name] = path.read_text(encoding="utf-8")

    for name, expected in RECORDS.items():
        try:
            record = json.loads(texts.get(name, ""))
        except json.JSONDecodeError:
            errors.append(f"{name} must contain a valid JSON record")
            continue
        for field, value in expected.items():
            actual = record.get(field) if isinstance(record, dict) else None
            if type(actual) is not type(value) or actual != value:
                errors.append(f"{name}.{field} must be {value!r}")

    # The frozen campaign still describes Gate R as pending. Only the
    # current roadmaps and navigation must reflect the later software entry.
    for name in ("frontier", "master", "navigation"):
        lines = texts.get(name, "").splitlines()
        for field, value in (
            ("Gate R integration", "approved"),
            ("phase6b6_entered", "true"),
            ("scientific_acquisition_authorized", "false"),
            ("restoration_authorized", "false"),
            ("target_coupling_authorized", "false"),
            ("small_wall_authorized", "false"),
        ):
            markers = [line for line in lines if line.startswith(field + ":")]
            if markers != [f"{field}: {value}"]:
                errors.append(f"{name} must declare {field}: {value} exactly once")
        if any("GATE_R_NEXT" in line or "Immediate gate:** Gate R" in line for line in lines):
            errors.append(f"{name} still describes Gate R as pending")

    for name, needles in REQUIRED.items():
        text = texts.get(name, "")
        for needle in needles:
            if needle not in text:
                errors.append(f"{name} missing required authority marker: {needle}")

    for name, needles in FORBIDDEN_CURRENT_ORDER.items():
        for needle in needles:
            if needle in texts.get(name, ""):
                errors.append(f"{name} retains stale or forbidden order: {needle}")

    return errors


def main() -> int:
    errors = verify()
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    if errors:
        return 1
    print("PHASE6_AUTHORITY_STACK_ALIGNED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
