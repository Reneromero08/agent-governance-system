#!/usr/bin/env python3
"""Canonical source-manifest validation for Track 8.

The digest excludes the ``specification_digest`` field itself and hashes canonical
UTF-8 JSON with sorted keys and compact separators.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_FIELDS = (
    "schema_version",
    "frontier_id",
    "official_title",
    "retrieved_at",
    "rules_version",
    "official_urls",
    "software_repository",
    "software_commit",
    "software_license",
    "constants",
    "adjudication",
    "prize_snapshot",
    "deadline_snapshot",
    "eligibility",
    "publication_requirement",
    "compute_restrictions",
    "known_ambiguities",
    "source_artifacts",
    "specification_digest",
)


class ManifestError(ValueError):
    """Raised when a source manifest is malformed or stale."""


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read source manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ManifestError("source manifest root must be an object")
    return value


def canonical_payload(manifest: dict[str, Any]) -> bytes:
    payload = {key: value for key, value in manifest.items() if key != "specification_digest"}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_specification_digest(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_payload(manifest)).hexdigest()


def validate_manifest(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for field in REQUIRED_FIELDS:
        if field not in manifest or manifest[field] in (None, "", [], {}):
            errors.append(f"missing required field: {field}")

    commit = str(manifest.get("software_commit", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        errors.append("software_commit must be a 40-character lowercase Git SHA")

    sources = manifest.get("source_artifacts", [])
    if not isinstance(sources, list) or not sources:
        errors.append("source_artifacts must be a non-empty list")
    else:
        roles: set[str] = set()
        for index, artifact in enumerate(sources):
            if not isinstance(artifact, dict):
                errors.append(f"source_artifacts[{index}] must be an object")
                continue
            role = str(artifact.get("role", ""))
            sha256 = str(artifact.get("sha256", ""))
            url = str(artifact.get("url", ""))
            if not role:
                errors.append(f"source_artifacts[{index}] missing role")
            elif role in roles:
                errors.append(f"duplicate source artifact role: {role}")
            roles.add(role)
            if not url.startswith("https://"):
                errors.append(f"source_artifacts[{index}] URL must use HTTPS")
            if not SHA256_RE.fullmatch(sha256):
                errors.append(f"source_artifacts[{index}] has invalid SHA-256")

    expected = compute_specification_digest(manifest)
    observed = str(manifest.get("specification_digest", ""))
    if observed != expected:
        errors.append(f"specification_digest mismatch: expected {expected}, observed {observed}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--print-digest", action="store_true")
    args = parser.parse_args()

    try:
        manifest = load_manifest(args.manifest)
    except ManifestError as exc:
        print(f"SOURCE_MANIFEST_FAIL\n- {exc}")
        return 1

    digest = compute_specification_digest(manifest)
    if args.print_digest:
        print(digest)
        return 0

    errors = validate_manifest(manifest)
    if errors:
        print("SOURCE_MANIFEST_FAIL")
        for error in errors:
            print(f"- {error}")
        return 1

    print(f"SOURCE_MANIFEST_PASS {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
