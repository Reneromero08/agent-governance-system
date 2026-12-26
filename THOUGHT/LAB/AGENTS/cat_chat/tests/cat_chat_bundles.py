"""Synthetic CAT_CHAT bundles. Keep these independent of the production verifier."""
from hashlib import sha256
import json
from pathlib import Path


def create_minimal_bundle(bundle_dir):
    """One READ_SECTION operation with the original unnumbered test content."""
    return _bundle(bundle_dir, "test_run", 1, indexed=False)


def create_indexed_bundle(bundle_dir, run_id="test_run", num_steps=3):
    """Numbered content and alternating operations used for receipt-index propagation."""
    return _bundle(bundle_dir, run_id, num_steps, indexed=True)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _bundle(bundle_dir, run_id, num_steps, *, indexed):
    root = Path(bundle_dir)
    (root / "artifacts").mkdir(parents=True, exist_ok=True)
    steps, artifacts = [], []
    for n in range(1, num_steps + 1):
        section = f"test_section_{n}" if indexed else "test_section"
        steps.append({
            "step_id": f"step_{n:03d}", "ordinal": n,
            "op": "READ_SYMBOL" if indexed and n % 2 else "READ_SECTION",
            "refs": {"section_id": section}, "constraints": {"slice": None},
            "expected_outputs": {},
        })
        key = f"test_artifact_{n:03d}"
        content = (f"Test content for artifact {n}\n" if indexed else "Test content for artifact\n").encode()
        relative = f"artifacts/{key}.txt"
        (root / relative).write_bytes(content)
        artifacts.append({
            "artifact_id": key, "kind": "SECTION_SLICE", "ref": section,
            "slice": None, "path": relative, "sha256": sha256(content).hexdigest(),
            "bytes": len(content),
        })
    # The plan includes JSON spaces. The bundle ID uses compact JSON with
    # both digest fields empty. Keep the final newline in the artifact list.
    plan = json.dumps({"run_id": run_id, "steps": steps}, sort_keys=True).encode()
    manifest = {
        "bundle_version": "5.0.0", "bundle_id": "", "run_id": run_id,
        "job_id": "test_job", "message_id": "test_msg", "plan_hash": sha256(plan).hexdigest(),
        "steps": steps, "inputs": {"symbols": [], "files": [], "slices": []},
        "artifacts": artifacts, "hashes": {"root_hash": ""}, "provenance": {},
    }
    manifest["bundle_id"] = sha256(_canonical(manifest)).hexdigest()
    hashes = [f"{item['artifact_id']}:{item['sha256']}" for item in artifacts]
    manifest["hashes"]["root_hash"] = sha256(("\n".join(hashes) + "\n").encode()).hexdigest()
    (root / "bundle.json").write_bytes(_canonical(manifest))
    return root
