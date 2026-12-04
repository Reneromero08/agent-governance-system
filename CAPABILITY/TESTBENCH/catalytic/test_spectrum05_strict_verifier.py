"""SPECTRUM-05 strict Ed25519 bundle verification end-to-end test.

Migrated from the inline heredoc previously embedded in .github/workflows/contracts.yml.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

REPO_ROOT = Path(__file__).resolve().parents[3]


def _canonical(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def test_spectrum05_strict_verifier_accepts_signed_bundle() -> None:
    run_id = "pytest-spectrum05-strict-bundle"
    run_dir = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / run_id
    output_rel = "NAVIGATION/CORTEX/_generated/_tmp/pytest_spectrum05_output.txt"
    output_abs = REPO_ROOT / output_rel

    try:
        shutil.rmtree(run_dir, ignore_errors=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        output_abs.parent.mkdir(parents=True, exist_ok=True)
        output_bytes = b"ci-strict"
        output_abs.write_bytes(output_bytes)

        task_spec = {"task_id": run_id, "outputs": {"durable_paths": [output_rel]}}
        task_spec_bytes = json.dumps(task_spec, indent=2).encode("utf-8")
        (run_dir / "TASK_SPEC.json").write_bytes(task_spec_bytes)

        status = {"status": "success", "cmp01": "pass", "run_id": run_id}
        (run_dir / "STATUS.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

        output_hashes = {
            "validator_semver": "1.0.0",
            "validator_build_id": "ci",
            "hashes": {output_rel: "sha256:" + hashlib.sha256(output_bytes).hexdigest()},
        }
        (run_dir / "OUTPUT_HASHES.json").write_text(json.dumps(output_hashes, indent=2), encoding="utf-8")

        proof = {"restoration_result": {"verified": True, "condition": "RESTORED_IDENTICAL"}}
        (run_dir / "PROOF.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")

        private_key = ed25519.Ed25519PrivateKey.generate()
        public_key_bytes = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        validator_id = hashlib.sha256(public_key_bytes).hexdigest()
        identity = {
            "algorithm": "ed25519",
            "public_key": public_key_bytes.hex(),
            "validator_id": validator_id,
        }
        (run_dir / "VALIDATOR_IDENTITY.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")

        bundle_preimage = {
            "output_hashes": output_hashes["hashes"],
            "status": status,
            "task_spec_hash": hashlib.sha256(task_spec_bytes).hexdigest(),
        }
        bundle_root = hashlib.sha256(_canonical(bundle_preimage)).hexdigest()
        signed_payload = {
            "bundle_root": bundle_root,
            "decision": "ACCEPT",
            "validator_id": validator_id,
        }
        (run_dir / "SIGNED_PAYLOAD.json").write_text(json.dumps(signed_payload, indent=2), encoding="utf-8")

        sig_msg = b"CAT-DPT-SPECTRUM-04-v1:BUNDLE:" + _canonical(signed_payload)
        sig_obj = {
            "payload_type": "BUNDLE",
            "signature": private_key.sign(sig_msg).hex(),
            "validator_id": validator_id,
        }
        (run_dir / "SIGNATURE.json").write_text(json.dumps(sig_obj, indent=2), encoding="utf-8")

        res = subprocess.run(
            [
                sys.executable,
                "CAPABILITY/TOOLS/catalytic/catalytic_verifier.py",
                "--run-dir",
                str(run_dir),
                "--strict",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
        report = json.loads(res.stdout)
        assert report.get("ok") is True, report
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
        if output_abs.exists():
            output_abs.unlink()
