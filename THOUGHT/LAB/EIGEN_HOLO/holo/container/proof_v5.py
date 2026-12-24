"""proof_v5.py - Phase 8 Pillar 4: Ed25519 Asymmetric Signing & Proof-Carrying .holo Envelopes.

Turns any `.holo` v5 (HFS5) drive into a self-verifying, tamper-evident scientific artifact:
  - Asymmetric Ed25519 signing of `(target_generation, target_super_root_sha256,
    proof_bundle_sha256, signer_id)` using `cryptography`.
  - First-class `proof_bundle` slot sealing Lean 4.37.1 / FormalGen axiom-audit receipts,
    negative-control results, and deterministic replay commands directly inside the Merkle tree.
  - Fail-closed verification (`HoloIntegrityError`, `rc=-12`) on wrong public key, tampered
    signature, post-signature weight/page mutation, forbidden Lean axioms, or failed controls.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .holo_v5 import HoloDriveV5
from .records_v5 import HoloIntegrityError
from .spec_v5 import HFS5_TAMPER_DETECTED, canonical_json_bytes, sha256_hex

PROOF_SLOT_GROUP = "__hfs5_proof__"
SIG_SLOT_GROUP = "__hfs5_sig__"


def _import_ed25519():
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Ed25519 proof signing requires 'cryptography' (installed in repo .venv-linux)"
        ) from exc
    return Ed25519PrivateKey, Ed25519PublicKey, serialization, InvalidSignature


def generate_ed25519_keypair() -> Tuple[bytes, bytes]:
    """Generate a fresh Ed25519 (private_pem, public_pem) keypair."""
    Ed25519PrivateKey, _Ed25519PublicKey, serialization, _Inv = _import_ed25519()
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = pub.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv_pem, pub_pem


def attach_proof_bundle(
    drv: HoloDriveV5,
    proof_id: str,
    claim: str,
    lean_receipt: Optional[Dict[str, Any]] = None,
    negative_controls: Optional[Sequence[Dict[str, Any]]] = None,
    replay_command: str = "",
    extra_artifacts: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Attach a Merkle-sealed FormalGen/Lean + negative-control proof bundle into `drv`."""
    controls_list = [dict(c) for c in (negative_controls or [])]
    controls_all_passed = all(bool(c.get("passed", False)) for c in controls_list) if controls_list else True

    lean_clean: Optional[Dict[str, Any]] = None
    forbidden_axioms: List[str] = []
    if lean_receipt is not None:
        lean_clean = dict(lean_receipt)
        forbidden_axioms = [str(x) for x in lean_clean.get("forbidden_axioms", [])]

    core = {
        "schema": "hfs5.proof_bundle.v1",
        "proof_id": str(proof_id),
        "claim": str(claim),
        "replay_command": str(replay_command),
        "lean_receipt": lean_clean,
        "forbidden_axioms": forbidden_axioms,
        "negative_controls": controls_list,
        "controls_all_passed": bool(controls_all_passed),
        "extra_artifacts": {str(k): str(v) for k, v in sorted((extra_artifacts or {}).items())},
    }
    bundle_bytes = canonical_json_bytes(core)
    bundle_sha = sha256_hex(bundle_bytes)
    full = dict(core)
    full["proof_bundle_sha256"] = bundle_sha
    drv.put_slot(PROOF_SLOT_GROUP, "bundle_json", canonical_json_bytes(full), compress=True)
    return full


def _signing_payload_bytes(
    signer_id: str,
    target_generation: int,
    target_super_root_sha256: str,
    proof_bundle_sha256: str,
    note: str,
) -> bytes:
    return canonical_json_bytes({
        "schema": "hfs5.ed25519_sig_payload.v1",
        "signer_id": str(signer_id),
        "target_generation": int(target_generation),
        "target_super_root_sha256": str(target_super_root_sha256),
        "proof_bundle_sha256": str(proof_bundle_sha256),
        "note": str(note),
    })


def sign_holo_drive(
    holo_path: Path,
    private_key_pem: bytes,
    signer_id: str,
    note: str = "",
) -> Dict[str, Any]:
    """Sign the current committed generation of `holo_path` with Ed25519 and append a signature commit."""
    Ed25519PrivateKey, _Ed25519PublicKey, serialization, _Inv = _import_ed25519()
    priv = serialization.load_pem_private_key(private_key_pem, password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        raise ValueError("private_key_pem must be an Ed25519 private key")

    p = Path(holo_path).resolve()
    drv, info = HoloDriveV5.mount(p, full_audit=True)
    try:
        target_gen = int(info["generation"])
        target_sr = str(info["super_root_sha256"])
        pb_raw = drv.get_slot(PROOF_SLOT_GROUP, "bundle_json")
        pb_sha = ""
        if pb_raw is not None:
            pb = json.loads(pb_raw.decode("ascii"))
            pb_sha = str(pb.get("proof_bundle_sha256", ""))

        payload = _signing_payload_bytes(signer_id, target_gen, target_sr, pb_sha, note)
        sig_bytes = priv.sign(payload)
        pub_pem = priv.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        sig_envelope = {
            "schema": "hfs5.ed25519_signature.v1",
            "signer_id": str(signer_id),
            "target_generation": target_gen,
            "target_super_root_sha256": target_sr,
            "proof_bundle_sha256": pb_sha,
            "note": str(note),
            "public_key_sha256": sha256_hex(pub_pem),
            "signature_b64": base64.b64encode(sig_bytes).decode("ascii"),
        }
        drv.put_slot(SIG_SLOT_GROUP, "ed25519_sig", canonical_json_bytes(sig_envelope), compress=True)
        cinfo = drv.commit(note=f"ed25519 sign gen {target_gen} by {signer_id}")
        return {
            "ok": True,
            "path": str(p),
            "signer_id": str(signer_id),
            "signed_target_generation": target_gen,
            "signed_target_super_root_sha256": target_sr,
            "signature_commit_generation": int(cinfo["generation"]),
            "signature_commit_super_root_sha256": cinfo["super_root_sha256"],
            "proof_bundle_sha256": pb_sha,
            "public_key_sha256": sig_envelope["public_key_sha256"],
        }
    finally:
        drv.close()


def verify_holo_proof_and_signature(
    holo_path: Path,
    public_key_pem: bytes,
    require_zero_forbidden_axioms: bool = True,
    require_controls_passed: bool = True,
) -> Dict[str, Any]:
    """Fail-closed cryptographic verification of an Ed25519 signature + sealed proof bundle."""
    _Ed25519PrivateKey, Ed25519PublicKey, serialization, InvalidSignature = _import_ed25519()
    pub = serialization.load_pem_public_key(public_key_pem)
    if not isinstance(pub, Ed25519PublicKey):
        raise ValueError("public_key_pem must be an Ed25519 public key")

    p = Path(holo_path).resolve()
    drv, head_info = HoloDriveV5.mount(p, full_audit=True)
    try:
        sig_raw = drv.get_slot(SIG_SLOT_GROUP, "ed25519_sig")
        if sig_raw is None:
            raise HoloIntegrityError("Drive contains no Ed25519 signature envelope", rc=HFS5_TAMPER_DETECTED)
        env = json.loads(sig_raw.decode("ascii"))
        target_gen = int(env["target_generation"])
        target_sr = str(env["target_super_root_sha256"])
        pb_sha_signed = str(env.get("proof_bundle_sha256", ""))
        signer_id = str(env["signer_id"])
        note = str(env.get("note", ""))

        # 1. Fail closed if drive was modified AFTER the signature commit!
        if int(head_info["generation"]) != target_gen + 1:
            raise HoloIntegrityError(
                f"Unsigned post-signature commits detected: head_gen={head_info['generation']} "
                f"expected={target_gen + 1}",
                rc=HFS5_TAMPER_DETECTED,
            )
        if drv.parent_commit_id != target_sr:
            raise HoloIntegrityError(
                "Parent super_root_sha256 does not match signed target_super_root_sha256",
                rc=HFS5_TAMPER_DETECTED,
            )

        # 2. Verify Ed25519 cryptographic signature
        payload = _signing_payload_bytes(signer_id, target_gen, target_sr, pb_sha_signed, note)
        try:
            sig_bytes = base64.b64decode(env["signature_b64"].encode("ascii"), validate=True)
            pub.verify(sig_bytes, payload)
        except (InvalidSignature, ValueError) as exc:
            raise HoloIntegrityError("Ed25519 signature verification failed", rc=HFS5_TAMPER_DETECTED) from exc

        # 3. Verify that HEAD has no content changes outside the signature slot vs signed target gen
        head_tensors = {k: v.block_ref.sha256 for k, v in drv.tensors.items()}
        head_pages = [(pg.page_id, pg.text_ref.sha256) for pg in drv.pages]
        head_geos = {k: v.block_ref.sha256 for k, v in drv.geometries.items()}
    finally:
        drv.close()

    # 4. Checkout exact signed target generation and verify super-root + content parity + proof bundle
    drv_t, tgt_info = HoloDriveV5.mount(p, full_audit=True, generation=target_gen)
    try:
        if tgt_info["super_root_sha256"] != target_sr:
            raise HoloIntegrityError(
                "Checked-out target generation super_root mismatch", rc=HFS5_TAMPER_DETECTED
            )
        tgt_tensors = {k: v.block_ref.sha256 for k, v in drv_t.tensors.items()}
        tgt_pages = [(pg.page_id, pg.text_ref.sha256) for pg in drv_t.pages]
        tgt_geos = {k: v.block_ref.sha256 for k, v in drv_t.geometries.items()}
        if head_tensors != tgt_tensors or head_pages != tgt_pages or head_geos != tgt_geos:
            raise HoloIntegrityError(
                "Content mutated inside signature commit relative to signed target generation",
                rc=HFS5_TAMPER_DETECTED,
            )

        proof_summary: Optional[Dict[str, Any]] = None
        pb_raw = drv_t.get_slot(PROOF_SLOT_GROUP, "bundle_json")
        if pb_raw is not None:
            pb = json.loads(pb_raw.decode("ascii"))
            core = {
                k: pb[k]
                for k in (
                    "schema",
                    "proof_id",
                    "claim",
                    "replay_command",
                    "lean_receipt",
                    "forbidden_axioms",
                    "negative_controls",
                    "controls_all_passed",
                    "extra_artifacts",
                )
            }
            recomputed = sha256_hex(canonical_json_bytes(core))
            if recomputed != pb.get("proof_bundle_sha256") or recomputed != pb_sha_signed:
                raise HoloIntegrityError(
                    "Proof bundle SHA-256 does not match signed digest", rc=HFS5_TAMPER_DETECTED
                )
            if require_zero_forbidden_axioms and len(pb.get("forbidden_axioms", [])) > 0:
                raise HoloIntegrityError(
                    f"Proof bundle contains forbidden axioms: {pb['forbidden_axioms']}",
                    rc=HFS5_TAMPER_DETECTED,
                )
            if require_controls_passed and not bool(pb.get("controls_all_passed", False)):
                raise HoloIntegrityError(
                    "Proof bundle negative controls did not all pass", rc=HFS5_TAMPER_DETECTED
                )
            proof_summary = {
                "proof_id": pb["proof_id"],
                "claim": pb["claim"],
                "proof_bundle_sha256": recomputed,
                "controls_all_passed": pb["controls_all_passed"],
                "n_negative_controls": len(pb["negative_controls"]),
                "forbidden_axioms": pb["forbidden_axioms"],
                "lean_toolchain": (pb["lean_receipt"] or {}).get("lean_toolchain"),
            }
        elif pb_sha_signed:
            raise HoloIntegrityError(
                "Signature references proof_bundle_sha256 but proof slot is missing",
                rc=HFS5_TAMPER_DETECTED,
            )

        return {
            "ok": True,
            "signature_valid": True,
            "signer_id": signer_id,
            "signed_target_generation": target_gen,
            "signed_target_super_root_sha256": target_sr,
            "head_super_root_sha256": head_info["super_root_sha256"],
            "proof_bundle": proof_summary,
        }
    finally:
        drv_t.close()
