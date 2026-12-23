#!/usr/bin/env python3
"""ebv4_turbo_v49.py - CatOS v4.9 Unified EBv4 Acceleration, O(log T) Pebbling,
SL(2d) Commutator Catalysis, Matched Transformer Race, & .holo v4 FORMALGEN Bridge.

Strictly modular inside `catos/v4/` (zero edits to `EIGEN_HOLO/`, `neo_catalytic_bridge/`,
`FORMALGEN/`, or `catos/` v30..v34). Bridges cleanly from clean governance `.venv-linux`
to isolated gitignored `THOUGHT/LAB/CAT_CAS/storage/venv_gpu` (PyTorch 2.11+cu128 +
Triton 3.6) under CatOS `FairShareGovernorV4` (`--gear auto` 1/N peer splitting,
>= 1,536 MiB desktop display VRAM reserve, `fcntl.flock` GPU turn lock).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

V4_DIR = Path(__file__).resolve().parents[1]
LAB_ROOT = V4_DIR.parents[5]
REPO_ROOT = V4_DIR.parents[7]
for _p in (str(V4_DIR / "python"), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cuda_torch_v47 import (  # noqa: E402
    configure_torch_cuda_fair_share,
    dispatch_to_gpu_venv,
    gpu_venv_available,
)


def _run_pillar4_ebv4_holo_formalgen_bridge(device: Any) -> Dict[str, Any]:
    """Host `EigenBuddyV4` inside CatOS `.holo` v4 gated fail-closed by real FORMALGEN Lean 4.35."""
    import torch  # noqa: PLC0415
    import holo_drive_v4 as hv4  # noqa: PLC0415
    from formalgen_gate_v41 import FormalGenGateV41  # noqa: PLC0415
    from EIGEN_HOLO.eigen_buddy.core import EigenBuddyV4  # noqa: PLC0415
    from triton_sl4_v49 import Q16_SCALE, fused_catalytic_2pass  # noqa: PLC0415

    t0 = time.perf_counter()
    torch.manual_seed(4950)
    model = EigenBuddyV4(
        in_dim=6, d_half=5, c_clean=0, hid_dim=32, out_dim=25, n_vocab=4,
        shear_bound=1.5, quant_scale=Q16_SCALE, use_translation=False,
    ).to(device)
    model.eval()

    def _serialize_weights(m: Any) -> tuple[bytes, str]:
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        raw = buf.getvalue()
        return raw, hashlib.sha256(raw).hexdigest()

    # 1. Verify Triton Q16 exact 0.0 restore before sealing in .holo v4
    w0 = torch.round(torch.randn(16, 10, dtype=torch.float64, device=device) * Q16_SCALE) / Q16_SCALE
    x_seq = torch.randint(0, 4, (16, 6), device=device)
    with torch.no_grad():
        res = fused_catalytic_2pass(model, w0, x_seq, run_uncompute=True)
        s1, e1 = model.exact_sha256_match(w0, res["w_rec1"])
        s2, e2 = model.exact_sha256_match(w0, res["w_rec2"])

    # 2. Certify via real FORMALGEN Lean 4.35 kernel
    fg = FormalGenGateV41()
    cert = fg.certify_chain(["cat_cas_xor_tape", "holo_borrow_return"])
    certified = bool(cert.get("certified", False))

    # 3. Seal inside CatOS `.holo` v4 drive + verify cold mount + 1-byte tamper rc=-12 + cross-tenant rc=-11
    raw_weights, sha_weights = _serialize_weights(model)
    tamper_rc = 0
    cross_tenant_rc = 0
    cold_sha_match = False
    cold_restore_err = 1.0

    with tempfile.TemporaryDirectory(prefix="catos_v49_ebv4_holo_") as td:
        td_p = Path(td)
        seed_dir = td_p / "seed"
        seed_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "EBV4_MANIFEST.txt").write_text(
            "CatOS v4.9 EigenBuddyV4 Triton+Pebbled+Commutator Cognitive Drive\n"
            f"params={model.count_params()}\n"
            f"weights_sha256={sha_weights}\n"
            f"formalgen_receipt={cert.get('receipt_hash', '')}\n",
            encoding="ascii",
        )
        holo_path = td_p / "ebv4_v49.holo"
        torus = hv4.TorusV4Plugin()
        drive, _ = hv4.HoloDriveV4.from_directory(
            seed_dir, holo_path, tenant_id=1, master_nonce=b"CATOS_V49_EBV4CP", plugin=torus
        )
        drive.put_model_slot("eigenbuddy-v4", "weights_pt", raw_weights)
        drive.put_model_slot("eigenbuddy-v4", "weights_sha256", sha_weights.encode("ascii"))
        drive.put_model_slot("eigenbuddy-v4", "formalgen_receipt", str(cert.get("receipt_hash", "")).encode("ascii"))
        drive.save()
        drive.close()

        # Cold mount + restore weights + verify exact SHA-256 & 0.0 Q16 restore
        cold, _ = hv4.HoloDriveV4.mount(holo_path, master_nonce=b"CATOS_V49_EBV4CP", full_audit=True, plugin=torus)
        try:
            loaded_raw = cold.get_model_slot("eigenbuddy-v4", "weights_pt")
            loaded_sha = hashlib.sha256(loaded_raw).hexdigest()
            cold_sha_match = bool(loaded_sha == sha_weights)

            m_cold = EigenBuddyV4(
                in_dim=6, d_half=5, c_clean=0, hid_dim=32, out_dim=25, n_vocab=4,
                shear_bound=1.5, quant_scale=Q16_SCALE, use_translation=False,
            ).to(device)
            m_cold.load_state_dict(torch.load(io.BytesIO(loaded_raw), map_location=device, weights_only=True))
            m_cold.eval()
            with torch.no_grad():
                rc_res = fused_catalytic_2pass(m_cold, w0, x_seq, run_uncompute=True)
                _, ce1 = m_cold.exact_sha256_match(w0, rc_res["w_rec1"])
                _, ce2 = m_cold.exact_sha256_match(w0, rc_res["w_rec2"])
                cold_restore_err = max(ce1, ce2)

            # Cross-tenant denial check (tenant_id=2 -> rc=-11)
            cross_tenant_rc = int(cold.check_capability(2, cold.cap_token))
            tamper_off = int(cold.pages_data_off) + 10
        finally:
            cold.close()

        # 1-byte disk tamper check (flip 1 bit in page 0 payload -> ValueError with -12)
        raw_disk = bytearray(holo_path.read_bytes())
        raw_disk[tamper_off] ^= 0x01
        tampered_path = td_p / "ebv4_v49_tampered.holo"
        tampered_path.write_bytes(bytes(raw_disk))
        try:
            tdrv, _ = hv4.HoloDriveV4.mount(tampered_path, master_nonce=b"CATOS_V49_EBV4CP", full_audit=True, plugin=torus)
            try:
                tdrv.read_page(0)
            finally:
                tdrv.close()
        except ValueError as exc:
            if "-12" in str(exc):
                tamper_rc = -12

    passed = bool(
        certified
        and max(e1, e2) == 0.0
        and min(s1, s2) == 1.0
        and cold_sha_match
        and cold_restore_err == 0.0
        and cross_tenant_rc == -11
        and tamper_rc == -12
    )
    return {
        "passed": passed,
        "formalgen_certified": certified,
        "formalgen_receipt": str(cert.get("receipt_hash", ""))[:16],
        "weights_sha256": sha_weights[:16],
        "triton_pre_seal_restore_err": max(e1, e2),
        "cold_mount_sha_match": cold_sha_match,
        "cold_mount_restore_err": cold_restore_err,
        "cross_tenant_rc": cross_tenant_rc,
        "tamper_1byte_rc": tamper_rc,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _run_gpu_pillars_v49(gear: str = "auto") -> Dict[str, Any]:
    """Execute GPU-accelerated Pillars 1, 2, 3A, 3B in the active interpreter (RTX 3060 venv_gpu)."""
    import torch  # noqa: PLC0415
    from commutator_sl4_v49 import (  # noqa: PLC0415
        run_exp3a_single_tape_commutator_xor,
        run_exp3b_adaptive_s5_and_transformer_race,
    )
    from pebbled_adaptive_v49 import benchmark_pebbled_uncomputation_v49  # noqa: PLC0415
    from triton_sl4_v49 import benchmark_triton_vs_eager_ebv4  # noqa: PLC0415

    t0 = time.perf_counter()
    gov, meta = configure_torch_cuda_fair_share(gear=gear)
    try:
        dev = torch.device(meta["device"])
        with gov.gpu_turn():
            p1 = benchmark_triton_vs_eager_ebv4(dev)
            p2 = benchmark_pebbled_uncomputation_v49(dev)
            p3a = run_exp3a_single_tape_commutator_xor(dev)
            p3b = run_exp3b_adaptive_s5_and_transformer_race(dev)
        return {
            "meta": meta,
            "pillar1_triton_sl4_ebv4": p1,
            "pillar2_pebbled_ologt": p2,
            "pillar3a_single_tape_commutator_xor": p3a,
            "pillar3b_adaptive_s5_and_transformer_race": p3b,
            "gpu_elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    finally:
        gov.release()


def run_v49_ebv4_turbo_suite(gear: str = "auto", prefer_gpu_venv: bool = True) -> Dict[str, Any]:
    """Run all CatOS v4.9 pillars: GPU Pillars 1..3B in `venv_gpu`, Pillar 4 `.holo`+FORMALGEN in `.venv-linux`."""
    import torch  # noqa: PLC0415

    t0 = time.perf_counter()
    if prefer_gpu_venv and (not torch.cuda.is_available()) and gpu_venv_available():
        gpu_out = dispatch_to_gpu_venv(Path(__file__).resolve(), ["--run-gpu-local", "--gear", gear], timeout_s=300)
    else:
        gpu_out = _run_gpu_pillars_v49(gear=gear)

    p4 = _run_pillar4_ebv4_holo_formalgen_bridge(torch.device("cpu"))
    all_passed = bool(
        gpu_out["pillar1_triton_sl4_ebv4"]["passed"]
        and gpu_out["pillar2_pebbled_ologt"]["passed"]
        and gpu_out["pillar3a_single_tape_commutator_xor"]["passed"]
        and gpu_out["pillar3b_adaptive_s5_and_transformer_race"]["passed"]
        and p4["passed"]
    )
    return {
        "passed": all_passed,
        **gpu_out,
        "pillar4_holo_formalgen_bridge": p4,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CatOS v4.9 EBv4 Triton + O(log T) Pebbling + SL(2d) Commutator Suite")
    ap.add_argument("--gear", default="auto", help="CatOS resource gear (default: auto)")
    ap.add_argument("--run-gpu-local", action="store_true", help="Run GPU Pillars 1..3B inside current interpreter")
    ap.add_argument("--strict-exit", action="store_true", help="Exit 1 when passed=False")
    args = ap.parse_args()

    out = _run_gpu_pillars_v49(gear=args.gear) if args.run_gpu_local else run_v49_ebv4_turbo_suite(gear=args.gear)
    print(json.dumps(out, indent=2))
    if args.strict_exit and not out.get("passed", False):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
