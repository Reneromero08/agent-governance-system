#!/usr/bin/env python3
"""eigen_v3_holo_bridge.py - CatOS v4.3 EigenBuddyV3 + C11 Q15 Plugin + .holo v4 + FORMALGEN Bridge (0% GPU).

Connects:
  1. `EIGEN_HOLO/eigen_buddy/core/eigen_buddy_v3.py` (`EigenBuddyV3`, `CyberneticDfThermostatV3`,
     `DirectFeedbackTrainerV3`)
  2. Zero-AVX C11 Plugin #9 `plugin_eigen_v3.so` (0-bit-error Q15 reversible Feistel streaming
     catalytic tape + native Q15 complex phase multiplication)
  3. `.holo` v4 model slots (`"eigenbuddy-v3"`) + fail-closed `FormalGenGateV41` Lean 4.35
     promotion & bit-exact atomic SHA-256 rollback.
"""
from __future__ import annotations

import copy
import ctypes
import hashlib
import io
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
LAB_ROOT = V4_DIR.parents[5]
EV3_SRC = V4_DIR / "plugins" / "plugin_eigen_v3.c"
EV3_HDR = V4_DIR / "include" / "catos_eigen_v3.h"
DEFAULT_EV3_BUILD = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v43_build"

for p in (str(V4_DIR / "python"), str(LAB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import holo_drive_v4 as hv4  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v3 import EigenBuddyV3  # noqa: E402
from formalgen_gate_v41 import FormalGenGateV41  # noqa: E402


def build_eigen_v3_plugin(build_dir: Optional[Path] = None) -> Path:
    bdir = build_dir or DEFAULT_EV3_BUILD
    bdir.mkdir(parents=True, exist_ok=True)
    so_path = bdir / "plugin_eigen_v3.so"
    src_mtime = max(EV3_SRC.stat().st_mtime, EV3_HDR.stat().st_mtime)
    if so_path.is_file() and so_path.stat().st_mtime >= src_mtime:
        return so_path
    cmd = ["gcc", *hv4.C_FLAGS, "-O3", "-fopenmp", "-fPIC", "-shared", str(EV3_SRC), "-lm", "-o", str(so_path)]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"Failed compiling plugin_eigen_v3.so:\n{r.stderr}")
    return so_path


class EigenV3Plugin:
    """Thin ctypes wrapper around zero-AVX C11 plugin_eigen_v3.so."""

    def __init__(self, so_path: Optional[Path] = None) -> None:
        self.so_path = build_eigen_v3_plugin() if so_path is None else so_path
        lib = ctypes.CDLL(str(self.so_path))
        self.lib = lib

        i32p = ctypes.POINTER(ctypes.c_int32)
        i16p = ctypes.POINTER(ctypes.c_int16)

        lib.ev3_catalytic_stream_run.argtypes = [
            i32p, i32p, i32p, i32p,
            i16p, i16p, i16p, i16p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            i32p, i32p, i32p, i32p,
        ]
        lib.ev3_catalytic_stream_run.restype = ctypes.c_int

        lib.ev3_complex_phase_mul_q15.argtypes = [
            i32p, i32p, i32p, i32p, ctypes.c_uint32, i32p, i32p,
        ]
        lib.ev3_complex_phase_mul_q15.restype = ctypes.c_int

    def catalytic_stream_run(
        self,
        w0_re: np.ndarray,
        w0_im: np.ndarray,
        toks_re: np.ndarray,
        toks_im: np.ndarray,
        wf_re: np.ndarray,
        wf_im: np.ndarray,
        wg_re: np.ndarray,
        wg_im: np.ndarray,
        rounds: int = 2,
    ) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        w0r = np.ascontiguousarray(w0_re, dtype=np.int32)
        w0i = np.ascontiguousarray(w0_im, dtype=np.int32)
        tr = np.ascontiguousarray(toks_re, dtype=np.int32)
        ti = np.ascontiguousarray(toks_im, dtype=np.int32)
        wfr = np.ascontiguousarray(wf_re, dtype=np.int16)
        wfi = np.ascontiguousarray(wf_im, dtype=np.int16)
        wgr = np.ascontiguousarray(wg_re, dtype=np.int16)
        wgi = np.ascontiguousarray(wg_im, dtype=np.int16)
        T, d = int(tr.shape[0]), int(w0r.shape[0])

        dr = np.zeros(d, dtype=np.int32)
        di = np.zeros(d, dtype=np.int32)
        rr = np.zeros(d, dtype=np.int32)
        ri = np.zeros(d, dtype=np.int32)

        rc = int(self.lib.ev3_catalytic_stream_run(
            w0r.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            w0i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ti.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            wfr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            wfi.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            wgr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            wgi.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            T, d, int(rounds),
            dr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            di.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ri.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ))
        return rc, dr, di, rr, ri

    def benchmark_zero_bit_restore(self, n_tapes: int = 1000, T: int = 8, d: int = 32) -> Dict[str, Any]:
        """Prove 0-bit restoration error across n_tapes random high-entropy dirty tapes in C11."""
        rng = np.random.default_rng(20261223)
        dh = d // 2
        wf_r = rng.integers(-2048, 2048, size=(dh, d), dtype=np.int16)
        wf_i = rng.integers(-2048, 2048, size=(dh, d), dtype=np.int16)
        wg_r = rng.integers(-2048, 2048, size=(dh, d), dtype=np.int16)
        wg_i = rng.integers(-2048, 2048, size=(dh, d), dtype=np.int16)

        exact_count = 0
        disturbed_count = 0
        t0 = time.perf_counter()
        for _ in range(n_tapes):
            w0_r = rng.integers(-32768, 32768, size=(d,), dtype=np.int32)
            w0_i = rng.integers(-32768, 32768, size=(d,), dtype=np.int32)
            tr = rng.integers(-16384, 16384, size=(T, d), dtype=np.int32)
            ti = rng.integers(-16384, 16384, size=(T, d), dtype=np.int32)
            rc, dr, di, rr, ri = self.catalytic_stream_run(w0_r, w0_i, tr, ti, wf_r, wf_i, wg_r, wg_i, rounds=2)
            if rc == 0 and np.array_equal(w0_r, rr) and np.array_equal(w0_i, ri):
                exact_count += 1
            if not (np.array_equal(w0_r, dr) and np.array_equal(w0_i, di)):
                disturbed_count += 1
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "n_tapes": n_tapes,
            "T_steps": T,
            "d_complex": d,
            "exact_zero_bit_restore": exact_count,
            "disturbed_count": disturbed_count,
            "us_per_episode": round((dt_ms * 1000.0) / n_tapes, 2),
            "passed": bool(exact_count == n_tapes and disturbed_count == n_tapes),
        }


class EigenV3HoloRuntime:
    """Self-modifying `.holo` v4 runtime hosting EigenBuddyV3 gated fail-closed by FORMALGEN + Lean 4.35."""

    SLOT_ID = "eigenbuddy-v3"

    def __init__(
        self,
        holo_path: Path,
        model: EigenBuddyV3,
        formalgen: FormalGenGateV41,
        torus_plugin: Optional[hv4.TorusV4Plugin] = None,
    ) -> None:
        self.holo_path = Path(holo_path)
        self.model = model
        self.formalgen = formalgen
        self.torus = torus_plugin if torus_plugin is not None else hv4.TorusV4Plugin()
        self.receipts: List[Dict[str, Any]] = []

        seed_dir = self.holo_path.parent / "_ev3_holo_seed"
        seed_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "EIGEN_V3_MANIFEST.txt").write_text(
            "CatOS v4.3 EigenBuddyV3 Self-Modifying Cognitive Drive\n"
            f"params={model.count_real_params()}\n"
            "gate=FORMALGEN_LEAN_4_35\n",
            encoding="ascii",
        )
        self.drive, _ = hv4.HoloDriveV4.from_directory(
            seed_dir, self.holo_path, tenant_id=1, master_nonce=b"CATOS_V43_EV3CAP", plugin=self.torus
        )
        raw, sha = self.model.weights_bytes_and_sha256()
        self.drive.put_model_slot(self.SLOT_ID, "weights_pt", raw)
        self.drive.put_model_slot(self.SLOT_ID, "weights_sha256", sha.encode("ascii"))
        self.drive.save()
        self.last_good_sha256 = sha

    def close(self) -> None:
        self.drive.close()

    def promote_or_rollback(
        self,
        label: str,
        formalgen_chain: Sequence[str],
        candidate_mutator: Callable[[EigenBuddyV3], None],
        validator_fn: Callable[[EigenBuddyV3], float],
        z_rev_probe: torch.Tensor,
        min_score_keep: float,
    ) -> Dict[str, Any]:
        """Attempt a self-modifying weight update; promote ONLY if FORMALGEN + reversibility + validation pass!"""
        backup_state = copy.deepcopy(self.model.state_dict())
        _, sha_before = self.model.weights_bytes_and_sha256()
        score_before = float(validator_fn(self.model))

        # 1. Fail-closed FORMALGEN Lean 4.35 chain certification
        ch = self.formalgen.certify_chain(list(formalgen_chain))
        if not ch.get("certified", False):
            return {
                "label": label,
                "promoted": False,
                "rolled_back": False,
                "reason": "formalgen_rejected",
                "sha256_preserved": True,
            }

        # 2. Apply candidate mutation
        candidate_mutator(self.model)
        rev = self.model.verify_full_stack_reversibility(z_rev_probe)
        score_after = float(validator_fn(self.model))

        if rev["passed"] and score_after >= min_score_keep:
            raw, sha_after = self.model.weights_bytes_and_sha256()
            self.drive.drive_epoch += 1
            self.drive.put_model_slot(self.SLOT_ID, "weights_pt", raw)
            self.drive.put_model_slot(self.SLOT_ID, "weights_sha256", sha_after.encode("ascii"))
            self.drive.put_model_slot(self.SLOT_ID, "last_receipt", ch["receipt_hash"].encode("ascii"))
            self.drive.append_verified_episode({
                "verified": True,
                "label": label,
                "score_before": round(score_before, 4),
                "score_after": round(score_after, 4),
                "formalgen_receipt": ch["receipt_hash"],
                "weights_sha256": sha_after,
            })
            self.drive.save()
            self.last_good_sha256 = sha_after
            self.receipts.append(ch)
            return {
                "label": label,
                "promoted": True,
                "rolled_back": False,
                "epoch": int(self.drive.drive_epoch),
                "score_before": round(score_before, 4),
                "score_after": round(score_after, 4),
                "rev_max_err": rev["max_abs_err"],
                "formalgen_receipt": ch["receipt_hash"],
                "weights_sha256": sha_after,
            }

        # 3. Fail-closed atomic bit-exact rollback!
        self.model.load_state_dict(backup_state)
        _, sha_restored = self.model.weights_bytes_and_sha256()
        # Confirm .holo v4 disk slot still matches sha_before bit-for-bit!
        slot_bytes = self.drive.get_model_slot(self.SLOT_ID, "weights_pt")
        disk_sha = hashlib.sha256(slot_bytes).hexdigest() if slot_bytes is not None else ""
        return {
            "label": label,
            "promoted": False,
            "rolled_back": True,
            "epoch": int(self.drive.drive_epoch),
            "score_before": round(score_before, 4),
            "score_candidate": round(score_after, 4),
            "rev_passed": rev["passed"],
            "sha256_before": sha_before,
            "sha256_restored": sha_restored,
            "disk_slot_sha256": disk_sha,
            "sha256_exact": bool(sha_restored == sha_before and disk_sha == sha_before),
        }
