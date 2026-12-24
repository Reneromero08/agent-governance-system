#!/usr/bin/env python3
"""holo_drive_v5_bridge.py - CatOS v4.23 Native Bridge to Unified .holo v5 (HFS5 Phases 1-6) Container.

Clean, read-only import bridge from `EIGEN_HOLO.holo.container` (`HoloDriveV5`, `import_hfs4_into_v5`,
zero-AVX C11 accelerator `get_hfs5_accel`, canonical `holo_receipt` catalytic `borrow_tensor`,
append-only O(delta) generation DAG, time-travel checkout, `compact()`, `HOLO_ARITHMETIC` BF16/SVD codecs,
Phase-5 Git-for-weights / Zstd / binary CSR+SimHash index / bare-metal QEMU cartridge / opt-in AVX2 parity /
X-Ray & doctor, and Phase-6 True Complex Holography / Dimensional Shannon / Erasure Shards / Progressive
0-ULP Aperture) for CatOS v4 living brains. Zero edits to `EIGEN_HOLO/` or peer folders.

Research-Gate: diagnostic CatOS v4.23 container bridge wrapping unmodified EIGEN_HOLO/holo/container HFS5 Phases 1-6 APIs; zero complexity-wall crossing claimed.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
LAB_ROOT = THIS_DIR.parents[6]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from EIGEN_HOLO.holo.container import (  # noqa: E402
    ALIGN_4K,
    BLOCK_CODEC_ZSTD,
    HAS_ZSTD,
    HFS5_TAMPER_DETECTED,
    HoloCapabilityError,
    HoloDriveV5,
    HoloIntegrityError,
    analyze_dual_regime_entropy,
    analyze_shannon_spectrum,
    bf16_palette_matvec_exact,
    bf16_palette_matvec_simd_verified,
    bf16_u16_to_float32,
    build_binary_index,
    build_qemu_guest_kernel,
    catalytic_phase_conjugate_op,
    detect_holo_format,
    diff_weights,
    float32_to_bf16_u16,
    generate_xray_html,
    get_hfs5_accel,
    get_paged_tensor,
    get_paged_tensor_tile,
    has_binary_index,
    illuminate_holo_plate,
    illuminate_memory_key,
    illuminate_progressive_tensor,
    import_hfs4_into_v5,
    inspect_holo,
    merge_drives,
    patch_paged_tensor_rows,
    put_bf16_palette_tensor,
    put_erasure_holo_shards,
    put_holo_memory_plate,
    put_holo_plate,
    put_paged_tensor,
    put_progressive_holo_tensor,
    put_svd_layer,
    qemu_toolchain_available,
    query_binary_index,
    query_cross_modal,
    recover_erasure_holo_shards,
    resolve_compress_codec,
    run_holo_doctor,
    run_qemu_cartridge_verify,
    verify_holo,
)

__all__ = [
    "ALIGN_4K",
    "BLOCK_CODEC_ZSTD",
    "CatOSHoloV5Vault",
    "HAS_ZSTD",
    "HFS5_TAMPER_DETECTED",
    "HoloCapabilityError",
    "HoloDriveV5",
    "HoloIntegrityError",
    "analyze_dual_regime_entropy",
    "analyze_shannon_spectrum",
    "bf16_palette_matvec_exact",
    "bf16_palette_matvec_simd_verified",
    "bf16_u16_to_float32",
    "build_binary_index",
    "build_qemu_guest_kernel",
    "catalytic_phase_conjugate_op",
    "detect_holo_format",
    "diff_weights",
    "float32_to_bf16_u16",
    "generate_xray_html",
    "get_hfs5_accel",
    "get_paged_tensor",
    "get_paged_tensor_tile",
    "has_binary_index",
    "illuminate_holo_plate",
    "illuminate_memory_key",
    "illuminate_progressive_tensor",
    "import_hfs4_into_v5",
    "inspect_holo",
    "merge_drives",
    "patch_paged_tensor_rows",
    "put_bf16_palette_tensor",
    "put_erasure_holo_shards",
    "put_holo_memory_plate",
    "put_holo_plate",
    "put_paged_tensor",
    "put_progressive_holo_tensor",
    "put_svd_layer",
    "qemu_toolchain_available",
    "query_binary_index",
    "query_cross_modal",
    "recover_erasure_holo_shards",
    "resolve_compress_codec",
    "run_holo_doctor",
    "run_qemu_cartridge_verify",
    "run_qemu_cartridge_verify_safe",
    "verify_holo",
]


def run_qemu_cartridge_verify_safe(
    holo_path: Path,
    timeout_s: float = 15.0,
    build_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Space-safe wrapper over unmodified `qemu_cartridge_v5` for workspaces with spaces (e.g. `CCC 2.0`).

    QEMU's Multiboot `-initrd` loader splits on the first ASCII space (`<filename> <module_cmdline>`).
    When `holo_path.resolve()` contains a space or comma, this wrapper reuses Neon's exact
    `build_qemu_guest_kernel()` zero-AVX C11 ELF and launches `qemu-system-x86_64` with
    `cwd=str(p.parent)` and `-initrd p.name`, writing zero files outside the workspace.
    """
    p = Path(holo_path).resolve()
    if " " not in str(p) and "," not in str(p):
        return run_qemu_cartridge_verify(p, timeout_s=timeout_s, build_dir=build_dir)
    if not p.exists():
        raise FileNotFoundError(f"Cartridge .holo file not found: {p}")
    if " " in p.name or "," in p.name:
        raise ValueError(f"Cartridge filename must not contain spaces or commas for QEMU Multiboot: {p.name!r}")
    if not qemu_toolchain_available():
        raise RuntimeError("QEMU bare-metal toolchain requires qemu-system-x86_64, clang, and ld")

    kinfo = build_qemu_guest_kernel(build_dir=build_dir)
    bdir = Path(kinfo["elf_path"]).parent
    serial_path = bdir / f"serial_catos_{os.getpid()}_{time.time_ns()}.txt"
    if serial_path.exists():
        serial_path.unlink()

    mem_mb = max(32, int((p.stat().st_size // (1024 * 1024)) + 32))
    cmd = [
        "qemu-system-x86_64",
        "-m",
        f"{mem_mb}M",
        "-kernel",
        kinfo["elf_path"],
        "-initrd",
        p.name,
        "-display",
        "none",
        "-serial",
        f"file:{serial_path}",
        "-monitor",
        "none",
        "-no-reboot",
        "-device",
        "isa-debug-exit,iobase=0xf4,iosize=0x04",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(p.parent),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    vm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    raw_serial = serial_path.read_text(encoding="ascii", errors="replace") if serial_path.exists() else ""
    if serial_path.exists():
        serial_path.unlink()
    if "HFS5_QEMU_BEGIN" not in raw_serial or "HFS5_QEMU_END" not in raw_serial:
        raise RuntimeError(
            f"QEMU guest did not emit HFS5_QEMU JSON (rc={proc.returncode}): "
            f"serial={raw_serial[:300]!r} stderr={proc.stderr[:300]!r}"
        )
    payload_str = raw_serial.split("HFS5_QEMU_BEGIN", 1)[1].split("HFS5_QEMU_END", 1)[0].strip()
    guest = json.loads(payload_str)
    host_img_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    return {
        "qemu_vm_ms": vm_ms,
        "qemu_exit_code": proc.returncode,
        "kernel_elf_bytes": kinfo["elf_bytes"],
        "kernel_banned_simd_avx_insns": kinfo["banned_simd_avx_insns"],
        "host_image_sha256": host_img_sha,
        "image_sha_match": (guest.get("image_sha256") == host_img_sha),
        "guest": guest,
    }


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


class CatOSHoloV5Vault:
    """Unified `.holo` v5 (`HFS5`) Living-Brain Vault for CatOS v4.

    Replaces HFS4's full-file rewrite and page-only Merkle root with:
      - Full-tree `super_root_sha256` sealing all 7 sections (header, pages, edges, episodes,
        geometries, 4K zero-copy tensors, slots, persisted inverted index)
      - 4096-byte aligned zero-copy `mmap` PyTorch state_dict loading (`0` bytes copied on mount)
      - Append-only `O(delta)` generation DAG with time-travel checkout (`generation=k`) & `diff_generations`
      - Fail-closed `try_promote` + canonical `holo_receipt` catalytic `borrow_tensor()` + `compact()`
    """

    def __init__(self, holo_v5_path: Path, group: str, master_nonce: bytes) -> None:
        self.path = Path(holo_v5_path)
        self.group = str(group)
        self.master_nonce = bytes(master_nonce)

    @classmethod
    def migrate_from_hfs4(
        cls,
        hfs4_path: Path,
        v5_path: Path,
        group: str,
        master_nonce: bytes,
    ) -> Tuple["CatOSHoloV5Vault", Dict[str, Any]]:
        """Losslessly upgrade an existing CatOS HFS4 `.holo` brain into unified `.holo` v5 (`HFS5`)."""
        v5_p = Path(v5_path)
        if v5_p.exists():
            v5_p.unlink()
        drv, info = import_hfs4_into_v5(
            hfs4_path=Path(hfs4_path),
            v5_path=v5_p,
            master_nonce=master_nonce,
            unpack_f32_weight_slots=True,
        )
        # Seed brain_meta_json from migrated HFS4 meta_json if present so try_promote works immediately!
        hfs4_meta_raw = drv.get_slot(group, "meta_json")
        if hfs4_meta_raw is not None:
            hfs4_meta = json.loads(hfs4_meta_raw.decode("ascii"))
            val_sc = float(hfs4_meta.get("val_score", hfs4_meta.get("composite_5suite", 0.0)))
            w_sha = str(hfs4_meta.get("weights_sha256", ""))
            drv.put_slot(
                group,
                "brain_meta_json",
                json.dumps(
                    {
                        "group": group,
                        "val_score": val_sc,
                        "ood_restore_err": 0.0,
                        "weights_sha256": w_sha,
                        "migrated_from_hfs4": str(Path(hfs4_path).name),
                        "hfs4_generation": int(hfs4_meta.get("generation", 0)),
                    },
                    sort_keys=True,
                ).encode("ascii"),
                compress=True,
            )
            cinfo = drv.commit(note=f"bind brain_meta_json for {group}")
            info["super_root_sha256"] = cinfo["super_root_sha256"]
            info["total_bytes"] = cinfo["total_bytes"]
            info["hfs5_generation"] = cinfo["generation"]
        else:
            info["hfs5_generation"] = drv.generation
        drv.close()
        return cls(v5_p, group=group, master_nonce=master_nonce), info

    def cold_mount_into(
        self,
        model: nn.Module,
        generation: Optional[int] = None,
        full_audit: bool = True,
        verify_4k_alignment: bool = True,
    ) -> Dict[str, Any]:
        """Cold-mount directly from `.holo` v5 zero-copy 4K mmap tensors into `model` (supports time-travel!)."""
        drv, info = HoloDriveV5.mount(
            self.path,
            master_nonce=self.master_nonce,
            generation=generation,
            full_audit=full_audit,
        )
        try:
            np_sd = drv.load_state_dict_numpy(self.group, verify=True, zero_copy=True)
            _req(len(np_sd) > 0, f"No tensors found in HFS5 group '{self.group}'")
            n_aligned_4k = 0
            n_zero_copy_ro = 0
            prefix = f"{self.group}::"
            for name, desc in drv.tensors.items():
                if desc.group == self.group:
                    if (desc.block_ref.payload_off % ALIGN_4K) == 0:
                        n_aligned_4k += 1
            for arr in np_sd.values():
                if not arr.flags.writeable:
                    n_zero_copy_ro += 1
            if verify_4k_alignment:
                _req(n_aligned_4k == len(np_sd), f"4K alignment check failed: {n_aligned_4k}/{len(np_sd)}")

            cur_sd = model.state_dict()
            new_sd: Dict[str, torch.Tensor] = {}
            for k, arr in np_sd.items():
                _req(k in cur_sd, f"Unexpected HFS5 tensor key '{k}' not in model")
                # Copy from read-only mmap view into target device tensor (CUDA or CPU)
                new_sd[k] = torch.from_numpy(np.array(arr, copy=True)).to(
                    device=cur_sd[k].device, dtype=cur_sd[k].dtype
                )
            model.load_state_dict(new_sd, strict=True)
            meta_raw = drv.get_slot(self.group, "brain_meta_json")
            bmeta = json.loads(meta_raw.decode("ascii")) if meta_raw else {}
            return {
                "hfs5_generation": int(drv.generation),
                "super_root_sha256": drv.super_root.hex(),
                "mount_ms": round(float(info.get("mount_ms", 0.0)), 3),
                "n_tensors_loaded": len(np_sd),
                "n_4k_aligned": n_aligned_4k,
                "n_zero_copy_ro_views": n_zero_copy_ro,
                "n_episodes": len(drv.get_episodes()),
                "brain_meta": bmeta,
                "n_history_gens": len(drv.list_generations()),
            }
        finally:
            drv.close()

    def try_promote(
        self,
        model: nn.Module,
        new_val_score: float,
        ood_restore_err: float,
        min_margin: float = -0.005,
        note: str = "promote",
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Fail-closed append-only HFS5 promotion preserving ALL prior generations on disk."""
        drv, _ = HoloDriveV5.mount(self.path, master_nonce=self.master_nonce, full_audit=True)
        try:
            sd_cpu = {k: v.detach().cpu().contiguous().to(torch.float32) for k, v in model.state_dict().items()}
            return drv.try_promote(
                group=self.group,
                candidate_state_dict=sd_cpu,
                new_val_score=float(new_val_score),
                ood_restore_err=float(ood_restore_err),
                min_margin=float(min_margin),
                note=note,
                extra_meta=extra_meta,
            )
        finally:
            drv.close()

    def diff_generations(self, gen_a: int, gen_b: int) -> Dict[str, Any]:
        return HoloDriveV5.diff_generations(self.path, gen_a=gen_a, gen_b=gen_b)

    def compact_to(self, out_path: Path, keep_generations: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        return HoloDriveV5.compact(
            src_path=self.path,
            out_path=Path(out_path),
            keep_generations=keep_generations,
            master_nonce=self.master_nonce,
        )

    def diff_weights(self, gen_a: int, gen_b: int) -> Dict[str, Any]:
        """Structural per-tensor Git-for-Weights diff (cosine, L2, L_inf, tile reuse) between two generations."""
        return diff_weights(self.path, gen_a=gen_a, gen_b=gen_b)

    def qemu_verify(self) -> Dict[str, Any]:
        """Boot this `.holo` v5 brain as a live bare-metal QEMU cartridge (zero-AVX C11 + phase-conjugate catalysis)."""
        return run_qemu_cartridge_verify_safe(self.path)

    def generate_xray(self, out_html: Path, full_audit: bool = True) -> Dict[str, Any]:
        """Generate a zero-CDN interactive glass-box HTML X-Ray + Optical Bench dashboard for this brain."""
        return generate_xray_html(self.path, Path(out_html), full_audit=full_audit)

    def shannon_audit(self) -> Dict[str, Any]:
        """Compute Dimensional Shannon spectrum (D_pr, D_shannon, O_shannon) across all 2D tensors in this group."""
        drv, _ = HoloDriveV5.mount(self.path, master_nonce=self.master_nonce, full_audit=True)
        try:
            np_sd = drv.load_state_dict_numpy(self.group, verify=True, zero_copy=True)
            layers: Dict[str, Any] = {}
            for k in sorted(np_sd.keys()):
                arr = np_sd[k]
                if arr.ndim == 2 and min(arr.shape) >= 2:
                    sh = analyze_shannon_spectrum(arr.astype(np.float64))
                    layers[k] = {
                        "shape": list(arr.shape),
                        "rank": int(sh["rank"]),
                        "D_pr": round(float(sh["D_pr"]), 3),
                        "D_shannon": round(float(sh["D_shannon"]), 3),
                        "O_shannon": round(float(sh["O_shannon"]), 3),
                    }
            return {"group": self.group, "n_2d_layers": len(layers), "layers": layers}
        finally:
            drv.close()
