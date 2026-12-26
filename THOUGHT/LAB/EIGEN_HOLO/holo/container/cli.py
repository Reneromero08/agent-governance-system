"""cli.py - Unified .holo command-line tool (inspect, verify, scan, diff, pack-dir, import-v14, import-hfs4).

Run from THOUGHT/LAB:
  python -B -m EIGEN_HOLO.holo.container.cli inspect <path.holo>
  python -B -m EIGEN_HOLO.holo.container.cli verify <path.holo>
  python -B -m EIGEN_HOLO.holo.container.cli scan <directory>
  python -B -m EIGEN_HOLO.holo.container.cli diff <v5.holo> <gen_a> <gen_b>
  python -B -m EIGEN_HOLO.holo.container.cli pack-dir <src_dir> <out.holo>
  python -B -m EIGEN_HOLO.holo.container.cli import-v14 <src_path_or_dir> <out.holo>
  python -B -m EIGEN_HOLO.holo.container.cli import-hfs4 <in_hfs4.holo> <out_v5.holo>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .acg_bridge_v5 import (
    run_cross_lane_defect_census,
    run_entropy_primacy_and_two_channel_audit,
)
from .adelic_catalytic_v5 import run_two_place_catalytic_killchecks
from .constellation_v5 import shard_drive_into_constellation
from .git_weights_v5 import diff_weights, merge_drives
from .holo_v5 import HoloDriveV5
from .model_cartridge_v5 import pack_gguf_to_hfs5, pack_safetensors_to_hfs5
from .optics_v5 import analyze_shannon_spectrum
from .proof_v5 import sign_holo_drive, verify_holo_proof_and_signature
from .qemu_cartridge_v5 import run_qemu_cartridge_verify, run_qemu_tape_rpc
from .spc_v5 import (
    build_spc_codebook,
    pack_conditional_weight_delta,
    reconstruct_conditional_weight_delta,
    spc_resolve_symbol,
)
from .synergy_t5_t10_v5 import (
    merge_holo_adapters_cat0,
    run_real_primon_lfunction_mobius_audit,
    run_t5_t10_catalytic_synergy_audit,
)
from .closure_geometry_v5 import (
    audit_holo_drive_three_axis_acg,
    run_phase13_closure_geometry_suite,
)
from .witness_compass_v5 import (
    audit_catos_v435_rank1_kappa3_dichotomy,
    export_lean_rational_extremality_cert,
    index_witness_cartridges,
    run_cross_dimension_m2_to_m6_e3_probe,
    score_sym5_principal_and_offdiag_minors,
)
from .atg_smith_plucker_v5 import (
    compute_atg_adelic_matrix_height,
    generate_board_brief,
    verify_atg_four_point_plucker_abc,
)
from .boundary_law_v5 import (
    run_phase21_three_strike_suite,
    run_three_layer_support_normalized_compass_benchmark,
    seal_boundary_law_proof_cartridge,
    verify_unified_boundary_law,
)
from .field_lift_m_m_v5 import verify_track1_field_lift_obstruction_suite
from .compass_engine_v5 import run_phase27_compass_full_parity_suite
from .compass_frontier_v5 import run_phase28_compass_frontier_audit
from .compass_os_v5 import run_compass_os_suite
from .compass_convergence_v5 import run_phase30_convergence_suite
from .compass_gap_closure_v5 import run_phase31_gap_closure_suite
from .compass_harvest_v5 import run_phase32_compass_harvest_suite
from .compass_primon_v5 import run_phase26_compass_primon_suite
from .spec_v5 import resolve_compress_codec
from .universal import (
    import_hfs4_into_v5,
    import_image_holo_into_v5,
    import_v14_into_v5,
    inspect_holo,
    scan_holo_directory,
    verify_holo,
)
from .xray_v5 import generate_xray_html, run_holo_doctor


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="holo", description="Unified .holo v5 (HFS5) & cross-format inspector CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Detect format and inspect any .holo file")
    p_ins.add_argument("path", type=Path)
    p_ins.add_argument("--full-audit", action="store_true")

    p_ver = sub.add_parser("verify", help="Run fail-closed integrity verification on a .holo file")
    p_ver.add_argument("path", type=Path)

    p_sc = sub.add_parser("scan", help="Scan a directory tree and classify all .holo files by format")
    p_sc.add_argument("root", type=Path)
    p_sc.add_argument("--limit", type=int, default=None)

    p_df = sub.add_parser("diff", help="Diff two generations inside an HFS5 .holo file")
    p_df.add_argument("path", type=Path)
    p_df.add_argument("gen_a", type=int)
    p_df.add_argument("gen_b", type=int)

    p_dw = sub.add_parser("diff-weights", help="Structural weight, paged-tensor, and geometry diff across generations or drives")
    p_dw.add_argument("path_a", type=Path)
    p_dw.add_argument("--gen-a", type=int, default=None)
    p_dw.add_argument("--gen-b", type=int, default=None)
    p_dw.add_argument("--path-b", type=Path, default=None)

    p_mg = sub.add_parser("merge", help="Cryptographically merge two verified HFS5 drives with SHA-256 deduplication")
    p_mg.add_argument("drive_a", type=Path)
    p_mg.add_argument("drive_b", type=Path)
    p_mg.add_argument("out_holo", type=Path)
    p_mg.add_argument("--policy", choices=["fail", "prefer_a", "prefer_b", "namespace"], default="prefer_b")

    p_pk = sub.add_parser("pack-dir", help="Ingest a source directory into a new HFS5 .holo drive")
    p_pk.add_argument("src_dir", type=Path)
    p_pk.add_argument("out_holo", type=Path)
    p_pk.add_argument("--max-files", type=int, default=256)

    p_v14 = sub.add_parser("import-v14", help="Import CAT_CAS_HOLO_GEOMETRY v1.4.0 .holo file(s) into HFS5")
    p_v14.add_argument("src", type=Path)
    p_v14.add_argument("out_holo", type=Path)
    p_v14.add_argument("--codec", choices=["zlib", "zstd", "auto"], default="auto")

    p_h4 = sub.add_parser("import-hfs4", help="Losslessly migrate an HFS4 .holo drive into HFS5")
    p_h4.add_argument("in_hfs4", type=Path)
    p_h4.add_argument("out_v5", type=Path)

    p_img = sub.add_parser("import-image", help="Import a legacy PCA or Fourier image .holo into HFS5")
    p_img.add_argument("in_image_holo", type=Path)
    p_img.add_argument("out_v5", type=Path)

    p_st = sub.add_parser("pack-safetensors", help="Pack a .safetensors model into a Merkle-sealed HFS5 cartridge")
    p_st.add_argument("in_safetensors", type=Path)
    p_st.add_argument("out_holo", type=Path)
    p_st.add_argument("--no-bf16-palette", action="store_true")
    p_st.add_argument("--codec", choices=["zlib", "zstd", "auto"], default="auto")
    p_st.add_argument("--extra", type=Path, nargs="*", default=None)

    p_gg = sub.add_parser("pack-gguf", help="Pack a GGUF v2/v3 model into a Merkle-sealed HFS5 cartridge")
    p_gg.add_argument("in_gguf", type=Path)
    p_gg.add_argument("out_holo", type=Path)
    p_gg.add_argument("--no-bf16-palette", action="store_true")
    p_gg.add_argument("--codec", choices=["zlib", "zstd", "auto"], default="auto")

    p_cmp = sub.add_parser("compact", help="Garbage-collect unreachable blocks in an HFS5 .holo drive")
    p_cmp.add_argument("src", type=Path)
    p_cmp.add_argument("--out", type=Path, default=None)
    p_cmp.add_argument("--keep-gens", type=int, nargs="*", default=None)

    p_xr = sub.add_parser("xray", help="Generate a self-contained zero-CDN glass-box HTML X-Ray report")
    p_xr.add_argument("path", type=Path)
    p_xr.add_argument("out_html", type=Path)
    p_xr.add_argument("--no-full-audit", action="store_true")

    p_doc = sub.add_parser("doctor", help="Audit all .holo files under a directory for integrity, duplicates, and savings")
    p_doc.add_argument("root", type=Path)
    p_doc.add_argument("--no-verify", action="store_true")
    p_doc.add_argument("--limit", type=int, default=None)
    p_doc.add_argument("--acg", action="store_true", help="Include ACG dual-channel Entropy/Arakelov-Height summaries")

    p_qm = sub.add_parser("qemu-verify", help="Boot live bare-metal QEMU with an HFS5 .holo hardware cartridge")
    p_qm.add_argument("path", type=Path)

    p_sh = sub.add_parser("shannon-audit", help="Compute Dimensional Shannon metrics (D_pr, D_shannon, H_min, O_shannon) on HFS5 tensors")
    p_sh.add_argument("path", type=Path)

    p_sp = sub.add_parser("spc-pack", help="Build and commit an @H:<sha12> SPC synchronized codebook inside an HFS5 drive")
    p_sp.add_argument("path", type=Path)

    p_sr = sub.add_parser("spc-resolve", help="Resolve an @H:<sha12> or alias SPC pointer from an HFS5 codebook")
    p_sr.add_argument("path", type=Path)
    p_sr.add_argument("pointer", type=str)

    p_cp = sub.add_parser("cond-pack", help="Pack a conditional H(W_new|W_base) weight delta cartridge from base and target HFS5 drives")
    p_cp.add_argument("base_holo", type=Path)
    p_cp.add_argument("target_holo", type=Path)
    p_cp.add_argument("out_delta_holo", type=Path)
    p_cp.add_argument("--sparse-threshold", type=float, default=0.15)
    p_cp.add_argument("--codec", choices=["zlib", "zstd", "auto"], default="auto")

    p_cr = sub.add_parser("cond-reconstruct", help="Reconstruct an exact (ECR=1.0) target HFS5 drive from base + conditional delta")
    p_cr.add_argument("base_holo", type=Path)
    p_cr.add_argument("delta_holo", type=Path)
    p_cr.add_argument("out_target_holo", type=Path)
    p_cr.add_argument("--codec", choices=["zlib", "zstd", "auto"], default="auto")

    p_ex = sub.add_parser("extents", help="Export public read-only verified byte-extent descriptors for external runtimes")
    p_ex.add_argument("path", type=Path)
    p_ex.add_argument("--raw-only", action="store_true")

    p_shd = sub.add_parser("shard", help="Split an HFS5 drive into an O(1)-RAM sharded HoloConstellation")
    p_shd.add_argument("src_holo", type=Path)
    p_shd.add_argument("out_dir", type=Path)
    p_shd.add_argument("--max-shard-bytes", type=int, default=262_144)

    p_sg = sub.add_parser("sign", help="Sign an HFS5 drive with an Ed25519 private PEM key")
    p_sg.add_argument("path", type=Path)
    p_sg.add_argument("privkey_pem", type=Path)
    p_sg.add_argument("--signer", type=str, required=True)
    p_sg.add_argument("--note", type=str, default="")

    p_vs = sub.add_parser("verify-sig", help="Verify an HFS5 drive Ed25519 signature and sealed Lean-verified proof bundle")
    p_vs.add_argument("path", type=Path)
    p_vs.add_argument("pubkey_pem", type=Path)
    p_vs.add_argument("--require-proof", action="store_true", help="Fail closed if no Lean-verified proof bundle is attached")

    p_qr = sub.add_parser("qemu-rpc", help="Run live serial RPC commands on the hardware-paged bare-metal QEMU .holo tape machine")
    p_qr.add_argument("path", type=Path)
    p_qr.add_argument("commands", nargs="+", type=str)

    p_ad = sub.add_parser("adelic-audit", help="Run abc_rh_437 CAT(0), Liouville, Primon Mobius-cube, and two-place catalytic kill-checks")
    p_ad.add_argument("--seed", type=int, default=20261224)

    p_acg = sub.add_parser("acg-census", help="Run P1/T3 Four-Point Dictionary and P7/T8 Cross-Lane Defect Census")
    p_acg.add_argument("--seed", type=int, default=20261224)

    p_eh = sub.add_parser("entropy-height-audit", help="Run P0/P8/P9 Entropy-Primacy Crosswalk and Two-Channel Entropy+Height Audit")
    p_eh.add_argument("path", type=Path, nargs="?", default=None)
    p_eh.add_argument("--seed", type=int, default=20261224)

    p_syn = sub.add_parser("synergy-audit", help="Run T5+T10 catalytic secret-sharing O-information synergy & adaptive routing audit")
    p_syn.add_argument("--seed", type=int, default=20261224)

    p_prm = sub.add_parser("primon-audit", help="Run real archived Primon L-function Mobius cube extraction, O-info synergy & QEMU mod-257 audit")
    p_prm.add_argument("--blind-period-dir", type=Path, default=None)
    p_prm.add_argument("--no-qemu", action="store_true")

    p_ma = sub.add_parser("merge-adapters", help="Order-independent CAT(0) symmetric barycenter merge of K>=2 specialist .holo v5 drives")
    p_ma.add_argument("base_holo", type=Path)
    p_ma.add_argument("out_holo", type=Path)
    p_ma.add_argument("specialists", type=Path, nargs="+")
    p_ma.add_argument("--codec", choices=["zlib", "zstd", "auto"], default="auto")

    p_ca = sub.add_parser("closure-audit", help="Run Phase 13 Closure-Max-Entropy Extremality, Amari IPF, Primon closure-null, and T5 leakage meter")
    p_ca.add_argument("--n-mc", type=int, default=200)
    p_ca.add_argument("--seed", type=int, default=20261225)
    p_ca.add_argument("--strict", action="store_true", help="Fail-closed (exit 1) if any cross-lab anti-shortcut control fails")

    p_3a = sub.add_parser("acg-3axis", help="Run 3-Axis ACG telemetry (Closure Lock x Beyond-Closure Geometry x Arakelov Height) on an HFS5 drive")
    p_3a.add_argument("path", type=Path)
    p_3a.add_argument("--max-tensors", type=int, default=12)

    p_wp = sub.add_parser("witness-probe", help="Run cross-dimension m=2..6 E_3 multi-body synergy & exact Amari truncation probe")
    p_wp.add_argument("--seed", type=int, default=20261225)

    p_wi = sub.add_parser("witness-index", help="Scan a directory of HoloWitnessCartridge .holo files into a ranked cross-lane leaderboard")
    p_wi.add_argument("root", type=Path)

    p_lc = sub.add_parser("lean-cert", help="Export exact zero-float rational witness certificates and Lean 4.37.1 extremality skeleton")

    p_bb = sub.add_parser("board-brief", help="Fast live briefing of newest Lab handoff cards, open requests, drafts, and witness pool")
    p_bb.add_argument("--limit", type=int, default=12)
    p_bb.add_argument("--witness-pool", type=Path, default=None)

    p_atg = sub.add_parser("atg-audit", help="Run ATG Vol I Smith-Normal-Form height, Prop 11.48-11.50 Plucker-abc, and CatOS v4.35 kappa_3/autopsy checks")

    p_bl = sub.add_parser("boundary-law", help="Verify all 5 Track-3 Unified Boundary-Crossing Laws (96/96 mandatory live Lean 4.37.1 + falsifiers) and optionally seal Ed25519 proof cartridge")
    p_bl.add_argument("--seal-out", type=Path, default=None)
    p_bl.add_argument("--n-mc", type=int, default=50)

    p_c3 = sub.add_parser("compass-3layer", help="Run Phase-20 3-Layer Support-Normalized Top-Shell Compass benchmark (Cook-Mertz, CatOS, & Track-2 CAT(0) decoy rejection)")
    p_c3.add_argument("--seed", type=int, default=20261225)
    p_c3.add_argument("--n-f7-samples", type=int, default=250_000)
    p_c3.add_argument("--n-track2-seeds", type=int, default=50)

    p_s21 = sub.add_parser("phase21-strikes", help="Run Phase-21 Three-Strike Native Suite (Gate-then-Barycenter, Polynomial Unbiased Walsh up to T=22+, & Native EigenBuddy Compiled+Trained Hybrid Arena)")
    p_s21.add_argument("--seed", type=int, default=20261225)
    p_s21.add_argument("--n-arena-seeds", type=int, default=6)

    p_fl = sub.add_parser("field-lift-audit", help="Run Phase-22 Track-1 Non-Symmetric M_2(F_4) 9/10, M_2(F_8) 21/22 Dual, & Linearized-Frobenius Obstruction Audit")
    p_fl.add_argument("--n-m6-samples", type=int, default=8192)
    p_fl.add_argument("--seed", type=int, default=20261225)

    p_cp = sub.add_parser("compass-primon", help="Run Phase-26 Compass & Primon Resurgence Suite (Maple Zero-Label Calibration, Q16 Active-Inquiry Kernel, & Primon Commit-Before-Challenge)")
    p_cp.add_argument("--seed", type=int, default=20261226)

    p_cv5 = sub.add_parser("compass-v5", help="Run Phase-27 Full Compass Parity Suite (Maple Spectral Double-Centering, Kauri Sigma-Orthogonal MI, & Live Closed-Loop Code Controller)")
    p_cv5.add_argument("--no-kauri", action="store_true", help="Skip 16-bit Kauri gallery loop for fast < 2s smoke runs")

    p_cf = sub.add_parser("compass-frontier", help="Run Phase-28 Compass Frontier Suite (Bare-Metal QEMU Multi-Turn Session, Kauri Auto-OOF + Open-Set, Depth-3/4 Invention, & Q34)")
    p_cf.add_argument("--no-kauri", action="store_true", help="Skip 16-bit Kauri gallery loop for fast smoke runs")
    p_cf.add_argument("--tmp-dir", type=Path, default=None)

    p_cos = sub.add_parser("compass-os", help="Run Phase-29 Unified Compass OS Suite (QEMU Catalytic Dreamer, Multi-LoRA GRH Plate, Quantile Kauri + Zero-Anchor Q34, & Rivals Depth-3)")
    p_cos.add_argument("--no-kauri", action="store_true", help="Skip 16-bit Kauri gallery loop for fast smoke runs")
    p_cos.add_argument("--tmp-dir", type=Path, default=None)

    p_ccv = sub.add_parser("compass-converge", help="Run Phase-30 Cross-Lane Compass Convergence Suite (QEMU DRMR v2 Dream-Steering + 4-Hyp Belief, Kinetic Higher-Order Gate, Zero-Anchor GW Kauri, CatOS O(2d) + QEMU, & Rivals EB + Primon -23)")
    p_ccv.add_argument("--no-kauri", action="store_true", help="Skip real frozen Kauri zero-anchor GW loop for fast smoke runs")
    p_ccv.add_argument("--tmp-dir", type=Path, default=None)

    p_ccg = sub.add_parser("compass-close-gaps", help="Run Phase-31 Compass Gap-Closure Suite (Zero-Label QEMU Self-Heal, Kinetic Promise vs Multi-Deletion, Seeded Kauri-CB Closure, FP64->FP32 Shear Vault + Resolution Gate, & 512-vq Hyperbolic Constellation + Weyl Bank)")
    p_ccg.add_argument("--no-kauri", action="store_true", help="Skip real frozen Kauri-CB seeded phase-transition sweep for fast smoke runs")
    p_ccg.add_argument("--tmp-dir", type=Path, default=None)

    p_chv = sub.add_parser("compass-harvest", help="Run Phase-32 Compass Harvest Suite (Bare-Metal QEMU Retrace + Weft Horizon, Redial Joint Open-Set Gate, Phase-Slabs Polytope + Chisel + Mica Coupled Gauge, & Primon Two-Sided Interval + Overtone Odd-3)")
    p_chv.add_argument("--tmp-dir", type=Path, default=None)

    return p


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        res = inspect_holo(args.path, full_audit=args.full_audit)
    elif args.cmd == "verify":
        res = verify_holo(args.path)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("ok") is True else 1
    elif args.cmd == "scan":
        res = scan_holo_directory(args.root, limit=args.limit)
    elif args.cmd == "diff":
        res = HoloDriveV5.diff_generations(args.path, args.gen_a, args.gen_b)
    elif args.cmd == "diff-weights":
        res = diff_weights(args.path_a, gen_a=args.gen_a, gen_b=args.gen_b, path_b=args.path_b)
    elif args.cmd == "merge":
        res = merge_drives(args.drive_a, args.drive_b, args.out_holo, conflict_policy=args.policy)
    elif args.cmd == "pack-dir":
        drv, res = HoloDriveV5.from_directory(args.src_dir, args.out_holo, max_files=args.max_files)
        drv.close()
    elif args.cmd == "import-v14":
        drv = HoloDriveV5.create(
            args.out_holo, note="v1.4.0 import genesis", compress_codec=resolve_compress_codec(args.codec)
        )
        try:
            res = import_v14_into_v5(drv, args.src)
        finally:
            drv.close()
    elif args.cmd == "import-hfs4":
        drv, res = import_hfs4_into_v5(args.in_hfs4, args.out_v5)
        drv.close()
    elif args.cmd == "import-image":
        drv = HoloDriveV5.create(args.out_v5, note="image import genesis")
        try:
            res = import_image_holo_into_v5(drv, args.in_image_holo)
        finally:
            drv.close()
    elif args.cmd == "pack-safetensors":
        res = pack_safetensors_to_hfs5(
            args.in_safetensors,
            args.out_holo,
            bf16_palette=not args.no_bf16_palette,
            extra_files=args.extra,
            codec=args.codec,
        )
    elif args.cmd == "pack-gguf":
        res = pack_gguf_to_hfs5(
            args.in_gguf,
            args.out_holo,
            bf16_palette=not args.no_bf16_palette,
            codec=args.codec,
        )
    elif args.cmd == "compact":
        res = HoloDriveV5.compact(args.src, out_path=args.out, keep_generations=args.keep_gens)
    elif args.cmd == "xray":
        res = generate_xray_html(args.path, args.out_html, full_audit=not args.no_full_audit)
    elif args.cmd == "doctor":
        res = run_holo_doctor(
            args.root,
            verify_files=not args.no_verify,
            limit=args.limit,
            audit_acg_channels=args.acg,
        )
    elif args.cmd == "qemu-verify":
        res = run_qemu_cartridge_verify(args.path)
    elif args.cmd == "shannon-audit":
        drv, info = HoloDriveV5.mount(args.path, full_audit=False)
        try:
            reports = {}
            for tname in sorted(drv.tensors.keys()):
                if tname.startswith("__sys_index::") or "::g" in tname:
                    continue
                arr = drv.get_tensor_numpy(tname, verify=False, zero_copy=True)
                if arr.ndim >= 2 and arr.size <= 4_194_304:
                    reports[tname] = analyze_shannon_spectrum(arr.real if arr.dtype.kind == "c" else arr)
            res = {"path": str(args.path), "super_root_sha256": info["super_root_sha256"], "tensors": reports}
        finally:
            drv.close()
    elif args.cmd == "spc-pack":
        drv, _ = HoloDriveV5.mount(args.path, full_audit=True)
        try:
            cb = build_spc_codebook(drv)
            cinfo = drv.commit(note="build SPC @H:<sha12> codebook")
            res = {
                "ok": True,
                "path": str(args.path),
                "codebook_sha256": cb["codebook_sha256"],
                "super_root_sha256": cinfo["super_root_sha256"],
                "n_symbols": cb["n_symbols"],
                "total_addressed_raw_bytes": cb["total_addressed_raw_bytes"],
            }
        finally:
            drv.close()
    elif args.cmd == "spc-resolve":
        drv, info = HoloDriveV5.mount(args.path, full_audit=False)
        try:
            raw, entry = spc_resolve_symbol(drv, args.pointer, verify=True)
            res = {
                "ok": True,
                "path": str(args.path),
                "super_root_sha256": info["super_root_sha256"],
                "pointer": args.pointer,
                "entry": entry,
                "verified_bytes": len(raw),
            }
        finally:
            drv.close()
    elif args.cmd == "cond-pack":
        res = pack_conditional_weight_delta(
            args.base_holo,
            args.target_holo,
            args.out_delta_holo,
            sparse_threshold=args.sparse_threshold,
            codec=args.codec,
        )
    elif args.cmd == "cond-reconstruct":
        res = reconstruct_conditional_weight_delta(
            args.base_holo,
            args.delta_holo,
            args.out_target_holo,
            codec=args.codec,
        )
    elif args.cmd == "extents":
        drv, _ = HoloDriveV5.mount(args.path, full_audit=False)
        try:
            exts = drv.export_verified_extents(verify=True, raw_only=args.raw_only)
            res = {"ok": True, "n_extents": len(exts), "extents": {k: v.to_dict() for k, v in exts.items()}}
        finally:
            drv.close()
    elif args.cmd == "shard":
        res = shard_drive_into_constellation(args.src_holo, args.out_dir, max_shard_bytes=args.max_shard_bytes)
    elif args.cmd == "sign":
        res = sign_holo_drive(args.path, args.privkey_pem.read_bytes(), signer_id=args.signer, note=args.note)
    elif args.cmd == "verify-sig":
        res = verify_holo_proof_and_signature(
            args.path,
            args.pubkey_pem.read_bytes(),
            require_proof_bundle=args.require_proof,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("ok") is True else 1
    elif args.cmd == "qemu-rpc":
        res = run_qemu_tape_rpc(args.path, args.commands)
    elif args.cmd == "adelic-audit":
        res = run_two_place_catalytic_killchecks(seed=args.seed)
    elif args.cmd == "acg-census":
        res = run_cross_lane_defect_census(seed=args.seed)
    elif args.cmd == "entropy-height-audit":
        res = run_entropy_primacy_and_two_channel_audit(holo_drive_path=args.path, seed=args.seed)
    elif args.cmd == "synergy-audit":
        res = run_t5_t10_catalytic_synergy_audit(seed=args.seed)
    elif args.cmd == "primon-audit":
        res = run_real_primon_lfunction_mobius_audit(
            blind_period_dir=args.blind_period_dir,
            run_qemu=not args.no_qemu,
        )
    elif args.cmd == "merge-adapters":
        res = merge_holo_adapters_cat0(
            args.base_holo,
            args.specialists,
            args.out_holo,
            codec=args.codec,
        )
    elif args.cmd == "closure-audit":
        res = run_phase13_closure_geometry_suite(n_mc=args.n_mc, seed=args.seed)
        if args.strict:
            st = res["stella_m4_verification_and_amari"]
            pr3 = res["primon_closure_conditioned_audit"]["by_M_bins"][3]["exact_discrete_mod_closure_amari"]
            t5 = res["t5_closure_geometry_meter"]
            m5 = res["catos_v433_m5_basin_geometry"]
            strict_checks = {
                "stella_parity_control_confirmed": bool(st["deepseek_adelic_20261225012106_confirmed"]),
                "stella_extremality_exact": bool(st["extremality_theorem"]["exact"]),
                "primon_m3_extremality_exact": bool(pr3["extremality_theorem_exact"]),
                "primon_m3_significant_beyond_closure": bool(pr3["significant_beyond_closure_geometry"]),
                "t5_all_extremality_checks_passed": bool(t5["all_t5_extremality_checks_passed"]),
                "catos_m5_monotonic_or_skipped": bool(
                    m5.get("skipped", False) or m5.get("strict_monotonic_G_geom_with_lower_violations", False)
                ),
            }
            all_ok = all(strict_checks.values())
            res["strict_anti_shortcut_gate"] = {"ok": all_ok, "checks": strict_checks}
            print(json.dumps(res, indent=2, sort_keys=True))
            return 0 if all_ok else 1
    elif args.cmd == "acg-3axis":
        res = audit_holo_drive_three_axis_acg(args.path, max_tensors=args.max_tensors)
    elif args.cmd == "witness-probe":
        res = run_cross_dimension_m2_to_m6_e3_probe(seed=args.seed)
    elif args.cmd == "witness-index":
        res = index_witness_cartridges(args.root)
    elif args.cmd == "lean-cert":
        res = export_lean_rational_extremality_cert()
    elif args.cmd == "board-brief":
        res = generate_board_brief(witness_pool_dir=args.witness_pool, limit=args.limit)
    elif args.cmd == "atg-audit":
        v434_4 = [0x0, 0x4021, 0x44, 0x820, 0x232, 0x264, 0x888, 0x8AB, 0xC0B, 0x4428, 0x4221, 0x4232]
        sample_mat = [[6, 0, 12], [0, 10, 4], [18, 20, 26], [0, 0, 6]]
        res = {
            "schema": "hfs5.phase15.atg_and_v435_audit.v1",
            "atg_smith_adelic_height": compute_atg_adelic_matrix_height(sample_mat),
            "atg_four_point_plucker_abc": verify_atg_four_point_plucker_abc(),
            "catos_v435_sym5_4of141_autopsy": score_sym5_principal_and_offdiag_minors(v434_4),
            "catos_v435_rank1_kappa3_dichotomy": audit_catos_v435_rank1_kappa3_dichotomy(),
        }
    elif args.cmd == "boundary-law":
        if args.seal_out is not None:
            res = seal_boundary_law_proof_cartridge(
                args.seal_out,
                run_lean=True,
                n_mc=args.n_mc,
            )
        else:
            res = verify_unified_boundary_law(
                run_lean=True,
                n_mc=args.n_mc,
            )
        print(json.dumps(res, indent=2, sort_keys=True))
        lean_ok = bool(
            res.get("lean_verified") is True
            or (res.get("lean_437_formal_core") or {}).get("lean_executed") is True
        )
        return 0 if (res.get("ok") is True and lean_ok) else 1
    elif args.cmd == "compass-3layer":
        res = run_three_layer_support_normalized_compass_benchmark(
            seed=args.seed,
            n_f7_samples=args.n_f7_samples,
            n_track2_seeds=args.n_track2_seeds,
        )
    elif args.cmd == "phase21-strikes":
        res = run_phase21_three_strike_suite(
            seed=args.seed,
            n_arena_seeds=args.n_arena_seeds,
        )
    elif args.cmd == "field-lift-audit":
        res = verify_track1_field_lift_obstruction_suite(
            n_m6_samples=args.n_m6_samples,
            seed=args.seed,
        )
    elif args.cmd == "compass-primon":
        res = run_phase26_compass_primon_suite(seed=args.seed)
    elif args.cmd == "compass-v5":
        res = run_phase27_compass_full_parity_suite(include_kauri=not args.no_kauri)
    elif args.cmd == "compass-frontier":
        import tempfile
        tdir = args.tmp_dir if args.tmp_dir is not None else Path(tempfile.mkdtemp(prefix="holo_compass_frontier_"))
        res = run_phase28_compass_frontier_audit(tdir, include_kauri=not args.no_kauri)
    elif args.cmd == "compass-os":
        import tempfile
        tdir = args.tmp_dir if args.tmp_dir is not None else Path(tempfile.mkdtemp(prefix="holo_compass_os_"))
        res = run_compass_os_suite(tdir, include_kauri=not args.no_kauri)
    elif args.cmd == "compass-converge":
        import tempfile
        tdir = args.tmp_dir if args.tmp_dir is not None else Path(tempfile.mkdtemp(prefix="holo_compass_converge_"))
        res = run_phase30_convergence_suite(tdir, include_kauri=not args.no_kauri)
    elif args.cmd == "compass-close-gaps":
        import tempfile
        tdir = args.tmp_dir if args.tmp_dir is not None else Path(tempfile.mkdtemp(prefix="holo_compass_close_gaps_"))
        res = run_phase31_gap_closure_suite(tdir, include_kauri=not args.no_kauri)
    elif args.cmd == "compass-harvest":
        import tempfile
        tdir = args.tmp_dir if args.tmp_dir is not None else Path(tempfile.mkdtemp(prefix="holo_compass_harvest_"))
        res = run_phase32_compass_harvest_suite(tdir)
    else:
        parser.error(f"Unknown command: {args.cmd}")
        return 2
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(run_cli())
