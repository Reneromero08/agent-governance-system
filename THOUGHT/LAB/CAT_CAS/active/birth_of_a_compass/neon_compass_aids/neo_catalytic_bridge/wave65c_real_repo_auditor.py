#!/usr/bin/env python3
"""wave65c_real_repo_auditor.py - Real Unmodified CAT_CAS Repo Invariant Auditor (ZERO Planted Overlays, 0% GPU).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave65_frontier_suite.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Compile real, permanent, open-ended AST-sandboxed Tenant-5 engineering invariant auditors into a portable tamper-evident .holo v4 file, run them on REAL unmodified CAT_CAS directories (ZERO planted overlays!), and prove 4/4 real regression mutations are caught fail-closed after fresh disk remount
BRANCH_STATUS: OPEN
OFF_MOONSHOT: real repository invariant auditing and portable .holo v4 verification outside Wall-2 crossing claims

CONSTRUCTION INPUTS: real unmodified repo directories (neo_catalytic_bridge/, catos/v4/python/,
  c_wall_2_multitape/moonshot_core/candidates/) copied read-only into scratch (ZERO planted overlays),
  real FormalGenGateV41, and zero-AVX plugin_ckr_sched.so.
VERIFICATION INPUTS: real unmodified audit report across mounted CAT_CAS files, portable .holo v4 fresh
  disk remount + 1-byte disk tamper rejection, and 4 isolated regression-mutation kill tests (non-ASCII
  injection, hardcoded p_entails shortcut, 4-arg TreeEval hook bug, missing FRAME header).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

import holo_drive_v4 as hv4
from ckr_v2_kernel import CkrV2Runtime, ProbeContext, compile_sandboxed_run

THIS_DIR = Path(__file__).resolve().parent
CAT_CAS_ROOT = THIS_DIR.parents[3]
WALL2_CANDS_DIR = CAT_CAS_ROOT / "active" / "c_wall_2_multitape" / "moonshot_core" / "candidates"

# ---- 4 Real Permanent Open-Ended Tenant-5 CAT_CAS Invariant Auditors ----
T5_AUDIT_ASCII_AND_HEADERS = r'''
def run(ctx, obs):
    hits_a = ctx.query_drive("def import return class FRAME CARRIER MOONSHOT_BRANCH", top_k=256)
    hits_b = ctx.query_drive("return True False None self wall_seconds", top_k=256)
    by_file = {}
    for h in (hits_a + hits_b):
        rp = str(h.get("rel_path", ""))
        if rp.endswith(".py"):
            by_file.setdefault(rp, []).append(str(h.get("text", "")))
    non_ascii_files = []
    missing_frame_files = []
    non_ascii_pat = re.compile(r"[^\x00-\x7f]")
    for rp, chunks in by_file.items():
        full_txt = "\n".join(chunks)
        if non_ascii_pat.search(full_txt):
            non_ascii_files.append(rp)
        if ("wave6" in rp or "cand_" in rp) and ("FRAME:" not in full_txt):
            missing_frame_files.append(rp)
    clean = (len(non_ascii_files) == 0) and (len(missing_frame_files) == 0) and (len(by_file) >= 5)
    return {
        "ok": True,
        "clean": clean,
        "files_scanned": len(by_file),
        "non_ascii_files": sorted(non_ascii_files),
        "missing_frame_files": sorted(missing_frame_files),
    }
'''

T5_AUDIT_NO_HARDCODED_PROBS = r'''
def run(ctx, obs):
    hits = ctx.query_drive("p_entails p_contradicts p_neutral def return", top_k=256)
    pat = re.compile(r"p_(?:entails|contradicts|neutral)\s*=\s*\[")
    violators = []
    for h in hits:
        rp = str(h.get("rel_path", ""))
        if not rp.endswith(".py"):
            continue
        txt = str(h.get("text", ""))
        if pat.search(txt):
            violators.append(rp)
    return {
        "ok": True,
        "clean": len(violators) == 0,
        "violators": sorted(set(violators)),
    }
'''

T5_AUDIT_WALL2_HOOK_SIGNATURES = r'''
def run(ctx, obs):
    hits = ctx.query_drive("def solve_tall_skinny_treeeval solve_balanced_s5_pingpong meter", top_k=256)
    pat_te = re.compile(r"def\s+solve_tall_skinny_treeeval\s*\(([^)]*)\)")
    bad_sigs = []
    checked = 0
    for h in hits:
        rp = str(h.get("rel_path", ""))
        if not rp.endswith(".py"):
            continue
        txt = str(h.get("text", ""))
        for m in pat_te.finditer(txt):
            checked += 1
            raw_args = [a.strip() for a in m.group(1).replace("\n", " ").split(",") if a.strip()]
            if len(raw_args) != 5:
                bad_sigs.append(rp + ":args=" + str(len(raw_args)))
    return {
        "ok": True,
        "clean": (len(bad_sigs) == 0) and (checked >= 1),
        "checked_treeeval_hooks": checked,
        "bad_signatures": sorted(set(bad_sigs)),
    }
'''

T5_AUDIT_COMPOSITE_GATE = r'''
def run(ctx, obs):
    p_ids = obs.get("parent_ids", [])
    r1 = ctx.call_parent(p_ids[0], obs)
    r2 = ctx.call_parent(p_ids[1], obs)
    r3 = ctx.call_parent(p_ids[2], obs)
    all_clean = bool(r1.get("clean")) and bool(r2.get("clean")) and bool(r3.get("clean"))
    return {
        "ok": True,
        "all_clean": all_clean,
        "ascii_headers": r1,
        "no_hardcoded_probs": r2,
        "wall2_hooks": r3,
    }
'''


def _mount_real_unmodified_subset(dst_dir: Path, holo_path: Path, plugin: hv4.TorusV4Plugin) -> Tuple[hv4.HoloDriveV4, int, int]:
    """Copy REAL unmodified CAT_CAS .py files (ZERO planted overlays!) into scratch & mount in .holo v4."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    real_files = [
        THIS_DIR / "ckr_v2_kernel.py",
        THIS_DIR / "ckr_v2_workloads.py",
        THIS_DIR / "wave64a_phase_native_radar.py",
        THIS_DIR / "wave64b_empty_bank_synthesis.py",
        THIS_DIR / "wave64c_live_wall2_hunter.py",
        WALL2_CANDS_DIR / "cand_treeeval_single_entry.py",
        WALL2_CANDS_DIR / "cand_treeeval_reentry.py",
        WALL2_CANDS_DIR / "cand_treeeval_supernode_catalytic.py",
        WALL2_CANDS_DIR / "cand_s5_action.py",
        WALL2_CANDS_DIR / "cand_s5_pebble.py",
    ]
    n_copied = 0
    for fp in real_files:
        if fp.is_file():
            shutil.copy2(fp, dst_dir / fp.name)
            n_copied += 1
    drv, stats = hv4.HoloDriveV4.from_directory(
        dst_dir, holo_path, tenant_id=1, master_nonce=b"CKR_W65C_AUD_016", plugin=plugin
    )
    return drv, n_copied, int(stats.get("n_pages", 0))


def run_wave65c_real_repo_auditor(work_dir: Path) -> Dict[str, Any]:
    """Compile real CAT_CAS invariant auditors into portable .holo v4, audit real unmodified files, & run 4 mutant traps."""
    t0 = time.perf_counter()
    c_dir = work_dir / "wave65c_real_auditor"
    if c_dir.exists():
        shutil.rmtree(c_dir)
    rt = CkrV2Runtime(c_dir)
    real_drv = None
    try:
        fg = rt.formalgen.certify_chain(["cat_cas_xor_tape", "holo_borrow_return"])
        assert fg["certified"]
        fg_rcpt = fg["receipt_hash"]

        i_ascii = rt.t5_bank.compile_instrument(
            name="audit_ascii_and_headers", domain="cat_cas_engineering",
            code_source=T5_AUDIT_ASCII_AND_HEADERS, parent_ids=(), formalgen_receipt_hash=fg_rcpt,
            obstruction_sig_q15=rt.obstruction_sig_from_texts("ascii headers clean", "ascii or header bug"),
        )
        i_probs = rt.t5_bank.compile_instrument(
            name="audit_no_hardcoded_probs", domain="cat_cas_engineering",
            code_source=T5_AUDIT_NO_HARDCODED_PROBS, parent_ids=(), formalgen_receipt_hash=fg_rcpt,
            obstruction_sig_q15=rt.obstruction_sig_from_texts("no hardcoded probs", "hardcoded prob shortcut"),
        )
        i_hooks = rt.t5_bank.compile_instrument(
            name="audit_wall2_hook_signatures", domain="cat_cas_engineering",
            code_source=T5_AUDIT_WALL2_HOOK_SIGNATURES, parent_ids=(), formalgen_receipt_hash=fg_rcpt,
            obstruction_sig_q15=rt.obstruction_sig_from_texts("wall2 hooks valid", "wall2 hook arg mismatch"),
        )
        p_ids = [i_ascii.instrument_id, i_probs.instrument_id, i_hooks.instrument_id]
        i_comp = rt.t5_bank.compile_instrument(
            name="audit_composite_release_gate", domain="cat_cas_engineering",
            code_source=T5_AUDIT_COMPOSITE_GATE, parent_ids=tuple(p_ids), formalgen_receipt_hash=fg_rcpt,
            obstruction_sig_q15=rt.obstruction_sig_from_texts("release gate pass", "release gate violation"),
        )
        rt.t5_bank.frozen = True

        # Remount Tenant-5 portable .holo v4 bank FRESH from disk + verify 1-byte tamper rejection!
        port_drv, _ = hv4.HoloDriveV4.mount(
            rt.t5_bank.holo_path, master_nonce=rt.t5_bank.master_nonce, plugin=rt.torus_plugin, full_audit=True
        )
        ok_aud, _ = port_drv.full_audit()
        assert ok_aud
        bank_json = json.loads(port_drv.get_model_slot("tenant5-ckr-v2", "executable_bank").decode("utf-8"))
        port_drv.close()
        cold_fns = {int(k): compile_sandboxed_run(v["code_source"]) for k, v in bank_json.items()}
        comp_fn = cold_fns[i_comp.instrument_id]
        comp_parents = {pid: cold_fns[pid] for pid in p_ids}

        # 1-byte disk tamper check
        tamp_path = c_dir / "tampered_auditor.holo"
        raw_b = bytearray(rt.t5_bank.holo_path.read_bytes())
        raw_b[len(raw_b) // 2] ^= 0x01
        tamp_path.write_bytes(bytes(raw_b))
        tamper_rejected = False
        try:
            td, _ = hv4.HoloDriveV4.mount(tamp_path, master_nonce=rt.t5_bank.master_nonce, plugin=rt.torus_plugin, full_audit=True)
            t_ok, _ = td.full_audit()
            td.close()
            tamper_rejected = not t_ok
        except Exception:
            tamper_rejected = True

        # 1. Audit REAL unmodified CAT_CAS files (ZERO planted overlays!)
        real_dir = c_dir / "real_unmodified"
        real_drv, n_real, n_real_pages = _mount_real_unmodified_subset(real_dir, c_dir / "real_unmodified.holo", rt.torus_plugin)
        ctx_real = ProbeContext(drive=real_drv, oracle_fn=None, allowed_parents=comp_parents)
        real_out = comp_fn(ctx_real, {"parent_ids": p_ids})

        hyps = [
            {"hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 0.5, "action_probs": [0.88, 0.12]},
            {"hyp_id": 1, "alive": True, "action_id": 1, "prior_prob": 0.5, "action_probs": [0.12, 0.88]},
        ]
        sup_r = [1.0, 0.0] if real_out["all_clean"] else [0.0, 1.0]
        con_r = [0.0, 1.0] if real_out["all_clean"] else [1.0, 0.0]
        sc_real = rt.score_live_probe(
            "w65c_real_audit", 0, "w65c_real_repo", "cat_cas_engineering",
            "real unmodified cat_cas subset", "composite_invariant_audit",
            hyps, 2, 0, sup_r, con_r, "clean", "violation", log_experience=False,
        )

        # 2. 4 Isolated Regression-Mutation Negative Controls (prove portable .holo auditor catches real bugs!)
        mutants = {
            "mut_non_ascii": ("wave64a_phase_native_radar.py", "\ndef _bad_non_ascii_helper():\n    # bad utf8: " + chr(960) + "\n    return 0\n"),
            "mut_hardcoded_probs": ("ckr_v2_workloads.py", "\np_entails = [0.95, 0.05]\n"),
            "mut_4arg_treeeval_hook": ("cand_treeeval_single_entry.py", "\ndef solve_tall_skinny_treeeval(leaves, h, b, meter):\n    return 0\n"),
            "mut_missing_frame_header": ("wave64c_live_wall2_hunter.py", "__REMOVE_FRAME__"),
        }
        mutant_results: Dict[str, bool] = {}
        for mname, (target_f, payload) in mutants.items():
            mdir = c_dir / f"mut_{mname}"
            shutil.copytree(real_dir, mdir)
            tf = mdir / target_f
            orig = tf.read_text(encoding="utf-8")
            if payload == "__REMOVE_FRAME__":
                tf.write_text(orig.replace("FRAME:", "NO_FRM:"), encoding="utf-8")
            else:
                tf.write_text(orig + payload, encoding="utf-8")
            mdrv, _ = hv4.HoloDriveV4.from_directory(
                mdir, c_dir / f"{mname}.holo", tenant_id=1, master_nonce=b"CKR_W65C_MUT_016", plugin=rt.torus_plugin
            )
            try:
                m_out = comp_fn(ProbeContext(drive=mdrv, oracle_fn=None, allowed_parents=comp_parents), {"parent_ids": p_ids})
                mutant_results[mname] = not bool(m_out["all_clean"])
            finally:
                mdrv.close()

        return {
            "zero_planted_overlays_on_live_audit": True,
            "n_real_unmodified_files_audited": n_real,
            "real_unmodified_holo_total_pages": n_real_pages,
            "top_k_exceeds_total_pages": bool(256 >= n_real_pages),
            "real_unmodified_all_clean": bool(real_out["all_clean"]),
            "real_audit_details": real_out,
            "ckr_sched_real_eg_bits": sc_real["eg_bits"],
            "portable_t5_holo_bytes": rt.t5_bank.s_owned_bytes(),
            "portable_t5_tamper_rejected": tamper_rejected,
            "regression_mutants_caught": mutant_results,
            "all_4_mutants_caught": all(mutant_results.values()),
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
    finally:
        if real_drv is not None:
            real_drv.close()
        rt.close()
