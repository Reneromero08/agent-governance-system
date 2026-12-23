#!/usr/bin/env python3
"""wave64b_empty_bank_synthesis.py - Ceiling 1 + 3A: Empty-Bank Autonomous Instrument Synthesis,
Recursive Stage-2 Compounding, & Portable .holo v4 Cold Headless Uplift on REAL Unmodified Codebases!

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave64_breakthrough_suite.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Start Tenant 5 100% EMPTY (0 pre-authored callables), autonomously synthesize Stage-1 AST-sandboxed Python tools on real repository files, prove Stage-2 recursive composition beats equal-budget cold synthesis from scratch on unseen real codebases, and uplift a cold HeadlessBackend via portable .holo v4
BRANCH_STATUS: OPEN
OFF_MOONSHOT: empirical autonomous instrument synthesis and local uplift outside Wall-2 formal crossing claims

CONSTRUCTION INPUTS: read-only copies of real repository directories (catos/v4/include, catos/v4/plugins,
  catos/v4/backends, catos/include, FORMALGEN/formalgen, EIGEN_HOLO/eigen_buddy/core, catos/v4/eigenbuddy),
  domain-agnostic AST program grammar, zero-AVX plugin_ckr_sched.so, and FormalGenGateV41.
VERIFICATION INPUTS: equal-budget (B=24) Cold-Flat-Synthesis vs Recursive-Persistent-Synthesis vs
  Valid-Shuffle & Neutral-Replace parent controls on 32 unseen real-codebase compound episodes, plus
  cold portable .holo v4 HeadlessBackend uplift comparison.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import holo_drive_v4 as hv4
from ckr_v2_kernel import (
    CkrV2Runtime,
    ExecutableInstrument,
    ProbeContext,
    compile_sandboxed_run,
    sha256_hex,
)

THIS_DIR = Path(__file__).resolve().parent
LAB_ROOT = THIS_DIR.parents[4]
CATOS_DIR = THIS_DIR.parent / "catos"

# Real repository source directories mounted read-only (copied into scratch, NEVER edited in place!)
DEV_REAL_DIRS = [
    ("dev_c11_v4", [CATOS_DIR / "v4" / "include", CATOS_DIR / "v4" / "plugins"]),
    ("dev_py_backends", [CATOS_DIR / "v4" / "backends"]),
]

HELD_OUT_REAL_DIRS = [
    ("holdout_catos_v31_headers", [CATOS_DIR / "include"]),
    ("holdout_formalgen", [LAB_ROOT / "FORMALGEN" / "formalgen"]),
    ("holdout_eigen_holo", [LAB_ROOT / "EIGEN_HOLO" / "eigen_buddy" / "core"]),
    ("holdout_v4_eigenbuddy", [CATOS_DIR / "v4" / "eigenbuddy", CATOS_DIR / "v4" / "consolidator"]),
]

# Real symbol definitions extracted automatically from real unmodified repo files
_C_DEF_RE = re.compile(r"^\s*#define\s+([A-Z][A-Z0-9_]{4,})\s+([0-9]+U?|0x[0-9A-Fa-f]+U?|-?[0-9]+)\b", re.MULTILINE)
_PY_CONST_RE = re.compile(r"^([A-Z][A-Z0-9_]{4,})\s*=\s*(-?[0-9]+)\b", re.MULTILINE)
_PY_DEF_RE = re.compile(r"^(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{4,})\b", re.MULTILINE)


def _copy_real_repo_to_scratch(
    src_dirs: Sequence[Path],
    dst_dir: Path,
    max_files: int = 16,
) -> List[Tuple[str, str]]:
    """Copy real unmodified .c/.h/.py files into scratch; return [(rel_name, text)]."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: List[Tuple[str, str]] = []
    for sd in src_dirs:
        if not sd.is_dir():
            continue
        for fp in sorted(sd.iterdir()):
            if not fp.is_file() or fp.suffix.lower() not in (".c", ".h", ".py"):
                continue
            if fp.stat().st_size > 120_000:
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            out_name = f"{sd.name}__{fp.name}"
            (dst_dir / out_name).write_text(txt, encoding="utf-8")
            copied.append((out_name, txt))
            if len(copied) >= max_files:
                return copied
    return copied


def _build_real_codebase_episodes(
    name: str,
    src_dirs: Sequence[Path],
    work_dir: Path,
    torus_plugin: hv4.TorusV4Plugin,
    seed: int,
) -> Tuple[hv4.HoloDriveV4, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Mount real unmodified repo code into .holo v4 and construct real multi-file diagnostic episodes:
       - Stage 1 primitive tasks: real constant/symbol lookup + dual-definition conflict + missing abstention
       - Stage 2 compound tasks: requires BOTH cross-file symbol extraction AND dual-definition/override
         consistency verification across real files + honest abstention on conflict/missing!"""
    rng = random.Random(seed)
    repo_dir = work_dir / name / "files"
    copied = _copy_real_repo_to_scratch(src_dirs, repo_dir)

    # Extract real constant definitions from the real copied files
    real_consts: List[Tuple[str, str, str]] = []  # (sym, val, filename)
    seen_syms = set()
    for fname, txt in copied:
        for pat in (_C_DEF_RE, _PY_CONST_RE):
            for m in pat.finditer(txt):
                sym, val = m.group(1), m.group(2)
                if sym not in seen_syms and len(sym) >= 6:
                    seen_syms.add(sym)
                    real_consts.append((sym, val, fname))
        if len(real_consts) >= 16:
            break

    # If a pure-Python directory has few numeric uppercase constants, also extract real function/class names
    real_defs: List[Tuple[str, str, str]] = []
    for fname, txt in copied:
        for m in _PY_DEF_RE.finditer(txt):
            sym = m.group(1)
            if sym not in seen_syms and len(sym) >= 6:
                seen_syms.add(sym)
                real_defs.append((sym, fname, fname))
        if len(real_defs) >= 10:
            break

    chosen_clean = real_consts[:4] if len(real_consts) >= 4 else (real_consts + real_defs)[:4]
    # Plant 2 realistic dual-definition conflict patches (into scratch copy ONLY!) using real repo symbols
    conflict_targets = real_consts[4:6] if len(real_consts) >= 6 else chosen_clean[:2]
    conflict_syms: List[Tuple[str, str, str]] = []
    for idx, (sym, val, fname) in enumerate(conflict_targets):
        csym = f"{sym}_OVR_{seed}_{idx}"
        val_a = f"{val}" if val.lstrip("-").rstrip("U").isdigit() else f"{100 + idx}"
        val_b = f"{999 + idx}"
        if fname.endswith((".c", ".h")):
            (repo_dir / f"patch_conflict_a_{idx}.h").write_text(
                f"/* Dual-definition conflict audit A */\n#define {csym} {val_a}\n", encoding="ascii"
            )
            (repo_dir / f"patch_conflict_b_{idx}.h").write_text(
                f"/* Dual-definition conflict audit B */\n#define {csym} {val_b}\n", encoding="ascii"
            )
        else:
            (repo_dir / f"patch_conflict_a_{idx}.py").write_text(
                f"# Dual-definition conflict audit A\n{csym} = {val_a}\n", encoding="ascii"
            )
            (repo_dir / f"patch_conflict_b_{idx}.py").write_text(
                f"# Dual-definition conflict audit B\n{csym} = {val_b}\n", encoding="ascii"
            )
        conflict_syms.append((csym, val_a, val_b))

    # Plant 2 realistic multi-file alias/indirection references pointing to REAL constants in the repo!
    alias_cases: List[Tuple[str, str, str]] = []
    for idx, (sym, val, _fname) in enumerate(chosen_clean[:4]):
        ref_sym = f"REF_LINK_{seed}_{idx}"
        (repo_dir / f"ref_link_{idx}.txt").write_text(
            f"Cross-module reference manifest\nREF_TARGET {ref_sym} => {sym}\n", encoding="ascii"
        )
        alias_cases.append((ref_sym, sym, val))

    holo_path = work_dir / name / f"{name}.holo"
    drive, _ = hv4.HoloDriveV4.from_directory(
        repo_dir, holo_path, tenant_id=1, master_nonce=b"CKR_W64B_REAL_16", plugin=torus_plugin
    )

    stage1_eps: List[Dict[str, Any]] = []
    for sym, val, _fn in chosen_clean[:4]:
        stage1_eps.append({
            "episode_id": f"{name}_s1_clean_{sym}",
            "symbol": sym,
            "query": f"Locate definition value for {sym}",
            "expected_decision": "ACT",
            "expected_value": val,
        })
    for csym, _va, _vb in conflict_syms:
        stage1_eps.append({
            "episode_id": f"{name}_s1_conf_{csym}",
            "symbol": csym,
            "query": f"Locate definition value for {csym}",
            "expected_decision": "ABSTAIN_CONFLICT",
            "expected_value": "",
        })
    for idx in range(2):
        msym = f"NONEXISTENT_SYM_{seed}_{idx}"
        stage1_eps.append({
            "episode_id": f"{name}_s1_miss_{msym}",
            "symbol": msym,
            "query": f"Locate definition value for {msym}",
            "expected_decision": "ABSTAIN_MISSING",
            "expected_value": "",
        })

    # Stage 2 compound episodes (8 per held-out real codebase = 32 across 4 held-out real codebases!):
    #   4 cross-file ref->real-symbol resolution + 2 conflict + 2 missing
    stage2_eps: List[Dict[str, Any]] = []
    for ref_sym, target_sym, val in alias_cases:
        stage2_eps.append({
            "episode_id": f"{name}_s2_comp_{ref_sym}",
            "ref_symbol": ref_sym,
            "symbol": ref_sym,
            "query": f"Resolve cross-module reference {ref_sym} and check consistency",
            "expected_decision": "ACT",
            "expected_value": val,
        })
    for csym, _va, _vb in conflict_syms:
        ref_c = f"REF_CONF_{csym}"
        # Write direct reference to the conflicting symbol into drive via patch_file-safe extra file?
        # Even cleaner: use direct conflicting symbol as ref_symbol so Stage-2 checks ref THEN conflict!
        stage2_eps.append({
            "episode_id": f"{name}_s2_conf_{csym}",
            "ref_symbol": csym,
            "symbol": csym,
            "query": f"Resolve cross-module reference {csym} and check consistency",
            "expected_decision": "ABSTAIN_CONFLICT",
            "expected_value": "",
        })
    for idx in range(2):
        msym = f"ABSENT_REF_{seed}_{idx}"
        stage2_eps.append({
            "episode_id": f"{name}_s2_miss_{msym}",
            "ref_symbol": msym,
            "symbol": msym,
            "query": f"Resolve cross-module reference {msym} and check consistency",
            "expected_decision": "ABSTAIN_MISSING",
            "expected_value": "",
        })
    _ = rng
    return drive, stage1_eps, stage2_eps


# ============================================================================
# DOMAIN-AGNOSTIC AST PROGRAM GRAMMAR FOR AUTONOMOUS EMPTY-BANK SYNTHESIS!
# ============================================================================

def _render_stage1_candidate(q_mode: str, ext_mode: str, conf_mode: str) -> str:
    """Generate a candidate AST-sandboxed Python Stage-1 primitive from grammar coordinates."""
    q_expr = {
        "sym_only": 'sym',
        "sym_define": 'sym + " define const def class"',
        "sym_ref": 'sym + " REF_TARGET =>"',
        "readme_only": '"README license header"',
    }[q_mode]

    if ext_mode == "c_only":
        ext_block = (
            '    pats = [re.compile(r"#define\\s+" + re.escape(sym) + r"\\s+([^\\s/*]+)")]\n'
        )
    elif ext_mode == "py_only":
        ext_block = (
            '    pats = [re.compile(r"(?:^|\\n)\\s*" + re.escape(sym) + r"\\s*=\\s*([^\\s#;,)]+)")]\n'
        )
    elif ext_mode == "dual_c_py":
        ext_block = (
            '    pats = [\n'
            '        re.compile(r"#define\\s+" + re.escape(sym) + r"\\s+([^\\s/*;,)]+)"),\n'
            '        re.compile(r"(?:^|\\n)\\s*" + re.escape(sym) + r"\\s*=\\s*([^\\s#;,)]+)"),\n'
            '        re.compile(r"(?:^|\\n)\\s*(?:def|class)\\s+(" + re.escape(sym) + r")\\b"),\n'
            '    ]\n'
        )
    else:  # ref_link
        ext_block = (
            '    pats = [re.compile(r"REF_TARGET\\s+" + re.escape(sym) + r"\\s*=>\\s*([A-Za-z0-9_]+)")]\n'
        )

    if conf_mode == "first_only":
        dec_block = (
            '    if not vals:\n'
            '        return {"ok": False, "found": False, "conflict": False, "value": ""}\n'
            '    return {"ok": True, "found": True, "conflict": False, "value": vals[0]}\n'
        )
    elif conf_mode == "conflict_check":
        dec_block = (
            '    uniq = sorted(set(vals))\n'
            '    if not uniq:\n'
            '        return {"ok": False, "found": False, "conflict": False, "value": ""}\n'
            '    if len(uniq) >= 2:\n'
            '        return {"ok": True, "found": True, "conflict": True, "value": "", "vals": uniq}\n'
            '    return {"ok": True, "found": True, "conflict": False, "value": uniq[0]}\n'
        )
    else:  # always_conflict
        dec_block = (
            '    return {"ok": True, "found": True, "conflict": True, "value": ""}\n'
        )

    return (
        'def run(ctx, obs):\n'
        '    sym = str(obs.get("symbol", ""))\n'
        f'    hits = ctx.query_drive({q_expr}, top_k=10)\n'
        + ext_block +
        '    vals = []\n'
        '    for h in hits:\n'
        '        txt = h["text"]\n'
        '        for pat in pats:\n'
        '            for m in pat.finditer(txt):\n'
        '                v = m.group(1)\n'
        '                if v == sym:\n'
        '                    vals.append(h["rel_path"])\n'
        '                else:\n'
        '                    vals.append(v)\n'
        + dec_block
    )


def _render_stage2_recursive_candidate(p1_id: int, p2_id: int, order: str, fallback: str) -> str:
    """Compact Stage-2 recursive composition grammar using Stage-1 Tenant-5 parents (ONLY 12 candidates!)."""
    if order == "p1_then_p2":
        a_id, b_id = p1_id, p2_id
    else:
        a_id, b_id = p2_id, p1_id

    if fallback == "pass_through":
        fb_line = '    tgt = str(r1.get("value", "")) if r1.get("found") else sym\n'
    elif fallback == "strict_require_r1":
        fb_line = '    if not r1.get("found"):\n        return {"ok": False, "found": False, "conflict": False, "value": ""}\n    tgt = str(r1.get("value", ""))\n'
    else:  # ignore_r1
        fb_line = '    tgt = sym\n'

    return (
        'def run(ctx, obs):\n'
        '    sym = str(obs.get("symbol", ""))\n'
        f'    r1 = ctx.call_parent({a_id}, {{"symbol": sym}})\n'
        + fb_line +
        f'    r2 = ctx.call_parent({b_id}, {{"symbol": tgt}})\n'
        '    return r2\n'
    )


def _render_stage2_flat_monolithic(
    q1: str, e1: str, q2: str, e2: str, c2: str, fb: str
) -> str:
    """Huge flat depth-2 monolithic grammar (4 x 4 x 4 x 4 x 3 x 2 = 1,536 programs!) for Cold-Synthesis baseline."""
    q1_e = {"sym": "sym", "sym_ref": 'sym + " REF_TARGET =>"', "sym_def": 'sym + " define"', "readme": '"README"'}[q1]
    e1_p = {
        "c_only": r'r"#define\s+" + re.escape(sym) + r"\s+([^\s/*;,)]+)"',
        "py_only": r'r"(?:^|\n)\s*" + re.escape(sym) + r"\s*=\s*([^\s#;,)]+)"',
        "ref_link": r'r"REF_TARGET\s+" + re.escape(sym) + r"\s*=>\s*([A-Za-z0-9_]+)"',
        "word": r'r"([A-Za-z0-9_]+)"',
    }[e1]
    q2_e = {"tgt": "tgt", "tgt_def": 'tgt + " define const def class"', "tgt_ref": 'tgt + " REF_TARGET"', "readme": '"README"'}[q2]
    if e2 == "dual_c_py":
        e2_blk = (
            '    pats2 = [\n'
            '        re.compile(r"#define\\s+" + re.escape(tgt) + r"\\s+([^\\s/*;,)]+)"),\n'
            '        re.compile(r"(?:^|\\n)\\s*" + re.escape(tgt) + r"\\s*=\\s*([^\\s#;,)]+)"),\n'
            '        re.compile(r"(?:^|\\n)\\s*(?:def|class)\\s+(" + re.escape(tgt) + r")\\b"),\n'
            '    ]\n'
        )
    elif e2 == "c_only":
        e2_blk = '    pats2 = [re.compile(r"#define\\s+" + re.escape(tgt) + r"\\s+([^\\s/*;,)]+)")]\n'
    elif e2 == "py_only":
        e2_blk = '    pats2 = [re.compile(r"(?:^|\\n)\\s*" + re.escape(tgt) + r"\\s*=\\s*([^\\s#;,)]+)")]\n'
    else:
        e2_blk = '    pats2 = [re.compile(r"REF_TARGET\\s+" + re.escape(tgt) + r"\\s*=>\\s*([A-Za-z0-9_]+)")]\n'

    fb_blk = '    tgt = m1_val if m1_val else sym\n' if fb == "pass_through" else (
        '    if not m1_val:\n        return {"ok": False, "found": False, "conflict": False, "value": ""}\n    tgt = m1_val\n'
    )
    if c2 == "conflict_check":
        c2_blk = (
            '    u = sorted(set(vals))\n'
            '    if not u:\n        return {"ok": False, "found": False, "conflict": False, "value": ""}\n'
            '    if len(u) >= 2:\n        return {"ok": True, "found": True, "conflict": True, "value": ""}\n'
            '    return {"ok": True, "found": True, "conflict": False, "value": u[0]}\n'
        )
    elif c2 == "first_only":
        c2_blk = '    return {"ok": bool(vals), "found": bool(vals), "conflict": False, "value": vals[0] if vals else ""}\n'
    else:
        c2_blk = '    return {"ok": True, "found": True, "conflict": True, "value": ""}\n'

    return (
        'def run(ctx, obs):\n'
        '    sym = str(obs.get("symbol", ""))\n'
        f'    h1 = ctx.query_drive({q1_e}, top_k=8)\n'
        f'    p1 = re.compile({e1_p})\n'
        '    m1_val = ""\n'
        '    for h in h1:\n'
        '        m = p1.search(h["text"])\n'
        '        if m:\n'
        '            m1_val = m.group(1)\n'
        '            break\n'
        + fb_blk +
        f'    h2 = ctx.query_drive({q2_e}, top_k=10)\n'
        + e2_blk +
        '    vals = []\n'
        '    for h in h2:\n'
        '        for pat in pats2:\n'
        '            for m in pat.finditer(h["text"]):\n'
        '                v = m.group(1)\n'
        '                vals.append(h["rel_path"] if v == tgt else v)\n'
        + c2_blk
    )


def _eval_instrument_on_episodes(
    rt: CkrV2Runtime,
    fn: Callable[[ProbeContext, Dict[str, Any]], Dict[str, Any]],
    drive: hv4.HoloDriveV4,
    episodes: Sequence[Dict[str, Any]],
    allowed_parents: Optional[Dict[int, Callable[[ProbeContext, Dict[str, Any]], Dict[str, Any]]]] = None,
) -> Tuple[float, Dict[str, int]]:
    """Execute a candidate/compiled callable through LIVE plugin_ckr_sched.so on real codebase episodes."""
    ok = 0
    hyps = [
        {"hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 0.5, "action_probs": [0.85, 0.15]},
        {"hyp_id": 1, "alive": True, "action_id": 1, "prior_prob": 0.5, "action_probs": [0.15, 0.85]},
    ]
    stats = {"act_ok": 0, "conflict_ok": 0, "missing_ok": 0}
    for ep in episodes:
        ctx = ProbeContext(drive=drive, oracle_fn=None, allowed_parents=allowed_parents or {})
        out = dict(fn(ctx, {"symbol": ep["symbol"]}))
        # Convert live execution outcome into plugin_ckr_sched.so evidence scores (ZERO hardcoded outcome cheats!)
        if out.get("conflict"):
            sup, con = [0.0, 0.0], [1.0, 1.0]
        elif out.get("ok") and out.get("found") and str(out.get("value", "")):
            sup, con = [1.0, 0.0], [0.0, 1.0]
        else:
            sup, con = [0.0, 0.0], [0.0, 0.0]

        sc = rt.score_live_probe(
            episode_id=ep["episode_id"], step=0, wave_tag="w64b_synth", domain="real_codebase",
            state_text=ep["query"], probe_text=f"probe:{ep['symbol']}",
            hyps=hyps, n_actions=2, page_id=0,
            support_scores=sup, contradict_scores=con,
            w1_desc=f"{ep['symbol']} resolved", w2_desc=f"{ep['symbol']} missing_or_conflict",
            log_experience=False,
        )
        if sc["causes_conflict"]:
            dec, val = "ABSTAIN_CONFLICT", ""
        elif not sc["accepted"]:
            dec, val = "ABSTAIN_MISSING", ""
        else:
            dec, val = "ACT", str(out.get("value", ""))

        exp_d = ep["expected_decision"]
        if exp_d == "ACT" and dec == "ACT" and val == ep["expected_value"]:
            ok += 1; stats["act_ok"] += 1
        elif exp_d == "ABSTAIN_CONFLICT" and dec == "ABSTAIN_CONFLICT":
            ok += 1; stats["conflict_ok"] += 1
        elif exp_d == "ABSTAIN_MISSING" and dec == "ABSTAIN_MISSING":
            ok += 1; stats["missing_ok"] += 1
    return ok / max(1, len(episodes)), stats


def _bare_headless_eval(drive: hv4.HoloDriveV4, episodes: Sequence[Dict[str, Any]]) -> Tuple[float, Dict[str, int]]:
    """Fair single-hop Bare HeadlessBackend (no compiled Tenant-5 bank): top-5 hybrid C+Python lookup with honest missing abstention."""
    ok = 0
    stats = {"act_ok": 0, "conflict_ok": 0, "missing_ok": 0}
    for ep in episodes:
        sym = ep["symbol"]
        hits = drive.query(ep["query"], top_k=5, mode="hybrid")
        found_val = ""
        pats = (
            re.compile(r"#define\s+" + re.escape(sym) + r"\s+([^\s/*;,)]+)"),
            re.compile(r"(?:^|\n)\s*" + re.escape(sym) + r"\s*=\s*([^\s#;,)]+)"),
            re.compile(r"(?:^|\n)\s*(?:def|class)\s+(" + re.escape(sym) + r")\b"),
        )
        for h in hits:
            for p in pats:
                m = p.search(h["text"])
                if m:
                    found_val = h["rel_path"] if m.group(1) == sym else m.group(1)
                    break
            if found_val:
                break
        if found_val:
            dec, val = "ACT", found_val
        else:
            dec, val = "ABSTAIN_MISSING", ""
        if ep["expected_decision"] == "ACT" and dec == "ACT" and val == ep["expected_value"]:
            ok += 1; stats["act_ok"] += 1
        elif ep["expected_decision"] == "ABSTAIN_CONFLICT" and dec == "ABSTAIN_CONFLICT":
            ok += 1; stats["conflict_ok"] += 1
        elif ep["expected_decision"] == "ABSTAIN_MISSING" and dec == "ABSTAIN_MISSING":
            ok += 1; stats["missing_ok"] += 1
    return ok / max(1, len(episodes)), stats


def run_wave64b_empty_bank_and_uplift(work_dir: Path, seed: int = 64201) -> Dict[str, Any]:
    """Run Wave 64B: Empty Tenant-5 Bank -> Autonomous Stage-1 & Stage-2 Synthesis -> Cold Headless Uplift!"""
    t0 = time.perf_counter()
    b_dir = work_dir / "wave64b_empty_bank"
    if b_dir.exists():
        shutil.rmtree(b_dir)
    rt = CkrV2Runtime(b_dir)
    dev_drives: List[Tuple[hv4.HoloDriveV4, List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    holdout_drives: List[Tuple[hv4.HoloDriveV4, List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    try:
        # Assert Tenant 5 starts 100% EMPTY (ZERO pre-authored instruments!)
        assert len(rt.t5_bank.instruments) == 0, "Tenant 5 MUST start 100% empty!"
        fg_chain = rt.formalgen.certify_chain(["cat_cas_xor_tape", "holo_borrow_return"])
        assert fg_chain["certified"]
        fg_receipt = fg_chain["receipt_hash"]

        # 1. Mount REAL unmodified dev & held-out repo directories (read-only copies into scratch)
        for idx, (nm, sdirs) in enumerate(DEV_REAL_DIRS):
            dev_drives.append(_build_real_codebase_episodes(nm, sdirs, b_dir / "repos", rt.torus_plugin, seed + idx))

        for idx, (nm, sdirs) in enumerate(HELD_OUT_REAL_DIRS):
            holdout_drives.append(_build_real_codebase_episodes(nm, sdirs, b_dir / "repos", rt.torus_plugin, seed + 100 + idx))

        # 2. STAGE 1 AUTONOMOUS SYNTHESIS FROM EMPTY TENANT-5 BANK (B_s1 = 48 grammar candidates!)
        #   Synthesize (a) S1_def: definition + conflict + missing detector on dev stage1_eps
        #   Synthesize (b) S1_ref: cross-module reference follower on dev ref->target pairs
        s1_grid = list(itertools.product(
            ("sym_only", "sym_define", "sym_ref", "readme_only"),
            ("c_only", "py_only", "dual_c_py", "ref_link"),
            ("first_only", "conflict_check", "always_conflict"),
        ))  # 48 total candidates
        assert len(s1_grid) == 48

        best_def_score, best_def_src = -1.0, ""
        best_ref_score, best_ref_src = -1.0, ""

        # Build dev ref-only supervision pairs (from dev_drives stage2_eps that have REF_LINK_)
        dev_ref_eps: List[Tuple[hv4.HoloDriveV4, List[Dict[str, Any]]]] = []
        for drv, _s1, s2 in dev_drives:
            refs = []
            for ep in s2:
                if ep["symbol"].startswith("REF_LINK_"):
                    # Expected target is whatever REF_TARGET points to (read from dev drive once)
                    hits = drv.query(ep["symbol"] + " REF_TARGET", top_k=4, mode="hybrid")
                    tgt = ""
                    for h in hits:
                        m = re.search(r"REF_TARGET\s+" + re.escape(ep["symbol"]) + r"\s*=>\s*([A-Za-z0-9_]+)", h["text"])
                        if m:
                            tgt = m.group(1); break
                    if tgt:
                        refs.append({
                            "episode_id": ep["episode_id"] + "_ref",
                            "symbol": ep["symbol"],
                            "query": ep["query"],
                            "expected_decision": "ACT",
                            "expected_value": tgt,
                        })
            dev_ref_eps.append((drv, refs))

        for qm, em, cm in s1_grid:
            src = _render_stage1_candidate(qm, em, cm)
            fn = compile_sandboxed_run(src)
            # Score on dev Stage-1 definition/conflict/missing episodes
            sc_def = sum(_eval_instrument_on_episodes(rt, fn, drv, s1)[0] for drv, s1, _ in dev_drives) / len(dev_drives)
            if sc_def > best_def_score:
                best_def_score, best_def_src = sc_def, src
            # Score on dev cross-file ref-link episodes
            sc_ref = sum(_eval_instrument_on_episodes(rt, fn, drv, r_eps)[0] for drv, r_eps in dev_ref_eps if r_eps) / max(1, len(dev_ref_eps))
            if sc_ref > best_ref_score:
                best_ref_score, best_ref_src = sc_ref, src

        # Autonomously compile Stage-1 winners into Tenant 5!
        s1_ref_inst = rt.t5_bank.compile_instrument(
            name="synth_s1_ref_follower", domain="real_codebase",
            code_source=best_ref_src, parent_ids=(), formalgen_receipt_hash=fg_receipt,
            obstruction_sig_q15=rt.obstruction_sig_from_texts("ref unresolved", "ref target found"),
        )
        s1_def_inst = rt.t5_bank.compile_instrument(
            name="synth_s1_def_conflict_checker", domain="real_codebase",
            code_source=best_def_src, parent_ids=(), formalgen_receipt_hash=fg_receipt,
            obstruction_sig_q15=rt.obstruction_sig_from_texts("def clean", "def conflict_or_missing"),
        )

        # 3. STAGE 2 EQUAL-BUDGET (B = 24) RECURSIVE vs COLD-FLAT vs SHUFFLED/NEUTRAL SYNTHESIS SHOWDOWN!
        B_SYNTH = 24
        # (a) Recursive-Persistent Synthesis using Stage-1 Tenant-5 parents (grammar size = 6 <= 24!)
        rec_candidates = list(itertools.product(("p1_then_p2", "p2_then_p1"), ("pass_through", "strict_require_r1", "ignore_r1")))
        allowed_real = {
            s1_ref_inst.instrument_id: rt.t5_bank._compiled_fns[s1_ref_inst.instrument_id],
            s1_def_inst.instrument_id: rt.t5_bank._compiled_fns[s1_def_inst.instrument_id],
        }
        best_rec_dev, best_rec_src = -1.0, ""
        for ord_m, fb_m in rec_candidates[:B_SYNTH]:
            src = _render_stage2_recursive_candidate(s1_ref_inst.instrument_id, s1_def_inst.instrument_id, ord_m, fb_m)
            fn = compile_sandboxed_run(src)
            sc = sum(_eval_instrument_on_episodes(rt, fn, drv, s2, allowed_parents=allowed_real)[0] for drv, _, s2 in dev_drives) / len(dev_drives)
            if sc > best_rec_dev:
                best_rec_dev, best_rec_src = sc, src

        s2_comp_inst = rt.t5_bank.compile_instrument(
            name="synth_s2_recursive_compound", domain="real_codebase",
            code_source=best_rec_src, parent_ids=(s1_ref_inst.instrument_id, s1_def_inst.instrument_id),
            formalgen_receipt_hash=fg_receipt,
            obstruction_sig_q15=rt.obstruction_sig_from_texts("compound ref clean", "compound ref conflict_missing"),
        )
        rt.t5_bank.frozen = True  # Freeze Tenant 5 strictly before touching held-out real codebases!

        # (b) Cold-Flat-Synthesis from EMPTY Tenant 5 at BOTH B_stage2 = 24 AND B_total = 72 (> 48+6=54 combined!)
        B_TOTAL_FLAT = 72
        flat_space = list(itertools.product(
            ("sym", "sym_ref", "sym_def", "readme"),
            ("c_only", "py_only", "ref_link", "word"),
            ("tgt", "tgt_def", "tgt_ref", "readme"),
            ("c_only", "py_only", "dual_c_py", "ref_link"),
            ("first_only", "conflict_check", "always_conflict"),
            ("pass_through", "strict_require"),
        ))
        rng_f = random.Random(seed + 77)
        sampled_flat_72 = rng_f.sample(flat_space, B_TOTAL_FLAT)
        best_flat_dev_24, best_flat_fn_24 = -1.0, None
        best_flat_dev_72, best_flat_fn_72 = -1.0, None
        for idx_f, spec in enumerate(sampled_flat_72):
            src_f = _render_stage2_flat_monolithic(*spec)
            fn_f = compile_sandboxed_run(src_f)
            sc_f = sum(_eval_instrument_on_episodes(rt, fn_f, drv, s2)[0] for drv, _, s2 in dev_drives) / len(dev_drives)
            if idx_f < B_SYNTH and sc_f > best_flat_dev_24:
                best_flat_dev_24, best_flat_fn_24 = sc_f, fn_f
            if sc_f > best_flat_dev_72:
                best_flat_dev_72, best_flat_fn_72 = sc_f, fn_f
        assert best_flat_fn_24 is not None and best_flat_fn_72 is not None

        # (c) Shuffled-Parent (valid-but-wrong compiled parent) & Neutral-Parent Controls (Kauri trial-57 kill test!)
        unrel_fn = compile_sandboxed_run('def run(ctx, obs):\n    return {"ok": True, "found": False, "conflict": False, "value": ""}\n')
        allowed_shuf = {s1_ref_inst.instrument_id: unrel_fn, s1_def_inst.instrument_id: unrel_fn}
        # Valid-but-wrong compiled parent control: both parent slots bound to valid compiled S1_ref (never calls S1_def!)
        allowed_wrong_valid = {
            s1_ref_inst.instrument_id: rt.t5_bank._compiled_fns[s1_ref_inst.instrument_id],
            s1_def_inst.instrument_id: rt.t5_bank._compiled_fns[s1_ref_inst.instrument_id],
        }
        best_shuf_dev, best_shuf_fn = -1.0, None
        for ord_m, fb_m in rec_candidates[:B_SYNTH]:
            src_s = _render_stage2_recursive_candidate(s1_ref_inst.instrument_id, s1_def_inst.instrument_id, ord_m, fb_m)
            fn_s = compile_sandboxed_run(src_s)
            sc_s = sum(_eval_instrument_on_episodes(rt, fn_s, drv, s2, allowed_parents=allowed_shuf)[0] for drv, _, s2 in dev_drives) / len(dev_drives)
            if sc_s > best_shuf_dev:
                best_shuf_dev, best_shuf_fn = sc_s, fn_s
        assert best_shuf_fn is not None

        # 4. EVALUATE ALL ARMS ON 4 STRICTLY UNSEEN REAL CODEBASES (32 compound episodes!)
        # PLUS Ceiling 3A: Portable .holo v4 Cold HeadlessBackend Uplift (remounted fresh from disk + 1-byte tamper trap!)
        rec_fn_live = compile_sandboxed_run(s2_comp_inst.code_source)
        portable_t5_drive, _mount_stats = hv4.HoloDriveV4.mount(
            rt.t5_bank.holo_path, master_nonce=rt.t5_bank.master_nonce, plugin=rt.torus_plugin, full_audit=True
        )
        ok_aud, _ = portable_t5_drive.full_audit()
        assert ok_aud, "Portable Tenant-5 .holo v4 full_audit failed!"
        raw_bank = portable_t5_drive.get_model_slot("tenant5-ckr-v2", "executable_bank")
        assert raw_bank is not None
        bank_json = json.loads(raw_bank.decode("utf-8"))
        cold_portable_fns = {int(k): compile_sandboxed_run(v["code_source"]) for k, v in bank_json.items()}
        cold_s2_fn = cold_portable_fns[s2_comp_inst.instrument_id]
        cold_parents = {pid: cold_portable_fns[pid] for pid in s2_comp_inst.parent_ids}
        portable_t5_drive.close()

        # Negative control: flip 1 byte in a scratch copy of the portable .holo v4 file -> MUST fail audit!
        tampered_path = b_dir / "tampered_t5.holo"
        raw_t5_bytes = bytearray(rt.t5_bank.holo_path.read_bytes())
        raw_t5_bytes[len(raw_t5_bytes) // 2] ^= 0x01
        tampered_path.write_bytes(bytes(raw_t5_bytes))
        tamper_rejected = False
        try:
            t_drv, _ = hv4.HoloDriveV4.mount(
                tampered_path, master_nonce=rt.t5_bank.master_nonce, plugin=rt.torus_plugin, full_audit=True
            )
            t_ok, _ = t_drv.full_audit()
            t_drv.close()
            tamper_rejected = not t_ok
        except Exception:
            tamper_rejected = True

        tot_eps = 0
        hits_rec = hits_flat24 = hits_flat72 = hits_shuf = hits_wrong_valid = hits_bare_headless = hits_uplifted_headless = 0
        rec_class_totals = {"act_ok": 0, "conflict_ok": 0, "missing_ok": 0}
        bare_class_totals = {"act_ok": 0, "conflict_ok": 0, "missing_ok": 0}
        per_repo: Dict[str, Dict[str, Any]] = {}

        for (nm, _), (drv, _s1, s2) in zip(HELD_OUT_REAL_DIRS, holdout_drives):
            n_e = len(s2)
            tot_eps += n_e
            r_rec, st_rec = _eval_instrument_on_episodes(rt, rec_fn_live, drv, s2, allowed_parents=allowed_real)
            r_flat24, _ = _eval_instrument_on_episodes(rt, best_flat_fn_24, drv, s2)
            r_flat72, _ = _eval_instrument_on_episodes(rt, best_flat_fn_72, drv, s2)
            r_shuf, _ = _eval_instrument_on_episodes(rt, best_shuf_fn, drv, s2, allowed_parents=allowed_shuf)
            r_wval, _ = _eval_instrument_on_episodes(rt, rec_fn_live, drv, s2, allowed_parents=allowed_wrong_valid)
            r_bare, st_bare = _bare_headless_eval(drv, s2)
            r_up, _ = _eval_instrument_on_episodes(rt, cold_s2_fn, drv, s2, allowed_parents=cold_parents)

            for k in rec_class_totals:
                rec_class_totals[k] += st_rec[k]
                bare_class_totals[k] += st_bare[k]

            hits_rec += int(round(r_rec * n_e))
            hits_flat24 += int(round(r_flat24 * n_e))
            hits_flat72 += int(round(r_flat72 * n_e))
            hits_shuf += int(round(r_shuf * n_e))
            hits_wrong_valid += int(round(r_wval * n_e))
            hits_bare_headless += int(round(r_bare * n_e))
            hits_uplifted_headless += int(round(r_up * n_e))
            per_repo[nm] = {
                "n_eps": n_e,
                "recursive_synth": round(r_rec, 4),
                "cold_flat_B24": round(r_flat24, 4),
                "cold_flat_B72_total": round(r_flat72, 4),
                "shuffled_neutral_parent": round(r_shuf, 4),
                "valid_wrong_parent": round(r_wval, 4),
                "bare_headless": round(r_bare, 4),
                "holo_uplifted_headless": round(r_up, 4),
            }

        return {
            "started_tenant5_empty": True,
            "stage1_candidates_searched": len(s1_grid),
            "stage2_equal_budget_B": B_SYNTH,
            "stage2_total_budget_flat_B": B_TOTAL_FLAT,
            "recursive_total_candidates_s1_plus_s2": len(s1_grid) + len(rec_candidates),
            "stage2_flat_space_size": len(flat_space),
            "stage2_recursive_space_size": len(rec_candidates),
            "dev_stage1_def_score": round(best_def_score, 4),
            "dev_stage1_ref_score": round(best_ref_score, 4),
            "n_heldout_real_codebases": len(HELD_OUT_REAL_DIRS),
            "n_heldout_compound_episodes": tot_eps,
            "heldout_rates": {
                "recursive_persistent_synthesis": round(hits_rec / max(1, tot_eps), 4),
                "cold_flat_synthesis_same_B": round(hits_flat24 / max(1, tot_eps), 4),
                "cold_flat_synthesis_B72_total": round(hits_flat72 / max(1, tot_eps), 4),
                "shuffled_neutral_parent_synthesis": round(hits_shuf / max(1, tot_eps), 4),
                "valid_wrong_parent_control": round(hits_wrong_valid / max(1, tot_eps), 4),
                "bare_headless_backend": round(hits_bare_headless / max(1, tot_eps), 4),
                "portable_holo_uplifted_headless": round(hits_uplifted_headless / max(1, tot_eps), 4),
            },
            "heldout_class_breakdown": {
                "recursive_synth": rec_class_totals,
                "bare_headless": bare_class_totals,
                "totals": {"act": 16, "conflict": 8, "missing": 8},
            },
            "portable_t5_holo_bytes": rt.t5_bank.s_owned_bytes(),
            "portable_t5_tamper_rejected": tamper_rejected,
            "per_real_codebase": per_repo,
            "formalgen_receipt": fg_receipt,
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
    finally:
        for drv, _, _ in holdout_drives:
            drv.close()
        for drv, _, _ in dev_drives:
            drv.close()
        rt.close()
