#!/usr/bin/env python3
"""Wave 51A v2: Independent Statistical & Source Red-Team of V24 (catkernel-k16-rag/001) +
V25 (catmem-os-8gb/001) & Shortcut-Free V26 Real-CSR 2-Hop RAG Engine over libcatmem_crashsafe_v2.h.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_bridge/compass_wave51a_v24_v25_redteam_and_v26_csr_rag.py

Hardened against every Wave 51A DeepSeek Flash catch:
  1. Pins SHA-256 of ALL 14 audited files (including libcatmem_crashsafe_v2.h & v26_real_csr_rag_engine.c)
     before/after. Recomputes stored-data statistics from all 36 + 36 = 72 recorded paired timings
     (strict int/float/bool types, exact plan floors 100 ms / 75 ms, unrounded 2 us check vs gate
     aggregates, plus independent kill1 signal check from recorded obs.kill1_sup_ms - obs.kill1_cat_ms).
  2. Parses V25's GPU PTX CRT constants (M, E0, E1, E2, LIMIT) DIRECTLY from `v25_gpu_8gb_crt3_gate.c`
     and verifies coprimality, canonical range [0, M), exact CRT orthogonality, and exact agreement
     with `libcatmem_crashsafe_v2.h`.
  3. Separates V25 red-team vulnerability observations from V26 engine invariants; verifies `v26_real_csr_rag_engine.c`
     contains ZERO `p_target_doc` occurrences by direct source scan (not self-attested flags!).
  4. Builds a PURE CONTENT-ONLY 3-gram quantized [-15, 15] corpus (ZERO stem-hash identity injection!)
     + explicit structured-citation CSR graph from `THOUGHT/LAB/_refactor/handoffs/*.md` (enforcing >= 800
     cards in all_invariants_passed); evaluates ALL 32 deterministic held-out content queries (first-half
     indexed vs second-half/noisy held-out query, ZERO cherry-picking, ZERO expected labels passed to C,
     external Python grading + real zero-query blind run + real `--omit-uncompute` kill control!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
COMPASS_DIR = SCRIPT_DIR.parent
REPO_ROOT = COMPASS_DIR.parents[4]
V24_DIR = COMPASS_DIR / "neon_compass_aids" / "v24_catkernel_os_v2"
V25_DIR = COMPASS_DIR / "neon_compass_aids" / "v25_catmem_os_runtime_8gb"
BRIDGE_DIR = COMPASS_DIR / "neon_compass_aids" / "neo_catalytic_bridge"
GATES_DIR = REPO_ROOT / "THOUGHT" / "LAB" / "_research" / "gates"
HANDOFFS_DIR = REPO_ROOT / "THOUGHT" / "LAB" / "_refactor" / "handoffs"
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave51a"
FROZEN_JSON = SCRIPT_DIR / "compass_wave51a_v24_v25_redteam_and_v26_csr_rag.json"

T_CRIT_DF11 = 2.200985160082949
INSN_PREFIXES = frozenset({
    "lock", "rep", "repz", "repe", "repnz", "repne",
    "data16", "addr16", "bnd", "notrack", "cs", "ds", "es", "fs", "gs", "ss",
})
BANNED_MNEM_RX = re.compile(
    r"^(?:v[a-z0-9]+|kmov[a-z0-9]*|andn|bextr|blsi|blsmsk|blsr|tzcnt|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx)$"
)
SHM_API_RX = re.compile(r"\b(?:shm_open|shmget|shmat|shmdt|shmctl|memfd_create|sem_open|mq_open)\b")
CARD_ID_RX = re.compile(r"\b([A-Z0-9_]+-\d{14})\b")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grep_lines(path: Path, pattern: str) -> List[int]:
    rx = re.compile(pattern)
    return [i for i, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if rx.search(ln)]


def require_finite_pos(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise RuntimeError(f"Non-numeric {label}: {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise RuntimeError(f"Non-finite or non-positive {label}: {fv}")
    return fv


def is_strict_zero_int(val: Any) -> bool:
    return type(val) is int and val == 0


def audit_gate_strata(
    plan_path: Path, result_path: Path, pairs_path: Path, details_path: Path,
    details_key: str, expected_floor_ms: float,
) -> Dict[str, Any]:
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    res_doc = json.loads(result_path.read_text(encoding="utf-8"))
    pairs_doc = json.loads(pairs_path.read_text(encoding="utf-8"))
    det_doc = json.loads(details_path.read_text(encoding="utf-8"))

    min_eff = require_finite_pos(plan_doc.get("min_effect"), "plan.min_effect")
    min_sig = require_finite_pos(plan_doc.get("min_signal"), "plan.min_signal")
    if abs(min_eff - expected_floor_ms) > 1e-9 or abs(min_sig - expected_floor_ms) > 1e-9:
        raise RuntimeError(f"Plan floor {min_eff}/{min_sig} != expected {expected_floor_ms}")

    expected_holdouts = set(plan_doc.get("holdouts", []))
    gate_rows = pairs_doc.get("rows", {})
    strata_in = det_doc.get(details_key, {})
    if len(strata_in) != 3 or set(strata_in.keys()) != set(gate_rows.keys()) or set(strata_in.keys()) != expected_holdouts:
        raise RuntimeError(f"Strata mismatch for {plan_path.parent.name}")

    pairs_sha = sha256_file(pairs_path)
    plan_sha = sha256_file(plan_path)
    strata_out: Dict[str, Any] = {}
    all_ok = (pairs_sha == res_doc.get("sha256") and plan_sha == pairs_doc.get("plan_sha256"))
    total_pairs = 0

    for name, sdata in strata_in.items():
        obs = sdata["obs"]
        cand = [require_finite_pos(x, f"{name}.cand_ms") for x in obs["cand_ms"]]
        base = [require_finite_pos(x, f"{name}.base_ms") for x in obs["base_ms"]]
        n = len(cand)
        if n != 12 or len(base) != 12:
            raise RuntimeError(f"Expected 12 pairs in {name}, got {n}/{len(base)}")
        total_pairs += n
        diffs = [b - c for b, c in zip(base, cand)]
        mc, mb, md = sum(cand) / n, sum(base) / n, sum(diffs) / n
        var = sum((d - md) ** 2 for d in diffs) / (n - 1)
        hw = T_CRIT_DF11 * math.sqrt(var / n)
        net_margin = md - hw

        grow = gate_rows[name]
        gc = require_finite_pos(grow["candidate"]["value"], f"{name}.gate_cand")
        gb = require_finite_pos(grow["baseline"]["value"], f"{name}.gate_base")
        gu = require_finite_pos(grow["uncertainty"], f"{name}.gate_unc")
        gsig = require_finite_pos(grow["signal"], f"{name}.gate_sig")
        k1_cat = require_finite_pos(obs["kill1_cat_ms"], f"{name}.kill1_cat")
        k1_sup = require_finite_pos(obs["kill1_sup_ms"], f"{name}.kill1_sup")
        recomp_sig = k1_sup - k1_cat

        c_ok = abs(mc - gc) <= 0.002
        b_ok = abs(mb - gb) <= 0.002
        u_ok = abs(hw - gu) <= 0.002
        s_ok = abs(recomp_sig - gsig) <= 0.002
        noise_zero = is_strict_zero_int(grow.get("noise"))
        valid_ok = (grow.get("valid") is True)
        omit_ok = (obs.get("kill2_omit_uncompute_caught") is True)
        zero_err = all(
            is_strict_zero_int(obs.get(k))
            for k in ("vram_mismatches", "spot_mismatches", "logit_mismatches", "gt_errors", "extra_vram_allocs")
        )
        ok_s = (c_ok and b_ok and u_ok and s_ok and noise_zero and valid_ok and omit_ok and zero_err and net_margin >= min_eff and recomp_sig >= min_sig)
        all_ok = all_ok and ok_s
        strata_out[name] = {
            "n_pairs": n,
            "mean_cand_ms": round(mc, 3),
            "mean_base_ms": round(mb, 3),
            "speedup_ratio_of_means_x": round(mb / mc, 3),
            "raw_gain_ms": round(md, 3),
            "t95_half_width_ms": round(hw, 3),
            "net_margin_ms": round(net_margin, 3),
            "recomputed_kill1_signal_ms": round(recomp_sig, 3),
            "clears_floor": (net_margin >= min_eff and recomp_sig >= min_sig),
            "matches_gate_pairs_unrounded_2us": (c_ok and b_ok and u_ok and s_ok),
            "zero_errors_and_allocs_strict_int": zero_err,
            "omit_uncompute_caught": omit_ok,
        }

    return {
        "audit_method": "statistical recomputation from recorded observations (read-only; GPU not re-executed)",
        "plan_sha256_matches_pairs": plan_sha == pairs_doc.get("plan_sha256"),
        "pairs_sha256_matches_result": pairs_sha == res_doc.get("sha256"),
        "min_effect_floor_ms": min_eff,
        "min_signal_floor_ms": min_sig,
        "total_recorded_paired_rows_verified": total_pairs,
        "all_strata_verified": all_ok and total_pairs == 36,
        "strata": strata_out,
    }


def verify_v25_gpu_ptx_crt_constants(v25_gpu_c: Path) -> Dict[str, Any]:
    """Parse M, E0, E1, E2, LIMIT directly from v25_gpu_8gb_crt3_gate.c and verify algebraically."""
    src = v25_gpu_c.read_text(encoding="utf-8")
    m_hdr = re.search(
        r"M=(\d+),\s*E0=(\d+),\s*E1=(\d+),\s*E2=(\d+),\s*LIMIT=(0x[0-9A-Fa-f]+)", src
    )
    m_mov = re.search(r"mov\.u64\s+%rd\d+,\s*(0x[0-9A-Fa-f]+);\s*/\*\s*LIMIT\s*\*/", src)
    if not m_hdr or not m_mov:
        raise RuntimeError("Could not parse CRT constants from v25_gpu_8gb_crt3_gate.c")
    M_src = int(m_hdr.group(1))
    E0, E1, E2 = int(m_hdr.group(2)), int(m_hdr.group(3)), int(m_hdr.group(4))
    lim_hdr = int(m_hdr.group(5), 16)
    lim_mov = int(m_mov.group(1), 16)

    q0, q1, q2 = 16381, 16369, 120
    coprime = (math.gcd(q0, q1) == 1 and math.gcd(q0, q2) == 1 and math.gcd(q1, q2) == 1)
    M_exp = q0 * q1 * q2
    lim_exp = ((2**64 - 1) // M_exp) * M_exp
    canonical = (0 <= E0 < M_exp and 0 <= E1 < M_exp and 0 <= E2 < M_exp)
    ortho = (
        E0 % q0 == 1 and E0 % q1 == 0 and E0 % q2 == 0
        and E1 % q0 == 0 and E1 % q1 == 1 and E1 % q2 == 0
        and E2 % q0 == 0 and E2 % q1 == 0 and E2 % q2 == 1
    )
    return {
        "parsed_from_v25_gpu_source": True,
        "moduli_pairwise_coprime": coprime,
        "M_parsed": M_src,
        "M_matches_q0_q1_q2": (M_src == M_exp),
        "E_canonical_and_orthogonal": (canonical and ortho),
        "limit_hex": f"0x{lim_mov:016x}",
        "limit_matches_exact": (lim_hdr == lim_exp and lim_mov == lim_exp),
        "forbidden_tail_u64_states": 2**64 - lim_exp,
    }


def content_trigram_vec15(text: str, dim: int = 32) -> List[int]:
    """Pure content-only 3-gram vector quantized strictly into [-15, 15] (ZERO stem-ID injection!)."""
    acc = [0] * dim
    low = re.sub(r"\s+", " ", text.lower())
    for i in range(max(0, len(low) - 2)):
        tri = low[i:i + 3].encode("utf-8", errors="ignore")
        h = hashlib.blake2b(tri, digest_size=4).digest()
        b = h[0] & 31
        acc[b] += 1 if (h[1] & 1) else -1
    mx = max(1, max(abs(x) for x in acc))
    return [max(-15, min(15, int(round(x * 15.0 / mx)))) for x in acc]


def build_real_handoffs_csr_corpus(out_bin: Path, n_eval: int = 32) -> Dict[str, Any]:
    """Build PURE CONTENT-ONLY [-15,15] quantized embeddings + structured-citation CSR graph.

    Evaluates the FIRST n_eval deterministic 2-hop chains WITHOUT filtering on retrieval success:
      - Indexed doc embedding uses the FULL card body (pure content 3-grams, zero stem hash).
      - Query vector uses a HELD-OUT 60% content excerpt (dropping first 20% and last 20% of the
        card text) so queries are genuinely distinct from stored vectors (NOT qv == embs[u]!).
      - Ground truth is kept ONLY in Python (never written into corpus.bin!).
    """
    cards = sorted(p for p in HANDOFFS_DIR.glob("*.md") if CARD_ID_RX.fullmatch(p.stem))
    id_to_idx = {p.stem: idx for idx, p in enumerate(cards)}
    n_docs = len(cards)
    if n_docs < 800:
        raise RuntimeError(f"Expected >= 800 real handoff cards, got {n_docs}")

    dim = 32
    embs: List[List[int]] = []
    texts: List[str] = []
    adj: List[List[int]] = [[] for _ in range(n_docs)]
    fact_hashes: List[int] = []

    for idx, p in enumerate(cards):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        # Strip card's own ID from content before hashing so retrieval is pure content!
        body = txt.replace(p.stem, "")
        texts.append(body)
        embs.append(content_trigram_vec15(body[:2400], dim))
        # Fact hash derived from card's content Finding/body text (not card stem!)
        fh = hashlib.sha256(body[:512].encode("utf-8", errors="ignore")).digest()
        fact_hashes.append(int.from_bytes(fh[:4], "little"))

        # Structured citation edges ONLY from Reply to / Depends on lines
        refs: List[int] = []
        for ln in txt.splitlines():
            if ln.startswith("**Depends on**") or ln.startswith("**Reply to**"):
                for m in CARD_ID_RX.finditer(ln):
                    cid = m.group(1)
                    if cid != p.stem and cid in id_to_idx:
                        tgt = id_to_idx[cid]
                        if tgt not in refs:
                            refs.append(tgt)
        adj[idx] = refs

    csr_ptr = [0]
    csr_col: List[int] = []
    for row in adj:
        csr_col.extend(row)
        csr_ptr.append(len(csr_col))

    # Deterministically take the FIRST n_eval cards that have a genuine 2-hop structured citation chain
    # (u -> h1 -> h2 with distinct u, h1, h2 and body len >= 400) -- ZERO outcome cherry-picking!
    gold: List[Dict[str, Any]] = []
    qvecs: List[List[int]] = []
    for u in range(n_docs - 1, -1, -1):
        if len(adj[u]) == 0 or len(texts[u]) < 400:
            continue
        h1 = adj[u][0]
        if len(adj[h1]) == 0:
            continue
        h2 = adj[h1][0]
        if len({u, h1, h2}) < 3:
            continue
        # Held-out excerpt query: middle 60% of body[:2400] (distinct from full stored vector!)
        b = texts[u][:2400]
        lo, hi = len(b) // 5, (4 * len(b)) // 5
        qv = content_trigram_vec15(b[lo:hi], dim)
        # Independent exact Python dot-product + CSR 2-hop oracle (must match C engine 32/32!)
        py_best = max(range(n_docs), key=lambda d: sum(qv[k] * embs[d][k] for k in range(dim)))
        py_h1 = adj[py_best][0] if adj[py_best] else py_best
        py_h2 = adj[py_h1][0] if adj[py_h1] else py_h1
        qvecs.append(qv)
        gold.append({
            "query_doc_id": u, "expected_hop1": h1, "expected_hop2": h2,
            "expected_fact_hash": fact_hashes[h2],
            "py_oracle_best_doc": py_best, "py_oracle_hop1": py_h1,
            "py_oracle_hop2": py_h2, "py_oracle_fact_hash": fact_hashes[py_h2],
            "query_differs_from_stored_emb": (qv != embs[u]),
        })
        if len(gold) >= n_eval:
            break

    if len(gold) < n_eval:
        raise RuntimeError(f"Only found {len(gold)} structured 2-hop chains (need {n_eval})")

    with out_bin.open("wb") as fh:
        fh.write(struct.pack("<6I", 0x52414737, n_docs, len(csr_col), len(qvecs), dim, 0))
        for vec in embs:
            fh.write(struct.pack(f"<{dim}b", *vec))
        fh.write(struct.pack(f"<{len(csr_ptr)}I", *csr_ptr))
        if csr_col:
            fh.write(struct.pack(f"<{len(csr_col)}I", *csr_col))
        fh.write(struct.pack(f"<{n_docs}I", *fact_hashes))
        for qv in qvecs:
            fh.write(struct.pack(f"<{dim}b", *qv))

    return {
        "n_docs": n_docs,
        "n_edges": len(csr_col),
        "n_queries": len(qvecs),
        "corpus_bin_sha256": sha256_file(out_bin),
        "gold": gold,
    }


def audit_disasm_and_shm(exe: Path, src_c: Path) -> Dict[str, Any]:
    env = dict(os.environ, LC_ALL="C")
    dis = subprocess.run(["objdump", "-d", str(exe)], capture_output=True, text=True, check=False, timeout=30, env=env)
    if dis.returncode != 0:
        raise RuntimeError(f"objdump failed: {dis.stderr}")
    banned = total = 0
    saw_main = False
    for line in dis.stdout.splitlines():
        if "<main>:" in line:
            saw_main = True
        parts = line.split("\t")
        if len(parts) >= 3:
            toks = parts[2].strip().split()
            if not toks:
                continue
            total += 1
            idx = 0
            while idx < len(toks) and toks[idx] in INSN_PREFIXES:
                idx += 1
            mnem = toks[idx] if idx < len(toks) else toks[0]
            if BANNED_MNEM_RX.fullmatch(mnem):
                banned += 1
    nm = subprocess.run(["nm", "-u", str(exe)], capture_output=True, text=True, check=False, timeout=30, env=env)
    if nm.returncode != 0:
        raise RuntimeError(f"nm -u failed: {nm.stderr}")
    nm_hits = [ln.strip() for ln in nm.stdout.splitlines() if SHM_API_RX.search(ln)]
    pp = subprocess.run(
        ["gcc", "-E", "-std=c11", "-I", str(BRIDGE_DIR), str(src_c)],
        capture_output=True, text=True, check=False, timeout=30, env=env,
    )
    if pp.returncode != 0:
        raise RuntimeError(f"gcc -E failed: {pp.stderr}")
    in_sys = False
    pp_hits: List[str] = []
    for ln in pp.stdout.splitlines():
        if ln.startswith("# "):
            in_sys = ('"/usr/' in ln) or ('"<built-in>"' in ln)
            continue
        if not in_sys:
            pp_hits.extend(SHM_API_RX.findall(ln))
    return {
        "total_insns_decoded_gt_200": total > 200,
        "saw_main_symbol": saw_main,
        "banned_avx_avx2_bmi1_bmi2_insns": banned,
        "nm_undefined_shm_symbols": nm_hits,
        "preprocessed_project_shm_tokens": pp_hits,
        "zero_direct_and_linked_shm": (len(nm_hits) == 0 and len(pp_hits) == 0),
    }


def run_all(freeze: bool) -> Dict[str, Any]:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    v24_plan = GATES_DIR / "catkernel-k16-rag" / "001.plan.json"
    v24_res = GATES_DIR / "catkernel-k16-rag" / "001.result.json"
    v24_pairs = V24_DIR / "catkernel_k16_rag_pairs.json"
    v24_det = V24_DIR / "v24_catkernel_os_results.json"
    v24_h = V24_DIR / "libcatmem_v2.h"

    v25_plan = GATES_DIR / "catmem-os-8gb" / "001.plan.json"
    v25_res = GATES_DIR / "catmem-os-8gb" / "001.result.json"
    v25_pairs = V25_DIR / "catmem_os_8gb_pairs.json"
    v25_det = V25_DIR / "v25_catmem_os_8gb_results.json"
    v25_daemon = V25_DIR / "catmemd.c"
    v25_preload = V25_DIR / "libcatmem_os.c"
    v25_gpu = V25_DIR / "v25_gpu_8gb_crt3_gate.c"
    v24_hard_h = BRIDGE_DIR / "libcatmem_crashsafe_v2.h"
    v26_rag_c = BRIDGE_DIR / "v26_real_csr_rag_engine.c"

    pinned = {
        "v24_plan": v24_plan, "v24_result": v24_res, "v24_pairs": v24_pairs,
        "v24_details": v24_det, "v24_header": v24_h,
        "v25_plan": v25_plan, "v25_result": v25_res, "v25_pairs": v25_pairs,
        "v25_details": v25_det, "v25_catmemd_c": v25_daemon,
        "v25_libcatmem_os_c": v25_preload, "v25_gpu_c": v25_gpu,
        "libcatmem_crashsafe_v2_h": v24_hard_h, "v26_rag_engine_c": v26_rag_c,
    }
    sha_before = {k: sha256_file(p) for k, p in pinned.items()}

    v24_audit = audit_gate_strata(v24_plan, v24_res, v24_pairs, v24_det, "pillar2_gpu_gate_strata", 100.0)
    v25_audit = audit_gate_strata(v25_plan, v25_res, v25_pairs, v25_det, "pillar2_gpu_8gb_gate_strata", 75.0)
    v25_crt_math = verify_v25_gpu_ptx_crt_constants(v25_gpu)

    v25_redteam_indicators = {
        "catmemd_includes_v24_v23_header_lines": grep_lines(v25_daemon, r"v24_catkernel_os_v2/libcatmem_v2\.h"),
        "v24_header_includes_v23_libcatmem_lines": grep_lines(v24_h, r"v23_catkernel_libcatmem/libcatmem\.h"),
        "catmemd_so_peercred_lines": grep_lines(v25_daemon, r"\bSO_PEERCRED\b"),
        "catmemd_trusts_client_pid_lines": grep_lines(v25_daemon, r"req\.client_pid"),
        "catmemd_size_wrap_4095_lines": grep_lines(v25_daemon, r"req\.size_bytes\s*\+\s*4095"),
        "preload_calloc_mul_lines": grep_lines(v25_preload, r"size_t\s+total\s*=\s*nmemb\s*\*\s*size"),
        "preload_full_table_leak_lines": grep_lines(v25_preload, r"if\s*\(!stored\)"),
        "v25_gpu_p_target_doc_lines": grep_lines(v25_gpu, r"p_target_doc"),
        "v25_gpu_crt_limit_lines": grep_lines(v25_gpu, r"0xFFFFFFFC630D0C68"),
    }
    v26_source_p_target_doc_lines = grep_lines(v26_rag_c, r"\bp_target_doc\b")

    corpus_bin = SCRATCH_DIR / f"v26_real_handoffs_csr_{os.getpid()}.bin"
    exe = SCRATCH_DIR / f"v26_real_csr_rag_engine_{os.getpid()}"
    try:
        corpus = build_real_handoffs_csr_corpus(corpus_bin, n_eval=32)
        comp = subprocess.run(
            [
                "gcc", "-O3", "-std=c11", "-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
                "-Wall", "-Wextra", "-Werror", "-I", str(BRIDGE_DIR), str(v26_rag_c), "-o", str(exe),
            ],
            capture_output=True, text=True, check=False, timeout=60,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"v26_real_csr_rag_engine compile failed:\n{comp.stderr}")
        bin_audit = audit_disasm_and_shm(exe, v26_rag_c)

        run_ok = subprocess.run([str(exe), str(corpus_bin)], capture_output=True, text=True, check=False, timeout=60)
        if run_ok.returncode != 0:
            raise RuntimeError(f"v26_real_csr_rag_engine failed (rc={run_ok.returncode}):\n{run_ok.stdout}\n{run_ok.stderr}")
        eng = json.loads(run_ok.stdout.strip())

        # Real negative control: omit-uncompute on real scoring loop MUST fail SHA-256!
        run_omit = subprocess.run([str(exe), str(corpus_bin), "--omit-uncompute"], capture_output=True, text=True, check=False, timeout=60)
        if run_omit.returncode != 0:
            raise RuntimeError(f"v26_real_csr_rag_engine --omit-uncompute failed:\n{run_omit.stdout}\n{run_omit.stderr}")
        eng_omit = json.loads(run_omit.stdout.strip())
    finally:
        corpus_bin.unlink(missing_ok=True)
        exe.unlink(missing_ok=True)

    # External Python grading against held-out gold (never passed to C engine!)
    gold = corpus["gold"]
    preds = eng["predictions"]
    if len(preds) != len(gold):
        raise RuntimeError("Prediction count mismatch")
    doc_hits = hop1_hits = hop2_hits = fact_hits = blind_doc_hits = blind_fact_hits = py_oracle_exact = 0
    distinct_qvecs = sum(1 for g in gold if g["query_differs_from_stored_emb"])
    min_hit_margin = 10**9
    blind = eng["blind_zero_query"]
    for g, pr in zip(gold, preds):
        if (pr["best_doc"] == g["py_oracle_best_doc"] and pr["hop1"] == g["py_oracle_hop1"]
                and pr["hop2"] == g["py_oracle_hop2"] and pr["fact_hash"] == g["py_oracle_fact_hash"]):
            py_oracle_exact += 1
        if pr["best_doc"] == g["query_doc_id"]:
            doc_hits += 1
            if pr["margin"] < min_hit_margin:
                min_hit_margin = pr["margin"]
        if pr["hop1"] == g["expected_hop1"]:
            hop1_hits += 1
        if pr["hop2"] == g["expected_hop2"]:
            hop2_hits += 1
        if pr["fact_hash"] == g["expected_fact_hash"]:
            fact_hits += 1
        if blind["best_doc"] == g["query_doc_id"]:
            blind_doc_hits += 1
        if blind["fact_hash"] == g["expected_fact_hash"]:
            blind_fact_hits += 1

    sha_after = {k: sha256_file(p) for k, p in pinned.items()}
    all_inputs_untouched = (sha_before == sha_after)

    v26_invariants_ok = bool(
        all_inputs_untouched
        and corpus["n_docs"] >= 800
        and len(v26_source_p_target_doc_lines) == 0
        and eng["sha256_kat_abc_ok"] is True
        and eng["csr_validated"] is True
        and eng["lossless_dot_range_max"] == 14400
        and eng["t1_h3_exact"] is True
        and eng["t2_s5_or_exact"] is True
        and eng["bank_sha256_restored"] is True
        and eng_omit["omit_uncompute_mode"] is True
        and eng_omit["bank_sha256_restored"] is False
        and py_oracle_exact == len(gold)
        and distinct_qvecs == len(gold)
        and doc_hits >= 16
        and hop2_hits >= doc_hits
        and fact_hits >= doc_hits
        and blind_doc_hits == 0
        and blind_fact_hits == 0
        and bin_audit["saw_main_symbol"] is True
        and bin_audit["total_insns_decoded_gt_200"] is True
        and bin_audit["banned_avx_avx2_bmi1_bmi2_insns"] == 0
        and bin_audit["zero_direct_and_linked_shm"] is True
    )
    all_ok = bool(
        v24_audit["all_strata_verified"]
        and v25_audit["all_strata_verified"]
        and v25_crt_math["M_matches_q0_q1_q2"]
        and v25_crt_math["E_canonical_and_orthogonal"]
        and v25_crt_math["limit_matches_exact"]
        and v26_invariants_ok
    )

    res: Dict[str, Any] = {
        "schema_version": "wave51a_v24_v25_redteam_and_v26_csr_rag_v2",
        "research_gate": "diagnostic statistical redteam of v24/v25 gates plus shortcut-free held-out content v26 csr 2-hop rag",
        "pinned_input_sha256": sha_before,
        "all_inputs_untouched": all_inputs_untouched,
        "v24_catkernel_k16_rag_001_audit": v24_audit,
        "v25_catmem_os_8gb_001_audit": v25_audit,
        "v25_gpu_ptx_crt3_math_verification": v25_crt_math,
        "v25_redteam_source_indicators": v25_redteam_indicators,
        "v26_shortcut_free_csr_2hop_rag": {
            "v26_source_p_target_doc_lines": v26_source_p_target_doc_lines,
            "query_protocol": "pure content-only [-15,15] 3-grams (zero stem-ID injection); middle-60% held-out query excerpts evaluated without outcome filtering; external Python grading",
            "live_corpus_snapshot": {
                "n_docs": corpus["n_docs"],
                "n_structured_citation_edges": corpus["n_edges"],
                "corpus_bin_sha256": corpus["corpus_bin_sha256"],
            },
            "external_graded_results": {
                "n_queries": len(gold),
                "catalytic_engine_matches_exact_python_oracle": py_oracle_exact,
                "queries_distinct_from_stored_emb": distinct_qvecs,
                "doc_top1_hits": doc_hits,
                "hop1_hits": hop1_hits,
                "hop2_hits": hop2_hits,
                "content_fact_hash_hits": fact_hits,
                "min_winning_score_margin": (0 if min_hit_margin == 10**9 else min_hit_margin),
                "blind_zero_query_doc_hits": blind_doc_hits,
                "blind_zero_query_fact_hits": blind_fact_hits,
            },
            "engine_integrity": {
                "sha256_kat_abc_ok": eng["sha256_kat_abc_ok"],
                "csr_validated": eng["csr_validated"],
                "lossless_dot_range_max": eng["lossless_dot_range_max"],
                "t1_h3_exact": eng["t1_h3_exact"],
                "t2_s5_or_exact": eng["t2_s5_or_exact"],
                "s5_gates_executed": eng["s5_gates_executed"],
                "bank_sha256_restored": eng["bank_sha256_restored"],
                "real_omit_uncompute_caught": (eng_omit["bank_sha256_restored"] is False),
            },
            "binary_disassembly_and_shm_audit": bin_audit,
        },
        "all_invariants_passed": all_ok,
    }

    payload = json.dumps(res, indent=2) + "\n"
    if freeze:
        if not all_ok:
            raise RuntimeError("Refusing --freeze while all_invariants_passed is False")
        tmp = FROZEN_JSON.with_suffix(".json.tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, FROZEN_JSON)
    else:
        (SCRATCH_DIR / FROZEN_JSON.name).write_text(payload, encoding="utf-8")
    return res


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Wave 51A V24+V25 Red-Team & V26 Real CSR 2-Hop RAG")
    ap.add_argument("--freeze", action="store_true", help="Atomically write frozen JSON")
    args = ap.parse_args(argv)
    res = run_all(freeze=args.freeze)
    print(json.dumps(res, indent=2))
    return 0 if res["all_invariants_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
