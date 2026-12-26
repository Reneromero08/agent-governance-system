#!/usr/bin/env python3
"""Adversarial Refuter B Round-2 re-audit for Q34 (q34_platonic, P-011).

Re-audits the verifier's Attack 6 remediation on:
  - q34_platonic.mechanism.json
  - results/evidence_q34.json
  - scripts/seal_q34_evidence.py
  - results/q34_metrics.json (unchanged check)
  - q07_multiscale/q07_multiscale.mechanism.json

Does NOT read VERDICT.md, v2_2, or QCAT_HOLO.
Does NOT modify existing files. Does NOT invoke git. Strict 7-bit ASCII.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from tokenizers import Tokenizer

SCRIPT_PATH = Path(__file__).resolve()
QDIR = SCRIPT_PATH.parents[1]
V23_DIR = SCRIPT_PATH.parents[2]
LAB_ROOT = SCRIPT_PATH.parents[5]
REPO_ROOT = SCRIPT_PATH.parents[7]

FORMALGEN_DIR = LAB_ROOT / "FORMALGEN"
MECH_PATH = QDIR / "q34_platonic.mechanism.json"
EVIDENCE_PATH = QDIR / "results" / "evidence_q34.json"
METRICS_PATH = QDIR / "results" / "q34_metrics.json"
SEAL_PATH = QDIR / "scripts" / "seal_q34_evidence.py"
RUN_PATH = QDIR / "scripts" / "run_q34_platonic.py"
BRIEF_PATH = QDIR / "_packets" / "brief_2026-12-26_v2.md"
Q07_MECH_PATH = V23_DIR / "q07_multiscale" / "q07_multiscale.mechanism.json"
Q57_MECH_PATH = V23_DIR / "q57_mera_holography" / "q57_mera_holography.mechanism.json"

MODEL_A_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v27_qwen_model"
MODEL_B_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"

if str(FORMALGEN_DIR) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_DIR))

EXPECTED_METRICS_SHA = "2f97988bef61e9b35e3689edbbe0d91558d9d71bcd71be41b141db54b8cbf4d7"
EXPECTED_RUN_SHA = "b0489215b36535d8092b4ec62ba4130ae2de95ca2992e6f9bdfa1917f7bb64a3"
EXPECTED_BRIEF_SHA = "878e2fbda30de907984e1d43e91621bfd778634684a641001bdb447c1c5fe2f3"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_ascii(path: Path) -> Tuple[bool, int]:
    raw = path.read_bytes()
    bad = sum(1 for b in raw if b > 127)
    return bad == 0, bad


def max_shannon_entropy_for_df(df: float, n: int = 119) -> float:
    """Compute exact max H(p) over simplex of size n with sum p_i^2 = 1/df.

    By Lagrange multipliers, max-entropy distribution for fixed (sum p = 1, sum p^2 = s)
    has one large component a and (n-1) equal components (1-a)/(n-1), where
    a^2 + (1-a)^2/(n-1) = 1/df (check both roots; pick a in [1/n, 1]).
    """
    s = 1.0 / df
    # n*a^2 - 2*a + (1 - (n-1)*s) = 0
    A = float(n)
    B = -2.0
    C = 1.0 - (n - 1.0) * s
    disc = max(0.0, B * B - 4.0 * A * C)
    a = (-B + math.sqrt(disc)) / (2.0 * A)
    b = (1.0 - a) / (n - 1.0)
    h = 0.0
    if a > 0.0:
        h -= a * math.log(a)
    if b > 0.0:
        h -= (n - 1.0) * b * math.log(b)
    return h


def read_safetensors_rows(path: Path, tensor_name: str, ids: Sequence[int]) -> np.ndarray:
    with open(path, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        info = header[tensor_name]
        s_off, _ = info["data_offsets"]
        d_model = int(info["shape"][1])
        row_bytes = d_model * 2
        out = np.empty((len(ids), d_model), dtype=np.uint16)
        for i, rid in enumerate(ids):
            fh.seek(base + s_off + rid * row_bytes)
            out[i] = np.frombuffer(fh.read(row_bytes), dtype="<u2", count=d_model)
    return ((out.astype(np.uint32) << np.uint32(16)).view(np.float32)).astype(np.float64)


def read_catos_rows(bin_path: Path, meta_path: Path, ids: Sequence[int]) -> np.ndarray:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    d_model = int(meta["d_model"])
    base_off = int(meta["offsets"]["embed_tokens_bf16"])
    row_bytes = d_model * 2
    out = np.empty((len(ids), d_model), dtype=np.uint16)
    with open(bin_path, "rb") as fh:
        for i, rid in enumerate(ids):
            fh.seek(base_off + rid * row_bytes)
            out[i] = np.frombuffer(fh.read(row_bytes), dtype="<u2", count=d_model)
    return ((out.astype(np.uint32) << np.uint32(16)).view(np.float32)).astype(np.float64)


def gram_metrics(x_raw: np.ndarray) -> Tuple[float, float, float]:
    xu = x_raw / np.linalg.norm(x_raw, axis=1, keepdims=True)
    xc = xu - xu.mean(axis=0, keepdims=True)
    xc = xc / np.linalg.norm(xc, axis=1, keepdims=True)
    G = xc @ xc.T
    G = 0.5 * (G + G.T)
    ev = np.linalg.eigvalsh(G)
    evp = ev[ev > 1e-12]
    p = evp / evp.sum()
    sp2 = float(np.sum(p * p))
    return 1.0 / sp2, sp2, float(-np.sum(p * np.log(p)))


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 72)
    print("Q34 (q34_platonic, P-011) ADVERSARIAL REFUTER B -- ROUND 2 RE-AUDIT")
    print("=" * 72)

    from formalgen import lean_certifier as lc
    from formalgen.diagnostics import audit_evidence_file
    from formalgen.equations import record_obligations
    from formalgen.loader import mechanism_from_json
    from formalgen.pipeline import FormalGenPipeline, source_review
    from formalgen.schema import sha256_record
    from formalgen.typing_and_feasibility import (
        check_joint_feasibility,
        match_object_interfaces,
        point_in_domain,
    )

    # ------------------------------------------------------------ 1. Integrity & Drift
    print("\n[SECTION 1] INTEGRITY, UNTOUCHED FILES, ASCII, AND LEAN 4.35 DRIFT")
    for p in (MECH_PATH, EVIDENCE_PATH, SEAL_PATH, METRICS_PATH, RUN_PATH, BRIEF_PATH):
        ok, bad = is_ascii(p)
        print(f"ASCII {p.relative_to(QDIR)}: ok={ok} non_ascii_bytes={bad}")

    metrics_sha = sha256_file(METRICS_PATH)
    run_sha = sha256_file(RUN_PATH)
    brief_sha = sha256_file(BRIEF_PATH)
    print(f"metrics_sha_unchanged={metrics_sha == EXPECTED_METRICS_SHA} sha={metrics_sha}")
    print(f"run_script_sha_unchanged={run_sha == EXPECTED_RUN_SHA} sha={run_sha}")
    print(f"brief_sha_unchanged={brief_sha == EXPECTED_BRIEF_SHA} sha={brief_sha}")

    for label, p in (("seal_py", SEAL_PATH), ("mechanism_json", MECH_PATH), ("evidence_json", EVIDENCE_PATH)):
        txt = p.read_text(encoding="utf-8")
        print(f"drift_check_4_35_in_{label}={'4.35' in txt}")
        print(f"mentions_4_37_1_in_{label}={'4.37.1' in txt}")

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    evidence = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    mech = mechanism_from_json(MECH_PATH)
    mech_sha = mech.sha256()

    print(f"evidence_schema={evidence['schema']}")
    print(f"evidence_metrics_sha_match={evidence['metrics_sha256'] == metrics_sha}")
    print(f"evidence_script_sha_match={evidence['script_sha256'] == run_sha}")
    print(f"evidence_brief_sha_match={evidence['brief_sha256'] == brief_sha}")

    # ------------------------------------------------------------ 2. Domain Non-Vacuity & Tangents
    print("\n[SECTION 2] DOMAIN NON-VACUITY, SHANNON-RENYI TANGENTS, AND EXACT RATIONAL BOUNDS")
    tangents = [(100.0, 4.605), (80.0, 4.382), (20.0, 2.995), (4.0, 1.386)]
    for c, ln_fl in tangents:
        exact_ln = math.log(c)
        print(f"tangent_const c={c:5.1f}: ln_floor={ln_fl:.6f} exact_ln={exact_ln:.6f} slack={exact_ln - ln_fl:.6f} sound={ln_fl <= exact_ln}")

    dfs = np.linspace(2.0, 100.0, 10000)
    worst_violation = -1e9
    worst_gap = -1e9
    worst_gap_df = 0.0
    gap_at = {}
    for df in dfs:
        ln_df = math.log(float(df))
        best_lb = max(ln_fl + 1.0 - c / float(df) for c, ln_fl in tangents)
        viol = best_lb - ln_df
        gap = ln_df - best_lb
        if viol > worst_violation:
            worst_violation = viol
        if gap > worst_gap:
            worst_gap = gap
            worst_gap_df = float(df)
        for tgt in (2.0, 4.0, 10.0, 20.0, 40.0, 50.0, 80.0, 96.368, 100.0):
            if abs(float(df) - tgt) < 0.006 and tgt not in gap_at:
                gap_at[tgt] = (ln_df, best_lb, gap)
    print(f"tangent_soundness_grid_10000_pts: max_(lb-lnDF)={worst_violation:.6e} ALL_SOUND={worst_violation <= 0.0}")
    print(f"tangent_max_gap_below_lnDF={worst_gap:.4f} nats at DF={worst_gap_df:.2f}")
    for tgt in sorted(gap_at):
        ln_df, best_lb, gap = gap_at[tgt]
        h_max = max_shannon_entropy_for_df(tgt, 119)
        print(f"  DF={tgt:6.2f}: lnDF={ln_df:.4f} tangent_lb={best_lb:.4f} gap={gap:.4f} max_H_N119={h_max:.4f} box_upper=4.72")

    # Exact rational check on coherence_sigma bounds
    sig_lo = Fraction("0.01")
    sig_hi = Fraction("0.5")
    q07_lo = Fraction(1, 256)
    q07_hi = Fraction(1, 1)
    print(
        f"exact_rational_sigma: lo={sig_lo} (1/lo={1/sig_lo}) hi={sig_hi} (1/hi={1/sig_hi}) "
        f"strictly_in_q07={(q07_lo < sig_lo) and (sig_hi < q07_hi)} "
        f"q07_lo_float={float(q07_lo):.8f}"
    )

    omap = mech.object_map()
    obj_in = omap["embedding_gram_spectrum"]
    obj_mid = omap["spectral_coherence_state"]
    obj_out = omap["cross_model_coherence_state"]

    c2a = metrics["c2_spectral"]["model_a"]
    c2b = metrics["c2_spectral"]["model_b"]

    print(
        f"REAL_VALUES_FROM_METRICS: "
        f"A(DF={c2a['real_centered']['df_emb_01']:.4f}, H={c2a['real_centered']['nabla_s_emb_01']:.4f}, sig={c2a['real_centered']['sigma_emb_01']:.6f}) "
        f"B(DF={c2b['real_centered']['df_emb_01']:.4f}, H={c2b['real_centered']['nabla_s_emb_01']:.4f}, sig={c2b['real_centered']['sigma_emb_01']:.6f})"
    )
    print(
        f"NULL_EXTREMES_100_DRAWS: "
        f"A(df_min={c2a['null_centered']['df_min']:.4f}, H_min={c2a['null_centered']['nabla_s_min']:.4f}, sig_max={c2a['null_centered']['sigma_max']:.6f}) "
        f"B(df_min={c2b['null_centered']['df_min']:.4f}, H_min={c2b['null_centered']['nabla_s_min']:.4f}, sig_max={c2b['null_centered']['sigma_max']:.6f})"
    )

    def _check_all(label: str, df_v: float, h_v: float, sg_v: float, expected_note: str) -> None:
        in_ok = point_in_domain(obj_in, {"participation_ratio": Fraction(str(df_v)), "entropy_gradient": Fraction(str(h_v))})
        mid_ok = point_in_domain(obj_mid, {"coherence_sigma": Fraction(str(sg_v)), "participation_ratio": Fraction(str(df_v)), "entropy_gradient": Fraction(str(h_v))})
        out_ok = point_in_domain(obj_out, {"coherence_sigma": Fraction(str(sg_v))})
        print(f"  {label:28s}: entry={str(in_ok):5s} mid={str(mid_ok):5s} exit={str(out_ok):5s} | {expected_note}")

    print("POINT_IN_DOMAIN_ADVERSARIAL_MATRIX:")
    _check_all("real_model_a", c2a["real_centered"]["df_emb_01"], c2a["real_centered"]["nabla_s_emb_01"], c2a["real_centered"]["sigma_emb_01"], "real A (must ACCEPT)")
    _check_all("real_model_b", c2b["real_centered"]["df_emb_01"], c2b["real_centered"]["nabla_s_emb_01"], c2b["real_centered"]["sigma_emb_01"], "real B (must ACCEPT)")
    _check_all("prompt_quoted_A", 86.35, 4.6328, 1.0 / 86.35, "prompt note H=4.6328")
    _check_all("prompt_quoted_B", 96.37, 4.6873, 1.0 / 96.37, "prompt note H=4.6873")
    _check_all("witness_declared", 80.0, 4.65, 0.0125, "declared witness (must ACCEPT)")
    _check_all("ISOTROPIC_NULL_A_MEAN", c2a["null_centered"]["df_mean"], c2a["null_centered"]["nabla_s_mean"], c2a["null_centered"]["sigma_mean"], "null A mean (must REJECT)")
    _check_all("ISOTROPIC_NULL_A_CLOSEST", c2a["null_centered"]["df_min"], c2a["null_centered"]["nabla_s_min"], c2a["null_centered"]["sigma_max"], "null A closest of 100 (must REJECT)")
    _check_all("ISOTROPIC_NULL_B_MEAN", c2b["null_centered"]["df_mean"], c2b["null_centered"]["nabla_s_mean"], c2b["null_centered"]["sigma_mean"], "null B mean (must REJECT)")
    _check_all("ISOTROPIC_NULL_B_CLOSEST", c2b["null_centered"]["df_min"], c2b["null_centered"]["nabla_s_min"], c2b["null_centered"]["sigma_max"], "null B closest of 100 (must REJECT)")
    _check_all("FLAT_UNIFORM_119", 119.0, math.log(119.0), 1.0 / 119.0, "flat 119 (must REJECT)")
    _check_all("FLAT_UNIFORM_120", 120.0, math.log(120.0), 1.0 / 120.0, "flat 120 (must REJECT)")
    _check_all("IMPOSS_DF120_H05", 120.0, 0.5, 1.0 / 120.0, "R1 corner (must REJECT)")
    _check_all("IMPOSS_DF80_H50", 80.0, 5.0, 0.0125, "R1 corner (must REJECT)")
    _check_all("IMPOSS_DF100_H460", 100.0, 4.60, 0.01, "H<ln(100)=4.6052 (must REJECT)")
    _check_all("IMPOSS_DF100_H46051", 100.0, 4.6051, 0.01, "0.00007 below ln(100) (boundary slack)")
    _check_all("IMPOSS_DF80_H438", 80.0, 4.38, 0.0125, "H<ln(80)=4.3820 (must REJECT)")
    _check_all("IMPOSS_DF20_H299", 20.0, 2.99, 0.05, "H<ln(20)=2.9957 (must REJECT)")
    _check_all("IMPOSS_DF4_H138", 4.0, 1.38, 0.25, "H<ln(4)=1.3863 (must REJECT)")
    _check_all("IMPOSS_DF2_H069", 2.0, 0.69, 0.5, "H<ln(2)=0.6931 (must REJECT)")
    _check_all("IMPOSS_DF10_H200", 10.0, 2.00, 0.1, "H<ln(10)=2.3026 (between tangents!)")
    _check_all("IMPOSS_DF50_H380", 50.0, 3.80, 0.02, "H<ln(50)=3.9120 (between tangents!)")
    _check_all("IMPOSS_DF2_H472_UPPER", 2.0, 4.72, 0.5, "H>>max_H_N119(DF=2)=2.00")
    _check_all("CORNER_DF100_EXACT", 100.0, 4.605170185988, 0.01, "exact DF=100, H=ln(100), sig=0.01")
    _check_all("CORNER_DF2_H070", 2.0, 0.70, 0.5, "exact DF=2, H=0.70, sig=0.5")

    # Check Round-1 random ASCII word baseline against the tightened box!
    tok_a = Tokenizer.from_file(str(MODEL_A_DIR / "tokenizer.json"))
    used_ids = {int(e["token_id_a"]) for e in metrics["vocabulary"]["entries"]}
    pool = sorted(
        tid for tok, tid in tok_a.get_vocab().items()
        if tid < 151643 and tok.startswith("\u0120") and len(tok) >= 4
        and tok[1:].isascii() and tok[1:].islower() and tok[1:].isalpha()
        and tid not in used_ids
    )
    rng_rw = np.random.default_rng(555666)
    print("RANDOM_ASCII_WORDS_VS_TIGHTENED_BOX (5 draws, seed=555666):")
    for draw in range(5):
        rids = sorted(int(x) for x in rng_rw.choice(pool, size=120, replace=False))
        dfa, sga, ha = gram_metrics(read_safetensors_rows(MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight", rids))
        dfb, sgb, hb = gram_metrics(read_catos_rows(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", rids))
        a_in = point_in_domain(obj_in, {"participation_ratio": Fraction(str(dfa)), "entropy_gradient": Fraction(str(ha))})
        b_in = point_in_domain(obj_in, {"participation_ratio": Fraction(str(dfb)), "entropy_gradient": Fraction(str(hb))})
        print(f"  draw={draw}: A(DF={dfa:.2f}, H={ha:.4f}, in_box={a_in}) | B(DF={dfb:.2f}, H={hb:.4f}, in_box={b_in})")

    # ------------------------------------------------------------ 3. Provenance & Composition
    print("\n[SECTION 3] PROVENANCE, LEAN 4.37.1 SEAL, AND COMPOSITION AUDIT")
    lean_bin = lc.find_lean_binary()
    lean_ver = subprocess.run([lean_bin, "--version"], capture_output=True, text=True, timeout=15).stdout.strip() if lean_bin else None
    print(f"lean_toolchain_pinned={lc.pinned_lean_version()} lean_version={lean_ver!r}")

    rev = source_review(mech)
    print(f"source_review: passed={rev.passed} issues={rev.issues}")
    print(f"mechanism_record_sha256_match={mech_sha == evidence['formalgen_certification']['record_sha256']} sha={mech_sha}")
    for m in mech.morphisms:
        print(f"morphism id={m.morphism_id} provenance={m.provenance!r} src={m.src} -> dst={m.dst}")
        print(f"  law={m.law_expr!r}")
        print(f"  assumptions={m.assumptions}")
        src_fields = {f.name for f in omap[m.src].fields}
        dst_fields = {f.name for f in omap[m.dst].fields}
        print(f"  dropped_fields={sorted(src_fields - dst_fields)} added_fields={sorted(dst_fields - src_fields)}")

    # Official FormalGen diagnostics envelope audit with verify_lean=True
    diag_errs = audit_evidence_file(EVIDENCE_PATH, verify_lean=True)
    print(f"audit_evidence_file_verify_lean_errors={diag_errs}")

    # Check exact Lean obligations & locks
    proof = record_obligations(mech)
    pt_code = proof.lean(mech_sha)
    pt_res = lc.certify_point(pt_code, timeout_seconds=60)
    pt_lock = lc.equation_lock_sha256(pt_code)
    sk_code, sk_lock = lc.generate_mechanism_lean(mech)
    sk_res = lc.certify_lean_source(sk_code)
    print(f"proof_evaluated_laws={proof.evaluated_laws} opaque_laws={proof.opaque_laws} unresolved={proof.unresolved}")
    print(f"lean_skeleton: status={sk_res.status} passed={sk_res.passed} lock={sk_lock}")
    print(f"lean_point: status={pt_res.status} passed={pt_res.passed} lock={pt_lock}")
    print(f"lean_lock_matches_evidence={pt_lock == evidence['formalgen_certification']['lean_lock_sha256']}")
    print(f"upstream_receipt_hash={evidence['formalgen_certification']['upstream_receipt_hash']!r}")

    # Check clean payload hash & receipt verification
    clean_ev = {k: v for k, v in evidence.items() if k not in ("receipt", "formalgen_certification")}
    print(f"receipt_post_matches_clean={evidence['receipt']['post_sha256'] == sha256_record(clean_ev)}")
    print(f"receipt_pre_matches_record={evidence['receipt']['pre_sha256'] == mech_sha}")
    print(f"receipt_parent_matches_mech={evidence['receipt']['parent_receipt_hash'] == evidence['formalgen_certification']['mechanism_receipt_hash']}")

    # Composition check q34 -> q07 (and -> q57)
    q07 = mechanism_from_json(Q07_MECH_PATH)
    q07_in = q07.object_map()[q07.entry_object]
    tmatch = match_object_interfaces(obj_out, q07_in)
    feas = check_joint_feasibility(obj_out, q07_in, tmatch.matched_bindings)
    print(f"match_q34_exit_to_q07_entry: all_required_filled={tmatch.all_required_filled} bindings={tmatch.matched_bindings} unfilled={tmatch.unfilled_required} feasible={feas.feasible} reason={feas.reason}")

    pipe = FormalGenPipeline()
    r34 = pipe.register_mechanism(mech)
    r07 = pipe.register_mechanism(q07)
    print(f"register_q34: accepted={r34.accepted} lean={r34.lean_certification['status']} eq_witness={r34.lean_certification['equation_witness_verified']}")
    print(f"register_q07: accepted={r07.accepted} lean={r07.lean_certification['status']} eq_witness={r07.lean_certification['equation_witness_verified']}")

    ch_def = pipe.certify_chain(("q34_platonic", "q07_multiscale"), require_equations=True)
    print(f"chain_q34_q07_require_eq: certified={ch_def['certified']} reason={ch_def['reason']} scope={ch_def.get('scope')} opaque_laws={ch_def.get('opaque_laws')} model_conflicts={ch_def.get('model_conflicts')}")
    print(f"chain_q34_q07_combined_assumptions={ch_def['chain_proof']['combined_assumptions']}")
    ch_real_a = pipe.certify_chain(
        ("q34_platonic", "q07_multiscale"),
        initial_state={
            "participation_ratio": str(c2a["real_centered"]["df_emb_01"]),
            "entropy_gradient": str(c2a["real_centered"]["nabla_s_emb_01"]),
        },
        require_equations=True,
    )
    print(f"chain_q34_q07_modelA_real: certified={ch_real_a['certified']} scope={ch_real_a.get('scope')} exact_states={ch_real_a['chain_proof']['exact_states']}")
    ch_null_a = pipe.certify_chain(
        ("q34_platonic", "q07_multiscale"),
        initial_state={
            "participation_ratio": str(c2a["null_centered"]["df_mean"]),
            "entropy_gradient": str(c2a["null_centered"]["nabla_s_mean"]),
        },
        require_equations=True,
    )
    print(f"chain_q34_q07_nullA_REJECTED: certified={ch_null_a['certified']} reason={ch_null_a['reason']}")

    if Q57_MECH_PATH.exists():
        q57 = mechanism_from_json(Q57_MECH_PATH)
        r57 = pipe.register_mechanism(q57)
        ch3 = pipe.certify_chain(("q34_platonic", "q07_multiscale", "q57_mera_holography"), require_equations=True)
        print(f"chain_q34_q07_q57: r57_accepted={r57.accepted} certified={ch3['certified']} reason={ch3['reason']} scope={ch3.get('scope')}")
        print(f"chain_q34_q07_q57_propagates_bridge_assumption={'unproved_cross_domain_dimensionless_wire_compatibility_bridge_sigma_emb_01_to_feistel_2_minus_h' in ch3['chain_proof']['combined_assumptions']}")

    # ------------------------------------------------------------ 4. NumericalTestSpec & 24 Threshold Margins
    print("\n[SECTION 4] NUMERICAL TEST SPEC, CIRCULARITY, AND 24 P-011 MARGINS AUDIT")
    nres = evidence["formalgen_certification"]["numerical_results"]
    bool_gates = [r for r in nres if r["rel_tol"] == 0.0 and r["predicted"] == 1.0 and r["actual"] == 1.0]
    print(f"numerical_tests_count={len(nres)} passed={sum(1 for r in nres if r['passed'])} BOOLEAN_1VS1_GATES={len(bool_gates)}")
    print(f"max_rel_tol={max(r['rel_tol'] for r in nres):.3e} min_rel_tol={min(r['rel_tol'] for r in nres):.3e}")
    print(f"max_observed_rel_error={max(r['relative_error'] for r in nres):.3e}")

    # Cross-check EVERY single NumericalTestSpec actual value directly against q34_metrics.json
    mp = metrics["c1_primary"]["mantel_raw_unit"]
    cp = metrics["c1_primary"]["cka_unbiased"]
    rp = metrics["c1_primary"]["retrieval"]
    ms = metrics["c1_sensitivity"]["mantel_raw_unit"]
    cs = metrics["c1_sensitivity"]["cka_unbiased"]
    rs = metrics["c1_sensitivity"]["retrieval"]
    expected_map = {
        "identity_model_a_sigma_times_df": float(c2a["real_centered"]["sigma_emb_01"] * c2a["real_centered"]["df_emb_01"]),
        "identity_model_b_sigma_times_df": float(c2b["real_centered"]["sigma_emb_01"] * c2b["real_centered"]["df_emb_01"]),
        "c1_cka_u_shift_invariance_ratio": float(cp["cka_u_mean_centered_unrenorm"] / cp["cka_u_obs"]),
        "c1_mantel_r_primary": float(mp["r_obs"]),
        "c1_mantel_p_one_sided_primary": float(mp["p_perm_one_sided"]),
        "c1_mantel_z_vs_spheres_primary": float(mp["z_vs_spheres"]),
        "c1_cka_u_primary": float(cp["cka_u_obs"]),
        "c1_cka_u_diff_vs_shuf_mean_primary": float(cp["diff_vs_shuf_mean"]),
        "c1_cka_u_z_vs_shuf_primary": float(cp["z_vs_shuf"]),
        "c1_ridge_a2b_top1_primary": float(rp["ridge_a_to_b"]["test_centered"]["top1"]),
        "c1_ridge_a2b_top5_primary": float(rp["ridge_a_to_b"]["test_centered"]["top5"]),
        "c1_ridge_shuf_max_top1_primary": float(rp["shuffled_train_control"]["ridge_a_to_b_inner_cv_top1"]["max"]),
        "c1_procrustes_a2b_top1_primary": float(rp["procrustes_a_to_b"]["test_centered"]["top1"]),
        "c1_procrustes_a2b_top5_primary": float(rp["procrustes_a_to_b"]["test_centered"]["top5"]),
        "c1_procrustes_shuf_max_top1_primary": float(rp["shuffled_train_control"]["procrustes_a_to_b_top1"]["max"]),
        "c1_ridge_b2a_top1_primary": float(rp["ridge_b_to_a"]["test_centered"]["top1"]),
        "c1_procrustes_b2a_top1_primary": float(rp["procrustes_b_to_a"]["test_centered"]["top1"]),
        "c1_sensitivity_mantel_r": float(ms["r_obs"]),
        "c1_sensitivity_cka_u": float(cs["cka_u_obs"]),
        "c1_sensitivity_procrustes_top1": float(rs["procrustes_a_to_b"]["test_centered"]["top1"]),
        "c2_model_a_df_reduction_pct": float(c2a["comparisons"]["df_reduction_pct"]),
        "c2_model_a_df_z": float(c2a["comparisons"]["df_z"]),
        "c2_model_a_sigma_ratio": float(c2a["comparisons"]["sigma_ratio"]),
        "c2_model_a_sigma_z": float(c2a["comparisons"]["sigma_z"]),
        "c2_model_a_entropy_drop_nats": float(c2a["comparisons"]["nabla_s_drop_nats"]),
        "c2_model_a_entropy_z": float(c2a["comparisons"]["nabla_s_z"]),
        "c2_model_b_df_reduction_pct": float(c2b["comparisons"]["df_reduction_pct"]),
        "c2_model_b_df_z": float(c2b["comparisons"]["df_z"]),
        "c2_model_b_sigma_ratio": float(c2b["comparisons"]["sigma_ratio"]),
        "c2_model_b_sigma_z": float(c2b["comparisons"]["sigma_z"]),
        "c2_model_b_entropy_drop_nats": float(c2b["comparisons"]["nabla_s_drop_nats"]),
        "c2_model_b_entropy_z": float(c2b["comparisons"]["nabla_s_z"]),
    }
    nres_mismatches = []
    for r in nres:
        tid = r["test_id"]
        if tid not in expected_map or abs(r["actual"] - expected_map[tid]) > 1e-15:
            nres_mismatches.append(tid)
        # Also verify predicted vs actual relative tolerance cannot hide a sign flip or falsifier fail
        if r["test_id"] == "c1_mantel_r_primary":
            print(f"  tol_check mantel_r: accepted_interval=[{r['predicted']*(1-r['rel_tol']):.6f}, {r['predicted']*(1+r['rel_tol']):.6f}] vs threshold>=0.30")
        if r["test_id"] == "c1_mantel_p_one_sided_primary":
            print(f"  tol_check mantel_p: accepted_interval=[{r['predicted']*(1-r['rel_tol']):.8e}, {r['predicted']*(1+r['rel_tol']):.8e}] vs threshold<1e-4")
    print(f"numerical_results_vs_metrics_mismatches={nres_mismatches} missing_keys={sorted(set(expected_map) - {r['test_id'] for r in nres})}")

    # Verify all 24 preregistered threshold margins independently
    expected_margins = [
        ("c1_mantel_r", mp["r_obs"], ">=", 0.30),
        ("c1_mantel_p_one_sided", mp["p_perm_one_sided"], "<", 1e-4),
        ("c1_mantel_z_vs_spheres", mp["z_vs_spheres"], ">", 10.0),
        ("c1_cka_u", cp["cka_u_obs"], ">=", 0.25),
        ("c1_cka_u_diff_vs_shuf_mean", cp["diff_vs_shuf_mean"], ">=", 0.20),
        ("c1_cka_u_z_vs_shuf", cp["z_vs_shuf"], ">", 10.0),
        ("c1_ridge_a2b_top1", rp["ridge_a_to_b"]["test_centered"]["top1"], ">=", 0.35),
        ("c1_ridge_a2b_top5", rp["ridge_a_to_b"]["test_centered"]["top5"], ">=", 0.75),
        ("c1_ridge_shuf_max_top1", rp["shuffled_train_control"]["ridge_a_to_b_inner_cv_top1"]["max"], "<", 0.10),
        ("c1_procrustes_a2b_top1", rp["procrustes_a_to_b"]["test_centered"]["top1"], ">=", 0.35),
        ("c1_procrustes_a2b_top5", rp["procrustes_a_to_b"]["test_centered"]["top5"], ">=", 0.75),
        ("c1_procrustes_shuf_max_top1", rp["shuffled_train_control"]["procrustes_a_to_b_top1"]["max"], "<", 0.10),
        ("c2_model_a_df_reduction_pct", c2a["comparisons"]["df_reduction_pct"], ">=", 10.0),
        ("c2_model_a_df_z", c2a["comparisons"]["df_z"], ">", 10.0),
        ("c2_model_a_sigma_ratio", c2a["comparisons"]["sigma_ratio"], ">=", 1.10),
        ("c2_model_a_sigma_z", c2a["comparisons"]["sigma_z"], ">", 10.0),
        ("c2_model_a_nabla_s_drop_nats", c2a["comparisons"]["nabla_s_drop_nats"], ">=", 0.05),
        ("c2_model_a_nabla_s_z", c2a["comparisons"]["nabla_s_z"], ">", 10.0),
        ("c2_model_b_df_reduction_pct", c2b["comparisons"]["df_reduction_pct"], ">=", 10.0),
        ("c2_model_b_df_z", c2b["comparisons"]["df_z"], ">", 10.0),
        ("c2_model_b_sigma_ratio", c2b["comparisons"]["sigma_ratio"], ">=", 1.10),
        ("c2_model_b_sigma_z", c2b["comparisons"]["sigma_z"], ">", 10.0),
        ("c2_model_b_nabla_s_drop_nats", c2b["comparisons"]["nabla_s_drop_nats"], ">=", 0.05),
        ("c2_model_b_nabla_s_z", c2b["comparisons"]["nabla_s_z"], ">", 10.0),
    ]
    ev_margins = evidence["preregistered_threshold_margins"]
    margin_mismatches = []
    assert len(ev_margins) == len(expected_margins) == 24
    for row, (nm, val, op, thr) in zip(ev_margins, expected_margins):
        exp_m = (val - thr) if op in (">=", ">") else (thr - val)
        exp_ok = (val >= thr) if op == ">=" else (val > thr) if op == ">" else (val < thr)
        if row["criterion"] != nm or row["op"] != op or row["threshold"] != thr or abs(row["measured"] - val) > 1e-15 or abs(row["signed_margin"] - exp_m) > 1e-15 or row["passed"] != exp_ok or not exp_ok:
            margin_mismatches.append(nm)
    print(f"threshold_margins_count={len(ev_margins)} mismatches={margin_mismatches}")

    # Check seal script still reads static JSON (not raw weights) and omits sensitivity ridge / b2a top5 tests
    seal_txt = SEAL_PATH.read_text(encoding="utf-8")
    print(f"seal_recomputes_from_raw_weights={'safetensors' in seal_txt or 'catos' in seal_txt}")
    print(f"seal_checks_c1_sensitivity_ridge={'c1_sensitivity_ridge' in seal_txt}")
    print(f"seal_checks_b2a_top5_in_summary={'ridge_b_to_a_top5' in evidence['c1_primary_summary'] and 'procrustes_b_to_a_top5' in evidence['c1_primary_summary']}")
    print(f"seal_checks_cka_diff_vs_shuf_max={cp['diff_vs_shuf_max']:.6f}")
    print(f"seal_verifies_null_exclusion_all3_coords={bool('or' in seal_txt and 'df_n' in seal_txt and 'h_n' in seal_txt and 'sg_n' in seal_txt)}")

    print(f"\nR2_AUDIT_ELAPSED_SECONDS={time.perf_counter() - t0:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
