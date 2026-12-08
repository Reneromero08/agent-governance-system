#!/usr/bin/env python3
"""Adversarial Refuter #2 for Q57 (q57_mera_holography), Living Formula v2.3.

Independent read-only audit covering two attack surfaces:
  1. Bit-level Feistel execution & causal-cone honesty:
     - 200-trial reversibility, nontriviality, key dependence, and neighbor
       dependence across 64-bit and 128-bit states (Primary MERA, Diagnostic
       MERA, and Standard Feistel).
     - Exact empirical causal-cone extraction across 200 random (state, key)
       pairs compared directly against build_mera_primary_graph and
       build_mera_disentangler_graph.
     - Direct bit-level information bottleneck audit across contiguous
       subregions A = [0..L-1] (A -> A^c and A^c -> A).
  2. FormalGen specification, provenance, bounds, tolerances, Lean 4.35.0 &
     cross-lab bridge audit (Attack Surface #6):
     - Full field, LinearConstraint, NonlinearConstraint, witness, provenance,
       and assumption inspection on q57_mera_holography.mechanism.json.
     - Exact integer max-flow counterexample test of the "derived" bound
       graph_mincut_bits(A) <= 2 * feistel_rounds inside declared entry domain
       feistel_rounds in [1.0, 16.0] (specifically feistel_rounds = 1.0).
     - Domain-preservation (f(D_X) <= D_Y) and exact rational LP feasibility
       audit on both morphisms, including the unlinked rt_mincut_bits <= 5.0
       bound vs entry feistel_rounds in [1.0, 16.0], small global_bulk_bits
       violations of rt_mincut_bits <= 0.125 * global_bulk_bits, degenerate
       zero-cut transfer witness, and tightened-domain counterfactual check.
     - Fail-closed synthetic boundary probe audit on every NumericalTestSpec
       in results/evidence_q57.json, plus shift-slope omission check.
     - Receipt custody (audit_evidence_file, parent_receipt_hash,
       upstream_receipt_hash, record/metrics SHA-256), live Lean 4.35.0
       lean_kernel_verified + lean_lock_sha256 match, and both chains:
       * q25_sigma -> q07_multiscale -> q57_mera_holography
       * q57_mera_holography -> cat_cas_eh11_holographic_rt_geometry
       * q25_sigma -> q07_multiscale -> q57_mera_holography -> cat_cas_eh11

Exit code:
  1 if REFUTATION (at least one adversarial attack broke the claim/spec)
  0 if UNREFUTED (all attacks failed to break the claim/spec)
"""
from __future__ import annotations

import hashlib
import json
import random
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
Q57_DIR = SCRIPT_DIR.parent
V23_ROOT = Q57_DIR.parent
LAB_ROOT = V23_ROOT.parents[2]
FORMALGEN_DIR = LAB_ROOT / "FORMALGEN"

Q25_MECH_PATH = V23_ROOT / "q25_sigma" / "q25_sigma.mechanism.json"
Q07_MECH_PATH = V23_ROOT / "q07_multiscale" / "q07_multiscale.mechanism.json"
Q57_MECH_PATH = Q57_DIR / "q57_mera_holography.mechanism.json"
EH11_MECH_PATH = (
    LAB_ROOT
    / "CAT_CAS"
    / "active"
    / "entropy_hardening"
    / "eh11_holographic_rt_geometry.mechanism.json"
)
METRICS_PATH = Q57_DIR / "results" / "q57_metrics.json"
EVIDENCE_PATH = Q57_DIR / "results" / "evidence_q57.json"

EXPECTED_UPSTREAM_Q25_HASH = (
    "662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13"
)

if str(FORMALGEN_DIR) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_q57_mera_holography as q57  # noqa: E402
from formalgen.composer import assemble_domain_chain_proof  # noqa: E402
from formalgen.diagnostics import audit_evidence_file  # noqa: E402
from formalgen.lean_certifier import (  # noqa: E402
    certify_lean_source,
    generate_mechanism_lean,
)
from formalgen.loader import mechanism_from_json  # noqa: E402
from formalgen.pipeline import (  # noqa: E402
    FormalGenPipeline,
    NumericalTestSpec,
    run_numerical_test,
    source_review,
)
from formalgen.schema import (  # noqa: E402
    FieldSpec,
    LinearConstraint,
    MechanismRecord,
    ObjectSpec,
)
from formalgen.typing_and_feasibility import (  # noqa: E402
    _verify_rational_witness,
    check_joint_feasibility,
    match_object_interfaces,
)


def _std_feistel_128_round(key_bytes: bytes, round_idx: int, half_u64: int) -> int:
    msg = key_bytes + b"STD_FEISTEL_128" + struct.pack(">IQ", round_idx, half_u64 & ((1 << 64) - 1))
    return struct.unpack(">Q", hashlib.sha256(msg).digest()[:8])[0]


def _std_feistel_128_forward(state_u128: int, d_rounds: int, key_bytes: bytes) -> int:
    mask64 = (1 << 64) - 1
    left = (state_u128 >> 64) & mask64
    right = state_u128 & mask64
    for r in range(d_rounds):
        f_val = _std_feistel_128_round(key_bytes, r, right)
        left, right = right, left ^ f_val
    return (left << 64) | right


def _std_feistel_128_inverse(state_u128: int, d_rounds: int, key_bytes: bytes) -> int:
    mask64 = (1 << 64) - 1
    left = (state_u128 >> 64) & mask64
    right = state_u128 & mask64
    for r in range(d_rounds - 1, -1, -1):
        f_val = _std_feistel_128_round(key_bytes, r, left)
        left, right = right ^ f_val, left
    return (left << 64) | right


def _in_object_domain(obj: ObjectSpec, point: Dict[str, float]) -> bool:
    vnames = [f.name for f in obj.fields]
    bounds = [(f.lower, f.upper, f.strict_lower, f.strict_upper) for f in obj.fields]
    constraints = [
        ({k: v for k, v in lc.coeffs}, lc.sense, lc.rhs) for lc in obj.linear_constraints
    ]
    return _verify_rational_witness(vnames, bounds, constraints, [point[n] for n in vnames])


def _extract_mera_circuit_edges(
    n_bits: int, d_rounds: int, use_disentanglers: bool, use_top_ring: bool
) -> Tuple[int, Set[Tuple[int, int]]]:
    """Reconstruct the exact undirected graph of gates executed by mera_feistel_forward."""
    node_id: Dict[Tuple[int, int], int] = {}
    cnt = 0
    for s in range(d_rounds + 1):
        m_s = n_bits >> s
        for i in range(m_s):
            node_id[(s, i)] = cnt
            cnt += 1

    edge_set: Set[Tuple[int, int]] = set()
    xor_count = 0

    for s in range(d_rounds):
        step = 1 << s
        m_s = n_bits >> s
        if use_disentanglers:
            if m_s >= 4:
                for k in range(m_s // 2):
                    u_pos = (2 * k + 1) % m_s
                    v_pos = (2 * k + 2) % m_s
                    assert ((2 * k + 1) % m_s) * step == u_pos * step
                    assert ((2 * k + 2) % m_s) * step == v_pos * step
                    a, b = node_id[(s, u_pos)], node_id[(s, v_pos)]
                    edge_set.add((min(a, b), max(a, b)))
                    xor_count += 2
            elif m_s == 2:
                a, b = node_id[(s, 0)], node_id[(s, 1)]
                edge_set.add((min(a, b), max(a, b)))
                xor_count += 2
        for k in range(m_s // 2):
            l_pos = 2 * k
            r_pos = 2 * k + 1
            assert l_pos * step == (2 * k) * step
            assert r_pos * step == (2 * k + 1) * step
            p = node_id[(s + 1, k)]
            for child in (node_id[(s, l_pos)], node_id[(s, r_pos)]):
                edge_set.add((min(child, p), max(child, p)))
            xor_count += 2

    if use_top_ring:
        m_top = n_bits >> d_rounds
        if m_top >= 4:
            for k in range(m_top // 2):
                a, b = node_id[(d_rounds, 2 * k)], node_id[(d_rounds, 2 * k + 1)]
                edge_set.add((min(a, b), max(a, b)))
                xor_count += 1
            for k in range(m_top // 2):
                a, b = node_id[(d_rounds, 2 * k + 1)], node_id[(d_rounds, (2 * k + 2) % m_top)]
                edge_set.add((min(a, b), max(a, b)))
                xor_count += 1
        elif m_top == 2:
            a, b = node_id[(d_rounds, 0)], node_id[(d_rounds, 1)]
            edge_set.add((min(a, b), max(a, b)))
            xor_count += 2

    return xor_count, edge_set


def audit_bit_level_feistel() -> Tuple[bool, List[str]]:
    """Attack Surface #1: Bit-level Feistel execution & causal-cone honesty."""
    print("========================================================================")
    print("ATTACK SURFACE 1: BIT-LEVEL FEISTEL EXECUTION & CAUSAL-CONE HONESTY")
    print("========================================================================")
    failures: List[str] = []

    # 1A. 200-trial reversibility, key dependence, and neighbor dependence (64-bit & 128-bit)
    rng = random.Random(20261291)
    print("\n--- 1A. 200-Trial Reversibility, Key Dependence & Neighbor Coupling ---")
    conditions = [
        ("primary_n64_r2", "mera", 64, 2, False, True),
        ("primary_n64_r6", "mera", 64, 6, False, True),
        ("diag_n64_r2", "mera", 64, 2, True, False),
        ("diag_n64_r6", "mera", 64, 6, True, False),
        ("std_n64_r2", "std64", 64, 2, False, False),
        ("std_n64_r6", "std64", 64, 6, False, False),
        ("primary_n128_r2", "mera", 128, 2, False, True),
        ("primary_n128_r7", "mera", 128, 7, False, True),
        ("diag_n128_r2", "mera", 128, 2, True, False),
        ("diag_n128_r7", "mera", 128, 7, True, False),
        ("std_n128_r2_ref", "std128", 128, 2, False, False),
    ]
    n_trials = 200
    for label, kind, n_bits, d_rounds, use_dis, use_top in conditions:
        exact_ok = 0
        res_bits = 0
        changed_fwd = 0
        key_dep = 0
        neighbor_dep = 0
        for _ in range(n_trials):
            val = rng.getrandbits(n_bits)
            k1 = rng.randbytes(16)
            k2 = rng.randbytes(16)
            while k2 == k1:
                k2 = rng.randbytes(16)
            if kind == "std64":
                f1 = q57.standard_feistel_forward(val, d_rounds, k1)
                f2 = q57.standard_feistel_forward(val, d_rounds, k2)
                rec = q57.standard_feistel_inverse(f1, d_rounds, k1)
                res = (val ^ rec).bit_count()
                if f1 != val:
                    changed_fwd += 1
                if f1 != f2:
                    key_dep += 1
                f_flip = q57.standard_feistel_forward(val ^ 1, d_rounds, k1)
                if ((f1 ^ f_flip) & ~1) != 0:
                    neighbor_dep += 1
            elif kind == "std128":
                f1 = _std_feistel_128_forward(val, d_rounds, k1)
                f2 = _std_feistel_128_forward(val, d_rounds, k2)
                rec = _std_feistel_128_inverse(f1, d_rounds, k1)
                res = (val ^ rec).bit_count()
                if f1 != val:
                    changed_fwd += 1
                if f1 != f2:
                    key_dep += 1
                f_flip = _std_feistel_128_forward(val ^ 1, d_rounds, k1)
                if ((f1 ^ f_flip) & ~1) != 0:
                    neighbor_dep += 1
            else:
                bits = [(val >> b) & 1 for b in range(n_bits)]
                f1 = q57.mera_feistel_forward(
                    bits, d_rounds, k1, use_disentanglers=use_dis, use_top_ring=use_top
                )
                f2 = q57.mera_feistel_forward(
                    bits, d_rounds, k2, use_disentanglers=use_dis, use_top_ring=use_top
                )
                rec = q57.mera_feistel_inverse(
                    f1, d_rounds, k1, use_disentanglers=use_dis, use_top_ring=use_top
                )
                res = sum(1 for a, b in zip(bits, rec) if a != b)
                if f1 != bits:
                    changed_fwd += 1
                if f1 != f2:
                    key_dep += 1
                bits_flip = list(bits)
                bits_flip[0] ^= 1
                f_flip = q57.mera_feistel_forward(
                    bits_flip, d_rounds, k1, use_disentanglers=use_dis, use_top_ring=use_top
                )
                if any(f1[j] != f_flip[j] for j in range(1, n_bits)):
                    neighbor_dep += 1
            if res == 0:
                exact_ok += 1
            res_bits += res
        print(
            f"  {label:16s}: exact={exact_ok}/{n_trials} res_bits={res_bits} "
            f"changed={changed_fwd}/{n_trials} key_dep={key_dep}/{n_trials} "
            f"neighbor_dep(bit0)={neighbor_dep}/{n_trials}"
        )
        if exact_ok != n_trials or res_bits != 0:
            failures.append(f"Reversibility failed on {label}: {exact_ok}/{n_trials}")
        if changed_fwd < n_trials or key_dep < n_trials or neighbor_dep < int(0.75 * n_trials):
            failures.append(f"Degenerate forward execution on {label}")

    # 1B. Circuit-to-graph topological equivalence check
    print("\n--- 1B. Bit-Circuit Gate Graph vs Min-Cut Graph Exact Equivalence ---")
    for label, n_bits, d_rounds, use_dis, use_top, builder in [
        ("Primary MERA N=64 R=2", 64, 2, False, True, q57.build_mera_primary_graph),
        ("Primary MERA N=64 R=6", 64, 6, False, True, q57.build_mera_primary_graph),
        ("Primary MERA N=128 R=2", 128, 2, False, True, q57.build_mera_primary_graph),
        ("Primary MERA N=128 R=7", 128, 7, False, True, q57.build_mera_primary_graph),
        ("Diag MERA N=64 R=2", 64, 2, True, False, q57.build_mera_disentangler_graph),
        ("Diag MERA N=64 R=6", 64, 6, True, False, q57.build_mera_disentangler_graph),
    ]:
        _, _, g_edges = builder(n_bits, d_rounds)
        g_set = {(min(u, v), max(u, v)) for u, v, _ in g_edges}
        xor_ops, c_set = _extract_mera_circuit_edges(n_bits, d_rounds, use_dis, use_top)
        exact_match = (g_set == c_set) and (len(g_edges) == len(g_set))
        print(
            f"  {label:24s}: |E_graph|={len(g_edges):3d}, |E_circuit|={len(c_set):3d}, "
            f"xor_ops={xor_ops:3d}, exact_edge_set_match={exact_match}"
        )
        if not exact_match:
            failures.append(f"Circuit-graph edge mismatch on {label}")

    # 1C. Empirical causal cone check on N=64 R_small=2 Primary MERA
    print("\n--- 1C. Empirical Causal Cone & Leakage Audit (N=64, R_small=2 Primary MERA) ---")
    rng2 = random.Random(20261292)
    n_sites = 64
    sample_states = [[rng2.getrandbits(1) for _ in range(n_sites)] for _ in range(200)]
    sample_keys = [rng2.randbytes(16) for _ in range(200)]
    base_outs = [
        q57.mera_feistel_forward(st, 2, k, use_disentanglers=False, use_top_ring=True)
        for st, k in zip(sample_states, sample_keys)
    ]
    cones: List[Set[int]] = [set() for _ in range(n_sites)]
    for i in range(n_sites):
        for st, k, base in zip(sample_states, sample_keys, base_outs):
            st2 = list(st)
            st2[i] ^= 1
            out2 = q57.mera_feistel_forward(
                st2, 2, k, use_disentanglers=False, use_top_ring=True
            )
            for j in range(n_sites):
                if out2[j] != base[j]:
                    cones[i].add(j)

    cone_violations = 0
    for i in range(n_sites):
        blk = i // 4
        # Expected: own block {4*blk..4*blk+3} + top-ring neighbor (blk+1)%16
        # plus (blk+2)%16 coarse bit for even blocks due to TOP_E -> TOP_O brickwork
        allowed = set(range(4 * blk, 4 * blk + 4))
        allowed.add(((blk + 1) % 16) * 4)
        if blk % 2 == 0:
            allowed.add(((blk + 2) % 16) * 4)
        if not cones[i].issubset(allowed):
            cone_violations += 1

    print(f"  All 64 input sites confined to block + clockwise top-ring neighborhood: violations={cone_violations}/64")
    print(f"  Sample cones: bit 0 (even blk 0) -> {sorted(cones[0])}; bit 4 (odd blk 1) -> {sorted(cones[4])}")
    if cone_violations > 0:
        failures.append(f"Primary MERA R=2 causal cone violation on {cone_violations} sites")

    for length in (4, 8, 12, 16, 24, 32):
        sub_a = set(range(length))
        leaked_off0 = set()
        for i in sub_a:
            leaked_off0 |= cones[i] - sub_a
        max_leaked_shift = max(
            len(
                set().union(*(cones[i] for i in {(off + j) % 64 for j in range(length)}))
                - {(off + j) % 64 for j in range(length)}
            )
            for off in range(64)
        )
        print(
            f"  L={length:2d}: off0 leaked_Ac_sites={sorted(leaked_off0)} (count={len(leaked_off0)}), "
            f"max_over_64_shifts={max_leaked_shift}"
        )

    # 1D. Direct bit-level information bottleneck test (A -> A^c and A^c -> A)
    print("\n--- 1D. Bit-Level Information Bottleneck (Primary MERA R=2 vs Standard Feistel R=2) ---")
    rng3 = random.Random(20261293)
    for length in (4, 8, 16, 32):
        max_out = 0
        max_in = 0
        for _ in range(50):
            key = rng3.randbytes(16)
            base = [rng3.getrandbits(1) for _ in range(64)]
            outs_ac = set()
            n_samp = (1 << length) if length <= 4 else 64
            for s_idx in range(n_samp):
                st = list(base)
                if length <= 4:
                    for b in range(length):
                        st[b] = (s_idx >> b) & 1
                else:
                    for b in range(length):
                        st[b] = rng3.getrandbits(1)
                out = q57.mera_feistel_forward(
                    st, 2, key, use_disentanglers=False, use_top_ring=True
                )
                outs_ac.add(tuple(out[length:]))
            max_out = max(max_out, len(outs_ac))
            outs_a = set()
            for _ in range(64):
                st = list(base)
                for b in range(length, 64):
                    st[b] = rng3.getrandbits(1)
                out = q57.mera_feistel_forward(
                    st, 2, key, use_disentanglers=False, use_top_ring=True
                )
                outs_a.add(tuple(out[:length]))
            max_in = max(max_in, len(outs_a))
        print(
            f"  Primary MERA N=64 R=2 L={length:2d} (off=0): "
            f"max_distinct_Ac_outs={max_out} (<=2 => <=1 bit out), "
            f"max_distinct_A_outs={max_in} (<=2 => <=1 bit in)"
        )
        if max_out > 2 or max_in > 2:
            failures.append(f"Information bottleneck exceeded 2 bits at L={length}")

    # Contrast with Standard Feistel N=64 R=2
    std_key = rng3.randbytes(16)
    std_base = rng3.getrandbits(64) & 0xFFFFFFFF00000000
    std_left_outs = {
        (q57.standard_feistel_forward(std_base | rng3.getrandbits(32), 2, std_key) >> 32)
        & 0xFFFFFFFF
        for _ in range(64)
    }
    print(
        f"  Standard Feistel N=64 R=2 L=32 (right->left): distinct left outputs={len(std_left_outs)}/64 (extensive)"
    )

    passed = len(failures) == 0
    print(f"\nAttack Surface 1 Status: {'SURVIVED (no refutation found)' if passed else 'REFUTED'}")
    return passed, failures


def audit_formalgen_and_custody() -> Tuple[bool, List[str]]:
    """Attack Surface #2 (Attack Surface #6): FormalGen spec, provenance, bounds, tolerances, Lean, chains."""
    print("\n========================================================================")
    print("ATTACK SURFACE 2: FORMALGEN SPEC, PROVENANCE, BOUNDS, TOLERANCES & CHAINS")
    print("========================================================================")
    refutations: List[str] = []

    q25_mech = mechanism_from_json(Q25_MECH_PATH)
    q07_mech = mechanism_from_json(Q07_MECH_PATH)
    q57_mech = mechanism_from_json(Q57_MECH_PATH)
    eh11_mech = mechanism_from_json(EH11_MECH_PATH)
    ev = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    # 2A. Custody, receipts, and live Lean 4.35.0 verification
    print("\n--- 2A. Receipt Custody & Live Lean 4.35.0 Verification ---")
    audit_errs = audit_evidence_file(EVIDENCE_PATH)
    fg = ev["formalgen_certification"]
    rcpt = ev["receipt"]
    parent_eq_mech = rcpt["parent_receipt_hash"] == fg["mechanism_receipt_hash"]
    upstream_ok = fg["upstream_receipt_hash"] == EXPECTED_UPSTREAM_Q25_HASH
    metrics_sha_ok = hashlib.sha256(METRICS_PATH.read_bytes()).hexdigest() == ev["metrics_sha256"]
    record_sha_ok = q57_mech.sha256() == fg["record_sha256"]
    src_rev = source_review(q57_mech)

    lean_code, _ = generate_mechanism_lean(q57_mech)
    lean_res = certify_lean_source(lean_code)
    lean_ok = (
        lean_res.passed
        and lean_res.status == "lean_kernel_verified"
        and lean_res.lock_sha256 == fg["lean_lock_sha256"]
    )
    print(f"  audit_evidence_file(evidence_q57.json): {audit_errs}")
    print(f"  parent_receipt_hash == mechanism_receipt_hash: {parent_eq_mech} ({rcpt['parent_receipt_hash']})")
    print(f"  upstream_receipt_hash matches Q25: {upstream_ok} ({fg['upstream_receipt_hash']})")
    print(f"  metrics_sha256 match: {metrics_sha_ok}; record_sha256 match: {record_sha_ok}")
    print(f"  source_review: passed={src_rev.passed}, issues={list(src_rev.issues)}")
    print(
        f"  live Lean 4.35.0: status={lean_res.status}, passed={lean_res.passed}, "
        f"lock_match={lean_res.lock_sha256 == fg['lean_lock_sha256']} ({lean_res.lock_sha256})"
    )
    if audit_errs or not (parent_eq_mech and upstream_ok and metrics_sha_ok and record_sha_ok and lean_ok):
        refutations.append("Custody or Lean 4.35.0 verification mismatch")

    # 2B. Cross-mechanism chains (3-question v2_3 chain + cross-lab FORMULA->CAT_CAS bridge + 4-chain)
    print("\n--- 2B. Zero-Search Compositional Chain & Cross-Lab Bridge Audit ---")
    chain_witnesses: Dict[str, Any] = {}
    for cname, mechs in [
        ("v2_3_3chain", [q25_mech, q07_mech, q57_mech]),
        ("cross_lab_eh11", [q57_mech, eh11_mech]),
        ("full_4chain", [q25_mech, q07_mech, q57_mech, eh11_mech]),
    ]:
        proof = assemble_domain_chain_proof(mechs)
        pipe = FormalGenPipeline()
        for m in mechs:
            pipe.register_mechanism(m)
        cres = pipe.certify_chain(tuple(m.mechanism_id for m in mechs))
        chain_witnesses[cname] = proof.transfer_witnesses
        print(
            f"  {cname:16s} ({proof.chain_id}): assembled={proof.zero_search_assembled}, "
            f"certified={cres['certified']}, lean={cres['lean']['status']}, "
            f"lock={cres['lean']['lock_sha256']}, receipt_errors={cres['receipt_errors']}"
        )
        print(f"    transfer_witnesses={list(proof.transfer_witnesses)}")
        if not (proof.zero_search_assembled and cres["certified"] and not cres["receipt_errors"]):
            refutations.append(f"Chain certification failed for {cname}")

    # 2C. Direct falsification of "derived" Morphism 1 at feistel_rounds = 1.0
    print("\n--- 2C. REFUTATION R1: 'derived' Bound <= 2*feistel_rounds Falsified at d_rounds=1 ---")
    entry_obj = q57_mech.object_map()["multiscale_feistel_depth"]
    mid_obj = q57_mech.object_map()["mera_graph_cut_bound"]
    exit_obj = q57_mech.object_map()["mera_rt_mincut_surface"]
    m1 = q57_mech.morphism_map()["mera_feistel_maxflow_mincut"]
    m2 = q57_mech.morphism_map()["rt_cut_to_boundary_entropy_bridge"]

    d1_admissible = _in_object_domain(entry_obj, {"feistel_rounds": 1.0, "coherence_sigma": 0.5})
    print(
        f"  Morphism 1 ({m1.morphism_id}): provenance={m1.provenance!r}, "
        f"entry feistel_rounds bounds=[{entry_obj.field_map()['feistel_rounds'].lower}, "
        f"{entry_obj.field_map()['feistel_rounds'].upper}], d_rounds=1 admissible={d1_admissible}"
    )
    tracker = q57.MaxFlowAuditTracker()
    r1_violations = 0
    for n_sites in (8, 16, 32, 64, 128):
        nv, bmap, edges = q57.build_mera_primary_graph(n_sites, 1)
        cut_val = tracker.exact_min_cut(nv, bmap, edges, {1, 2, 3, 4}, n_sites)
        viol = cut_val > 2 * 1
        if viol:
            r1_violations += 1
        print(
            f"  Primary MERA N={n_sites:3d}, d_rounds=1, A={{1,2,3,4}} (L=4, off=1): "
            f"exact_min_cut={cut_val} > 2*1=2 -> VIOLATES derived law={viol}"
        )
    if d1_admissible and r1_violations == 5:
        refutations.append(
            "R1: Morphism 1 ('mera_feistel_maxflow_mincut', provenance='derived') asserts "
            "graph_mincut_bits(A) <= 2*feistel_rounds on entry domain feistel_rounds in [1.0, 16.0], "
            "but at feistel_rounds=1 on build_mera_primary_graph(N, 1) for N in {8,16,32,64,128}, "
            "A={1,2,3,4} achieves exact min_cut=4 > 2*1=2 (2.0x violation)."
        )

    # Also check Morphism 1 undeclared nonzero_guard field
    entry_field_names = {f.name for f in entry_obj.fields}
    print(
        f"  Morphism 1 nonzero_guards={list(m1.nonzero_guards)} vs src fields={sorted(entry_field_names)} "
        f"(undeclared guard field 'global_bulk_bits' not in src!)"
    )

    # 2D. Domain-preservation failure on Morphism 1 (upper) & Morphism 2 (rt_mincut_bits <= 5.0 unlinked)
    print("\n--- 2D. REFUTATION R2: Unscoped Entry [1, 16] & Unlinked rt_mincut_bits <= 5.0 ---")
    for r_val in (2.0, 3.0, 4.0, 6.0, 7.0, 16.0):
        adm = _in_object_domain(entry_obj, {"feistel_rounds": r_val, "coherence_sigma": 0.5})
        two_r = 2.0 * r_val
        print(
            f"  Entry feistel_rounds={r_val:4.1f}: admissible={adm}, "
            f"2*feistel_rounds={two_r:4.1f}, <=12.0(mid)? {two_r <= 12.0}, "
            f"<=5.0(exit)? {two_r <= 5.0}, <=4.0(exit_lc)? {two_r <= 4.0}"
        )

    print("  Actual Primary MERA N=64 worst-case min-cut vs Morphism 2 (rt_mincut_bits = graph_mincut_bits):")
    r2_counterexamples = 0
    for d_rounds in range(1, 7):
        nv, bmap, edges = q57.build_mera_primary_graph(64, d_rounds)
        worst = max(
            tracker.exact_min_cut(nv, bmap, edges, {(off + j) % 64 for j in range(L)}, 64)
            for L in (4, 8, 12, 16, 24, 32)
            for off in range(64)
        )
        in_mid = _in_object_domain(mid_obj, {"graph_mincut_bits": float(worst), "global_bulk_bits": 64.0})
        in_exit = _in_object_domain(exit_obj, {"rt_mincut_bits": float(worst), "global_bulk_bits": 64.0})
        if in_mid and not in_exit:
            r2_counterexamples += 1
        print(
            f"    N=64 d_rounds={d_rounds}: worst_cut={worst} bits -> in_mid={in_mid}, "
            f"under identity map in_exit={in_exit} (rt_mincut_bits<=5.0? {worst <= 5})"
        )

    # Check feistel_rounds=16 vs global_bulk_bits<=128 impossibility
    build_r16_error = ""
    try:
        q57.build_mera_primary_graph(128, 16)
    except ValueError as exc:
        build_r16_error = str(exc)
    print(f"  build_mera_primary_graph(N=128, d_rounds=16) raises ValueError: {build_r16_error!r}")

    if r2_counterexamples > 0 and _in_object_domain(entry_obj, {"feistel_rounds": 16.0, "coherence_sigma": 0.5}):
        refutations.append(
            "R2: Entry object multiscale_feistel_depth admits feistel_rounds in [1.0, 16.0] with no "
            "upper constraint or link to rt_mincut_bits <= 5.0 (or <= 4.0); intermediate mera_graph_cut_bound "
            "drops feistel_rounds and allows graph_mincut_bits in [0.0, 12.0]; Morphism 2 "
            "(rt_mincut_bits = graph_mincut_bits) fails domain preservation f(D_X) <= D_Y for all "
            "graph_mincut_bits in (4.0, 12.0], including actual Primary MERA N=64 min-cut=6 > 5.0 at "
            "d_rounds in {3,4,5,6} (and Q07 witness composed_df=4.0), and feistel_rounds=16 exceeds "
            "both mera_graph_cut_bound (2*16=32 > 12) and log2(global_bulk_bits)<=7."
        )

    # 2E. Over-wide global_bulk_bits in [4.0, 128.0] & degenerate zero-cut transfer witness
    print("\n--- 2E. REFUTATION R3: Over-Wide global_bulk_bits [4, 128] & Degenerate Zero-Cut Witness ---")
    r3_violations = 0
    for n_sites in (4, 8, 16, 32, 64, 128):
        nv, bmap, edges = q57.build_mera_primary_graph(n_sites, 2)
        half = n_sites // 2
        cuts = [
            tracker.exact_min_cut(nv, bmap, edges, {(off + j) % n_sites for j in range(half)}, n_sites)
            for off in range(n_sites)
        ]
        off0, mx = cuts[0], max(cuts)
        cap = 0.125 * n_sites
        in_exit_off0 = _in_object_domain(exit_obj, {"rt_mincut_bits": float(off0), "global_bulk_bits": float(n_sites)})
        in_exit_max = _in_object_domain(exit_obj, {"rt_mincut_bits": float(mx), "global_bulk_bits": float(n_sites)})
        if not in_exit_max:
            r3_violations += 1
        print(
            f"  R_small=2 N={n_sites:3d} (L={half:2d}): off0={off0}, max_shift={mx}, "
            f"0.125*N={cap:5.2f} -> off0_in_exit={in_exit_off0}, max_in_exit={in_exit_max}"
        )
    eh11_witness = chain_witnesses["cross_lab_eh11"][0]
    print(f"  Cross-lab LP transfer witness (Q57 -> EH-11): {eh11_witness}")
    if r3_violations >= 3 and eh11_witness.get("d:rt_mincut_bits") == 0.0:
        refutations.append(
            "R3: global_bulk_bits lower bound 4.0 violates exit linear constraint "
            "rt_mincut_bits <= 0.125 * global_bulk_bits even at R_small=2 for N in {4, 8, 16} "
            "(N=4 allows only rt_mincut_bits <= 0.5, impossible for any connected graph cut >= 1), "
            "causing FormalGen HiGHS LP to certify Q57 -> EH-11 via the unphysical zero-cut "
            "transfer witness {'d:rt_mincut_bits': 0.0, 'd:global_bulk_bits': 4.0}."
        )

    # Counterfactual check: tightly scoped R_small=2 mechanism STILL chains zero-search with physical witness!
    tight_entry = ObjectSpec(
        object_id=entry_obj.object_id,
        fields=(
            FieldSpec("feistel_rounds", "participation_ratio", entry_obj.fields[0].dim, "scalar", 2.0, 2.0, required=True),
            entry_obj.fields[1],
        ),
        linear_constraints=(LinearConstraint((("feistel_rounds", 1.0),), "==", 2.0, "Scoped R_small=2"),),
        witness=(("coherence_sigma", 0.5), ("feistel_rounds", 2.0)),
    )
    tight_mid = ObjectSpec(
        object_id=mid_obj.object_id,
        fields=(
            FieldSpec("graph_mincut_bits", "boundary_entropy_bits", mid_obj.fields[0].dim, "scalar", 1.0, 4.0, required=True),
            FieldSpec("global_bulk_bits", "global_entropy_bits", mid_obj.fields[1].dim, "scalar", 32.0, 128.0, required=True),
        ),
        linear_constraints=(LinearConstraint((("graph_mincut_bits", 1.0),), "<=", 4.0, "R_small=2 bound"),),
        witness=(("global_bulk_bits", 64.0), ("graph_mincut_bits", 2.0)),
    )
    tight_exit = ObjectSpec(
        object_id=exit_obj.object_id,
        fields=(
            FieldSpec("rt_mincut_bits", "boundary_entropy_bits", exit_obj.fields[0].dim, "scalar", 1.0, 4.0, required=True),
            FieldSpec("global_bulk_bits", "global_entropy_bits", exit_obj.fields[1].dim, "scalar", 32.0, 128.0, required=True),
        ),
        linear_constraints=exit_obj.linear_constraints,
        witness=(("global_bulk_bits", 64.0), ("rt_mincut_bits", 2.0)),
    )
    tight_q57 = MechanismRecord(
        mechanism_id=q57_mech.mechanism_id,
        title=q57_mech.title,
        door=q57_mech.door,
        source_ref=q57_mech.source_ref,
        objects=(tight_entry, tight_mid, tight_exit),
        morphisms=q57_mech.morphisms,
        entry_object=q57_mech.entry_object,
        exit_object=q57_mech.exit_object,
        commutativity_claims=q57_mech.commutativity_claims,
        predeclared_test_criteria=q57_mech.predeclared_test_criteria,
        parent_mechanisms=q57_mech.parent_mechanisms,
        mutation_operator=q57_mech.mutation_operator,
    )
    tp1 = assemble_domain_chain_proof([q25_mech, q07_mech, tight_q57])
    tp2 = assemble_domain_chain_proof([tight_q57, eh11_mech])
    print(
        f"  Counterfactual tightly scoped R_small=2 (feistel_rounds==2, N in [32,128], cut in [1,4]): "
        f"3-chain={tp1.zero_search_assembled}, EH-11={tp2.zero_search_assembled}, "
        f"physical_EH11_witness={tp2.transfer_witnesses[0]}"
    )

    # 2F. NumericalTestSpec tolerance boundary probe audit + shift-slope omission check
    print("\n--- 2F. NumericalTestSpec Fail-Closed Boundary Probes (11/11 Tests) ---")
    boundary_probes = [
        ("c1_rsmall2_bound_excess", 0.0, 0.0, 1e-6),
        ("c1_rsmall2_off0_slope", 0.0, 0.01, 0.010001),
        ("c1_rfull6_bound_excess", 0.0, 0.0, 1e-6),
        ("c1_rfull6_half_ratio_excess", 0.0, 0.0, 1e-6),
        ("c1_rfull6_log_beats_lin", 1.0, 0.0, 0.0),
        ("c2_std_feistel_r2", 1.0, 0.001, 0.998999),
        ("c2_std_feistel_slope", 2.0, 0.005, 1.98999),
        ("c2_shuffled_ratio_shortfall", 0.0, 0.0, 1e-6),
        ("control_maxflow_mincut_audit", 0.0, 0.0, 1.0),
        ("control_bit_reversibility", 1.0, 0.0, 299.0 / 300.0),
        ("cross_lab_eh11_zero_search_bridge", 1.0, 0.0, 0.0),
    ]
    nr_by_id = {nr["test_id"]: nr for nr in fg["numerical_results"]}
    rejected_count = 0
    for tid, pred, tol, probe_val in boundary_probes:
        rec = nr_by_id[tid]
        assert rec["predicted"] == pred and rec["rel_tol"] == tol, (tid, rec)
        res = run_numerical_test(NumericalTestSpec(tid, rec["description"], lambda v=probe_val: v, pred, tol))
        if not res["passed"]:
            rejected_count += 1
        print(
            f"  {tid:34s}: pred={pred:3.1f} tol={tol:5.3f} probe={probe_val:9.6g} "
            f"-> passed={res['passed']} (rel_err={res['relative_error']:.6g})"
        )
    # Upper-side probe on c2_std_feistel_slope
    res_hi = run_numerical_test(NumericalTestSpec("c2_std_feistel_slope_hi", "upper", lambda: 2.01001, 2.0, 0.005))
    print(
        f"  {'c2_std_feistel_slope (upper)':34s}: pred=2.0 tol=0.005 probe=  2.01001 "
        f"-> passed={res_hi['passed']} (rel_err={res_hi['relative_error']:.6g})"
    )
    print(f"  Boundary rejection tally: {rejected_count}/{len(boundary_probes)} (plus upper slope rejected={not res_hi['passed']})")

    # Check omission of mean_shift / max_shift slope in c1_rsmall2_off0_slope
    r2_grid = metrics["topology_a1_mera_primary"]["n64_r_small_2_c1_grid"]["fits"]
    off0_slope = r2_grid["offset_0"]["linear"]["slope"]
    mean_slope = r2_grid["mean_shift"]["linear"]["slope"]
    max_slope = r2_grid["max_shift"]["linear"]["slope"]
    res_max_slope = run_numerical_test(
        NumericalTestSpec("c1_rsmall2_max_shift_slope", "max_shift slope", lambda: max_slope, 0.0, 0.01)
    )
    print(
        f"  Secondary omission audit (R_small=2 L in {{4..32}}): off0_slope={off0_slope:.6f}, "
        f"mean_shift_slope={mean_slope:.6f}, max_shift_slope={max_slope:.6f} -> "
        f"feeding max_shift_slope into rel_tol=0.01 gives passed={res_max_slope['passed']} "
        f"(note: flat 0.0 for L>=8; finite-block step 3->4 occurs between L=4 and L=8)."
    )

    if rejected_count != len(boundary_probes) or res_hi["passed"]:
        refutations.append("One or more NumericalTestSpec tolerances failed to reject a boundary violation")

    passed = len(refutations) == 0
    print(f"\nAttack Surface 2 Status: {'SURVIVED' if passed else f'REFUTED ({len(refutations)} findings)'}")
    return passed, refutations


def main() -> int:
    s1_ok, s1_failures = audit_bit_level_feistel()
    s2_ok, s2_refutations = audit_formalgen_and_custody()

    all_refutations = s1_failures + s2_refutations
    print("\n========================================================================")
    print("FINAL SUMMARY")
    print("========================================================================")
    if all_refutations:
        for idx, msg in enumerate(all_refutations, start=1):
            print(f"  [{idx}] {msg}")
        print("FINAL VERDICT: REFUTATION")
        return 1

    print("  All attacks on bit-level execution and FormalGen specification failed.")
    print("FINAL VERDICT: UNREFUTED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
