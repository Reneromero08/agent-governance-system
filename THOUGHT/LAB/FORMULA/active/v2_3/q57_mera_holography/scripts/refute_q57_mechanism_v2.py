#!/usr/bin/env python3
"""Post-remediation adversarial audit #2 for Q57 (q57_mera_holography).

Lens: Bit-Level Feistel Execution & FormalGen Specification / Provenance /
Cross-Lab-Bridge Audit (Post-Remediation Verification of R1, R2, R3 + 13
NumericalTestSpec Checks + Live Lean 4.35.0 Custody).

Strictly read-only with respect to all Q57 artifacts. Writes nothing to disk
and executes zero git commands. Exits with code 1 on any REFUTATION finding
and code 0 only if every adversarial attack fails (UNREFUTED).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
Q57_DIR = SCRIPT_DIR.parent
V23_ROOT = Q57_DIR.parent
LAB_ROOT = V23_ROOT.parents[2]
FORMALGEN_DIR = LAB_ROOT / "FORMALGEN"
EH11_MECH_PATH = (
    LAB_ROOT
    / "CAT_CAS"
    / "active"
    / "entropy_hardening"
    / "eh11_holographic_rt_geometry.mechanism.json"
)
Q57_MECH_PATH = Q57_DIR / "q57_mera_holography.mechanism.json"
METRICS_PATH = Q57_DIR / "results" / "q57_metrics.json"
EVIDENCE_PATH = Q57_DIR / "results" / "evidence_q57.json"
RUNNER_PATH = SCRIPT_DIR / "run_q57_mera_holography.py"

EXPECTED_Q25_UPSTREAM_HASH = (
    "6d6e99add152015c1a2bb4d19254af4c5c8c8b3ec9da568e1936b1999783aa9a"
)

if str(FORMALGEN_DIR) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from formalgen.composer import (  # noqa: E402
    assemble_domain_chain_proof,
    validate_mechanism_diagram,
)
from formalgen.compositional_graph import CompositionalGraph  # noqa: E402
from formalgen.diagnostics import audit_evidence_file  # noqa: E402
from formalgen.loader import mechanism_from_json  # noqa: E402
from formalgen.pipeline import (  # noqa: E402
    FormalGenPipeline,
    NumericalTestSpec,
    run_numerical_test,
    source_review,
)
from formalgen.schema import ObjectSpec, sha256_record  # noqa: E402
from formalgen.typing_and_feasibility import (  # noqa: E402
    _verify_rational_witness,
    check_joint_feasibility,
    match_object_interfaces,
)
import run_q57_mera_holography as q57mod  # noqa: E402


# --------------------------------------------------------------------------- #
# Independent from-scratch Edmonds-Karp max-flow / min-cut solver
# --------------------------------------------------------------------------- #
def independent_edmonds_karp_min_cut(
    num_vertices: int,
    boundary_map: Dict[int, int],
    edges: Sequence[Tuple[int, int, int]],
    subset_a: Set[int],
    n_sites: int,
) -> int:
    """Independent integer Edmonds-Karp solver with explicit cut verification."""
    source = num_vertices
    sink = num_vertices + 1
    total_nodes = num_vertices + 2
    inf_cap = sum(cap for _, _, cap in edges) + 100
    cap: List[Dict[int, int]] = [{} for _ in range(total_nodes)]

    def add_undirected(u: int, v: int, c: int) -> None:
        cap[u][v] = cap[u].get(v, 0) + c
        cap[v][u] = cap[v].get(u, 0) + c

    def add_directed(u: int, v: int, c: int) -> None:
        cap[u][v] = cap[u].get(v, 0) + c
        cap[v].setdefault(u, 0)

    for u, v, c in edges:
        add_undirected(u, v, c)
    for site in range(n_sites):
        node = boundary_map[site]
        if site in subset_a:
            add_directed(source, node, inf_cap)
        else:
            add_directed(node, sink, inf_cap)

    flow = 0
    while True:
        parent = [-1] * total_nodes
        parent[source] = source
        queue: deque[int] = deque([source])
        while queue and parent[sink] == -1:
            u = queue.popleft()
            for v, c in cap[u].items():
                if c > 0 and parent[v] == -1:
                    parent[v] = u
                    queue.append(v)
        if parent[sink] == -1:
            break
        bottleneck = inf_cap
        v = sink
        while v != source:
            u = parent[v]
            if cap[u][v] < bottleneck:
                bottleneck = cap[u][v]
            v = u
        v = sink
        while v != source:
            u = parent[v]
            cap[u][v] -= bottleneck
            cap[v][u] += bottleneck
            v = u
        flow += bottleneck

    reachable = [False] * total_nodes
    reachable[source] = True
    rqueue: deque[int] = deque([source])
    while rqueue:
        u = rqueue.popleft()
        for v, c in cap[u].items():
            if c > 0 and not reachable[v]:
                reachable[v] = True
                rqueue.append(v)

    cut_cap = sum(c for u, v, c in edges if reachable[u] != reachable[v])
    if cut_cap != flow:
        raise AssertionError(f"Independent EK cut mismatch: flow={flow}, cut={cut_cap}")
    return flow


def point_in_object(obj: ObjectSpec, point: Dict[str, float]) -> bool:
    """Exact rational (fractions.Fraction) membership check in ObjectSpec domain."""
    vnames = [f.name for f in obj.fields]
    bounds = [(f.lower, f.upper, f.strict_lower, f.strict_upper) for f in obj.fields]
    constraints = [(dict(lc.coeffs), lc.sense, lc.rhs) for lc in obj.linear_constraints]
    candidate = [point[name] for name in vnames]
    return _verify_rational_witness(vnames, bounds, constraints, candidate)


def extract_guard_identifiers(guard_expr: str) -> List[str]:
    """Extract variable identifiers referenced in a nonzero_guards expression."""
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*", guard_expr)


def extract_circuit_edges(
    n_sites: int, d_rounds: int, use_disentanglers: bool, use_top_ring: bool
) -> Tuple[Set[Tuple[int, int]], int]:
    """Reconstruct exact undirected interaction graph from bit-level MERA gates."""
    node_id: Dict[Tuple[int, int], int] = {}
    count = 0
    for s in range(d_rounds + 1):
        for i in range(n_sites >> s):
            node_id[(s, i)] = count
            count += 1
    edges: Set[Tuple[int, int]] = set()
    xor_ops = 0
    for s in range(d_rounds):
        m_s = n_sites >> s
        if use_disentanglers:
            if m_s >= 4:
                for k in range(m_s // 2):
                    u = (2 * k + 1) % m_s
                    v = (2 * k + 2) % m_s
                    edges.add(tuple(sorted((node_id[(s, u)], node_id[(s, v)]))))
                    xor_ops += 2
            elif m_s == 2:
                edges.add(tuple(sorted((node_id[(s, 0)], node_id[(s, 1)]))))
                xor_ops += 2
        for k in range(m_s // 2):
            edges.add(tuple(sorted((node_id[(s, 2 * k)], node_id[(s + 1, k)]))))
            edges.add(tuple(sorted((node_id[(s, 2 * k + 1)], node_id[(s + 1, k)]))))
            xor_ops += 2
    if use_top_ring:
        m_top = n_sites >> d_rounds
        if m_top >= 4:
            for k in range(m_top // 2):
                u, v = 2 * k, 2 * k + 1
                edges.add(tuple(sorted((node_id[(d_rounds, u)], node_id[(d_rounds, v)]))))
                xor_ops += 1
            for k in range(m_top // 2):
                u, v = 2 * k + 1, (2 * k + 2) % m_top
                edges.add(tuple(sorted((node_id[(d_rounds, u)], node_id[(d_rounds, v)]))))
                xor_ops += 1
        elif m_top == 2:
            edges.add(tuple(sorted((node_id[(d_rounds, 0)], node_id[(d_rounds, 1)]))))
            xor_ops += 2
    return edges, xor_ops


def main() -> int:
    findings: List[str] = []

    mech = mechanism_from_json(Q57_MECH_PATH)
    eh11 = mechanism_from_json(EH11_MECH_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    evidence = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    omap = mech.object_map()
    mmap = mech.morphism_map()

    # ======================================================================= #
    # SECTION 1: R1 ELIMINATION AUDIT (SPEC, BOUNDS, GUARDS, PROVENANCE)
    # ======================================================================= #
    print("=" * 72)
    print("SECTION 1: R1 ELIMINATION & FORMALGEN SPECIFICATION AUDIT")
    print("=" * 72)

    sr = source_review(mech)
    diag_errs = validate_mechanism_diagram(mech)
    print(f"  source_review: passed={sr.passed}, issues={list(sr.issues)}")
    print(f"  validate_mechanism_diagram: {diag_errs}")
    if not sr.passed or diag_errs:
        findings.append(f"R1-SPEC: source_review/diagram failed: {sr.issues} / {diag_errs}")

    entry = omap["multiscale_feistel_depth"]
    mid = omap["mera_graph_cut_bound"]
    exit_obj = omap["mera_rt_mincut_surface"]

    fr_field = entry.field_map()["feistel_rounds"]
    fr_eq_constraints = [
        lc
        for lc in entry.linear_constraints
        if lc.coeffs == (("feistel_rounds", 1.0),) and lc.sense == "==" and lc.rhs == 2.0
    ]
    r1_entry_pinned = (
        fr_field.lower == 2.0
        and fr_field.upper == 2.0
        and (not fr_field.strict_lower)
        and (not fr_field.strict_upper)
        and len(fr_eq_constraints) == 1
    )
    print(
        f"  entry feistel_rounds bounds=[{fr_field.lower}, {fr_field.upper}], "
        f"strict=({fr_field.strict_lower},{fr_field.strict_upper}), "
        f"eq2_constraint={len(fr_eq_constraints)==1} -> pinned_to_2={r1_entry_pinned}"
    )
    if not r1_entry_pinned:
        findings.append("R1-LOOPHOLE: entry feistel_rounds is not strictly pinned to [2.0, 2.0] and == 2.0")

    # Probe off-domain feistel_rounds values (including prior R1=1.0 and R2 in {3..16})
    for r_probe in (0.0, 1.0, 1.99999, 2.0, 2.00001, 3.0, 4.0, 6.0, 7.0, 16.0):
        adm = point_in_object(entry, {"feistel_rounds": r_probe, "coherence_sigma": 0.5})
        expected_adm = r_probe == 2.0
        print(f"  entry probe feistel_rounds={r_probe:8.5f}: admissible={adm} (expected={expected_adm})")
        if adm != expected_adm:
            findings.append(f"R1-DOMAIN: entry feistel_rounds={r_probe} admissible={adm} != {expected_adm}")

    # Check EVERY object witness in exact rational arithmetic + self-feasibility
    for obj in mech.objects:
        w = obj.witness_dict()
        w_ok = (w is not None) and point_in_object(obj, w)
        tmatch = match_object_interfaces(obj, obj)
        feas = check_joint_feasibility(obj, obj, tmatch.matched_bindings)
        print(
            f"  object {obj.object_id:26s}: witness_exact_rational={w_ok} ({w}), "
            f"self_feasible={feas.feasible}, exact_rat={feas.exact_rational_verified}"
        )
        if not (w_ok and feas.feasible and feas.exact_rational_verified):
            findings.append(f"SPEC-OBJ: object {obj.object_id} failed witness or self-feasibility check")

    # Check EVERY morphism's nonzero_guards only reference declared src fields + provenance honesty
    for mor in mech.morphisms:
        src_obj = omap[mor.src]
        src_fields = set(src_obj.field_map().keys())
        undeclared: List[str] = []
        for g in mor.nonzero_guards:
            for ident in extract_guard_identifiers(g):
                if ident not in src_fields:
                    undeclared.append(ident)
        print(
            f"  morphism {mor.morphism_id:33s}: provenance={mor.provenance!r}, "
            f"guards={list(mor.nonzero_guards)}, src_fields={sorted(src_fields)}, undeclared={undeclared}"
        )
        if undeclared:
            findings.append(
                f"R1-GUARD: morphism {mor.morphism_id} nonzero_guards references undeclared src fields {undeclared}"
            )

    if mmap["mera_feistel_maxflow_mincut"].provenance != "derived":
        findings.append("PROV: mera_feistel_maxflow_mincut should be 'derived'")
    if mmap["rt_cut_to_boundary_entropy_bridge"].provenance != "assumed":
        findings.append("PROV: rt_cut_to_boundary_entropy_bridge must be tagged 'assumed'")

    # ======================================================================= #
    # SECTION 2: R2 ELIMINATION AUDIT (UNIVERSAL DOMAIN PRESERVATION f(D_X)<=D_Y)
    # ======================================================================= #
    print("\n" + "=" * 72)
    print("SECTION 2: R2 ELIMINATION & EXHAUSTIVE DOMAIN-PRESERVATION AUDIT")
    print("=" * 72)

    tracker = q57mod.MaxFlowAuditTracker()
    observed_cuts_all: Set[int] = set()
    total_subregions = 0
    ek_checked = 0
    ek_mismatches = 0
    r2_violations: List[Tuple[int, int, int, int]] = []

    for n_sites in (32, 64, 128):
        nv, bm, edges = q57mod.build_mera_primary_graph(n_sites, 2)
        min_c, max_c = 10**9, -1
        sub_count = 0
        for length in range(1, n_sites // 2 + 1):
            for offset in range(n_sites):
                subset_a = {(offset + j) % n_sites for j in range(length)}
                c_dinic = tracker.exact_min_cut(nv, bm, edges, subset_a, n_sites)
                # Independent Edmonds-Karp cross-check on boundary, odd, and full-scale points
                if length in (1, 2, 3, 4, 5, 7, 8, n_sites // 4, n_sites // 2) and offset < 8:
                    c_ek = independent_edmonds_karp_min_cut(nv, bm, edges, subset_a, n_sites)
                    ek_checked += 1
                    if c_ek != c_dinic:
                        ek_mismatches += 1
                sub_count += 1
                total_subregions += 1
                observed_cuts_all.add(c_dinic)
                if c_dinic < min_c:
                    min_c = c_dinic
                if c_dinic > max_c:
                    max_c = c_dinic
                in_mid = point_in_object(
                    mid, {"graph_mincut_bits": float(c_dinic), "global_bulk_bits": float(n_sites)}
                )
                in_exit = point_in_object(
                    exit_obj, {"rt_mincut_bits": float(c_dinic), "global_bulk_bits": float(n_sites)}
                )
                if not (1 <= c_dinic <= 4 and c_dinic <= 0.125 * n_sites and in_mid and in_exit):
                    r2_violations.append((n_sites, length, offset, c_dinic))
        print(
            f"  Primary MERA R_small=2 N={n_sites:3d} (all L in 1..{n_sites//2}, all shifts): "
            f"subregions={sub_count:4d}, range=[{min_c},{max_c}], 0.125*N={0.125*n_sites:4.1f}, "
            f"violations={sum(1 for v in r2_violations if v[0] == n_sites)}"
        )

    print(
        f"  Totals: {total_subregions} contiguous subregions checked, "
        f"achieved_cut_set={sorted(observed_cuts_all)}, "
        f"independent_EK_checked={ek_checked}, ek_mismatches={ek_mismatches}, "
        f"tracker_failures={tracker.failures}"
    )
    if r2_violations or ek_mismatches > 0 or tracker.failures > 0:
        findings.append(
            f"R2-CUT: violations={len(r2_violations)}, ek_mismatches={ek_mismatches}, tracker_failures={tracker.failures}"
        )
    if observed_cuts_all != {1, 2, 3, 4}:
        findings.append(f"R2-TIGHTNESS: expected exact achieved set {{1,2,3,4}}, got {sorted(observed_cuts_all)}")

    # Exhaustive check of Diagnostic MERA R_small=2 and Primary MERA R_full across ALL L in 1..N//2
    for n_sites, d_rounds, builder, cap_upper, label in [
        (32, 2, q57mod.build_mera_disentangler_graph, 4, "Diag MERA R=2 N=32"),
        (64, 2, q57mod.build_mera_disentangler_graph, 4, "Diag MERA R=2 N=64"),
        (128, 2, q57mod.build_mera_disentangler_graph, 4, "Diag MERA R=2 N=128"),
        (64, 6, q57mod.build_mera_primary_graph, 12, "Primary MERA R=6 N=64"),
        (128, 7, q57mod.build_mera_primary_graph, 14, "Primary MERA R=7 N=128"),
    ]:
        nv, bm, edges = builder(n_sites, d_rounds)
        mn, mx = 10**9, -1
        viol = 0
        for length in range(1, n_sites // 2 + 1):
            for offset in range(n_sites):
                subset_a = {(offset + j) % n_sites for j in range(length)}
                c = tracker.exact_min_cut(nv, bm, edges, subset_a, n_sites)
                if c < mn:
                    mn = c
                if c > mx:
                    mx = c
                if not (1 <= c <= cap_upper):
                    viol += 1
        print(f"  {label:24s}: all L in 1..{n_sites//2} range=[{mn},{mx}] <= {cap_upper}, violations={viol}")
        if viol > 0:
            findings.append(f"EXHAUSTIVE-CUT: {label} had {viol} violations above {cap_upper}")

    # Verify Morphism 2 universal domain preservation f(D_X) == D_Y and rejection of prior R2/R3 points
    mid_exit_probes = [
        (0.0, 32.0, False),
        (0.99999, 32.0, False),
        (1.0, 32.0, True),
        (4.0, 32.0, True),
        (4.00001, 32.0, False),
        (5.0, 64.0, False),
        (6.0, 64.0, False),
        (12.0, 64.0, False),
        (1.0, 4.0, False),
        (1.0, 8.0, False),
        (1.0, 16.0, False),
        (2.0, 31.99999, False),
        (4.0, 128.0, True),
        (4.0, 128.00001, False),
    ]
    for g_val, n_val, expected_ok in mid_exit_probes:
        in_m = point_in_object(mid, {"graph_mincut_bits": g_val, "global_bulk_bits": n_val})
        in_e = point_in_object(exit_obj, {"rt_mincut_bits": g_val, "global_bulk_bits": n_val})
        print(
            f"  Morphism 2 probe (cut={g_val:8.5f}, N={n_val:9.5f}): "
            f"in_mid={in_m}, in_exit={in_e}, expected={expected_ok}"
        )
        if in_m != expected_ok or in_e != expected_ok or in_m != in_e:
            findings.append(
                f"R2-MORPH2: domain mismatch at (cut={g_val}, N={n_val}): mid={in_m}, exit={in_e}, expected={expected_ok}"
            )

    # ======================================================================= #
    # SECTION 3: R3 ELIMINATION & CROSS-LAB BRIDGE (Q57 -> CAT_CAS EH-11)
    # ======================================================================= #
    print("\n" + "=" * 72)
    print("SECTION 3: R3 ELIMINATION & CROSS-LAB BRIDGE (Q57 -> EH-11)")
    print("=" * 72)

    eh11_entry = eh11.object_map()[eh11.entry_object]
    eh11_rt = eh11_entry.field_map()["rt_mincut_bits"]
    q57_rt = exit_obj.field_map()["rt_mincut_bits"]
    q57_n = exit_obj.field_map()["global_bulk_bits"]
    universal_exit_subset_eh11 = (
        q57_rt.lower is not None
        and q57_rt.upper is not None
        and eh11_rt.lower is not None
        and eh11_rt.upper is not None
        and q57_rt.lower >= eh11_rt.lower
        and q57_rt.upper <= eh11_rt.upper
        and len(eh11_entry.linear_constraints) == 0
    )
    print(
        f"  Q57.exit rt_mincut_bits=[{q57_rt.lower}, {q57_rt.upper}], "
        f"global_bulk_bits=[{q57_n.lower}, {q57_n.upper}]"
    )
    print(
        f"  EH11.entry rt_mincut_bits=[{eh11_rt.lower}, {eh11_rt.upper}] -> "
        f"universal_inclusion={universal_exit_subset_eh11}"
    )
    if not universal_exit_subset_eh11:
        findings.append("R3-BRIDGE: Q57.exit rt_mincut_bits is not universally contained in EH11.entry")

    bridge_proof = assemble_domain_chain_proof([mech, eh11])
    bridge_pipe = FormalGenPipeline()
    bridge_pipe.register_mechanism(mech, parent_receipt_hash=EXPECTED_Q25_UPSTREAM_HASH)
    bridge_pipe.register_mechanism(eh11)
    bridge_chain = bridge_pipe.certify_chain(
        ("q57_mera_holography", "cat_cas_eh11_holographic_rt_geometry")
    )
    witness = dict(bridge_proof.transfer_witnesses[0]) if bridge_proof.transfer_witnesses else {}
    witness_physical = (
        witness.get("d:rt_mincut_bits", 0.0) >= 1.0
        and witness.get("d:global_bulk_bits", 0.0) >= 32.0
    )
    # Confirm witness (rt=1, N=32) is actually realized by a real Primary MERA graph cut
    nv32, bm32, e32 = q57mod.build_mera_primary_graph(32, 2)
    realized_cut_n32_l2 = tracker.exact_min_cut(nv32, bm32, e32, {0, 1}, 32)
    witness_realized = realized_cut_n32_l2 == int(witness.get("d:rt_mincut_bits", -1))

    cg = CompositionalGraph([mech, eh11])
    cg_bench = cg.benchmark_pruning()
    cg_chains = cg.enumerate_certified_chains(max_length=3, max_chains=20)

    rec_bridge = metrics["cross_lab_bridge_eh11"]
    bridge_lock_match = bridge_chain["lean"]["lock_sha256"] == rec_bridge["lean_lock_sha256"]
    bridge_cert_match = bridge_chain["chain_certificate_sha256"] == rec_bridge["chain_certificate_sha256"]

    print(
        f"  zero_search_assembled={bridge_proof.zero_search_assembled}, "
        f"certified={bridge_chain['certified']}, lean={bridge_chain['lean']['status']}, "
        f"receipt_errors={bridge_chain['receipt_errors']}"
    )
    print(
        f"  bridge lean_lock={bridge_chain['lean']['lock_sha256']} (matches_metrics={bridge_lock_match})"
    )
    print(
        f"  bridge cert_sha={bridge_chain['chain_certificate_sha256']} (matches_metrics={bridge_cert_match})"
    )
    print(
        f"  transfer_witness={witness}, physical(rt>=1,N>=32)={witness_physical}, "
        f"realized_by_PrimaryMERA(N=32,R=2,L=2,off=0)={realized_cut_n32_l2} (match={witness_realized})"
    )
    print(
        f"  CompositionalGraph([Q57, EH11]): exact_rational_edges={cg_bench['exact_rational_edge_count']}, "
        f"total_certified_chains={cg_chains['total_certified_chains']}, "
        f"chain_ids={[c['chain_id'] for c in cg_chains['sample_chains']]}"
    )

    if not (
        bridge_proof.zero_search_assembled
        and bridge_chain["certified"]
        and bridge_chain["lean"]["status"] == "lean_kernel_verified"
        and bridge_chain["receipt_errors"] == []
        and witness_physical
        and witness_realized
        and bridge_lock_match
        and bridge_cert_match
        and cg_bench["exact_rational_edge_count"] == cg_bench["compositional_edge_count"] > 0
        and cg_chains["total_certified_chains"] == 1
    ):
        findings.append("R3-BRIDGE: cross-lab Q57 -> EH-11 bridge verification failed")

    # ======================================================================= #
    # SECTION 4: ALL 13 NumericalTestSpec FAIL-CLOSED BOUNDARY PROBES (eps=1e-5)
    # ======================================================================= #
    print("\n" + "=" * 72)
    print("SECTION 4: ALL 13 NumericalTestSpec FAIL-CLOSED BOUNDARY PROBES (eps=1e-5)")
    print("=" * 72)

    eps = 1e-5
    recorded_tests = evidence["formalgen_certification"]["numerical_results"]
    if len(recorded_tests) != 13:
        findings.append(f"NUM-COUNT: expected 13 NumericalTestSpec checks, found {len(recorded_tests)}")

    failing_probes: Dict[str, List[Tuple[str, float]]] = {
        "c1_rsmall2_bound_excess": [("excess+eps", 0.0 + eps), ("min_cut=0", 1.0)],
        "c1_rsmall2_off0_slope": [("upper+eps", 0.01 + eps), ("lower-eps", -0.01 - eps)],
        "c1_rsmall2_n64_max_shift_slope_l_ge_8": [("upper+eps", 0.01 + eps), ("lower-eps", -0.01 - eps)],
        "c1_rsmall2_n128_max_shift_slope": [("upper+eps", 0.01 + eps), ("lower-eps", -0.01 - eps)],
        "c1_rfull6_bound_excess": [("excess+eps", 0.0 + eps), ("cut=13", 1.0)],
        "c1_rfull6_half_ratio_excess": [("excess+eps", 0.0 + eps)],
        "c1_rfull6_log_beats_lin": [("1-eps", 1.0 - eps), ("false=0", 0.0)],
        "c2_std_feistel_r2": [("0.999-eps", 0.999 - eps)],
        "c2_std_feistel_slope": [("1.99-eps", 1.99 - eps), ("2.01+eps", 2.01 + eps)],
        "c2_shuffled_ratio_shortfall": [("shortfall+eps", 0.0 + eps)],
        "control_maxflow_mincut_audit": [("fail+eps", 0.0 + eps), ("1_fail", 1.0)],
        "control_bit_reversibility": [("1-eps", 1.0 - eps), ("299/300", 299.0 / 300.0)],
        "cross_lab_eh11_zero_search_bridge": [("1-eps", 1.0 - eps), ("false=0", 0.0)],
    }

    fail_closed_count = 0
    for rec_t in recorded_tests:
        tid = rec_t["test_id"]
        pred = float(rec_t["predicted"])
        tol = float(rec_t["rel_tol"])
        if tid not in failing_probes:
            findings.append(f"NUM-UNKNOWN: unexpected test_id {tid!r}")
            continue
        if not rec_t["passed"]:
            findings.append(f"NUM-RECORDED: recorded test {tid!r} did not pass")
        probe_summaries = []
        all_rejected = True
        for pname, pval in failing_probes[tid]:
            out = run_numerical_test(
                NumericalTestSpec(tid, rec_t["description"], lambda v=pval: v, pred, tol)
            )
            probe_summaries.append(f"{pname}({pval:.6g})->passed={out['passed']}")
            if out["passed"]:
                all_rejected = False
        if all_rejected:
            fail_closed_count += 1
        else:
            findings.append(f"NUM-LOOSE: {tid} failed to reject probe(s): {probe_summaries}")
        print(f"  {tid:38s}: pred={pred:3.1f} tol={tol:5.3f} | " + ", ".join(probe_summaries))
    print(f"  Fail-closed boundary rejection tally: {fail_closed_count}/{len(recorded_tests)}")

    # ======================================================================= #
    # SECTION 5: CUSTODY, LIVE LEAN 4.35.0 & BIT-FOR-BIT METRICS INTEGRITY
    # ======================================================================= #
    print("\n" + "=" * 72)
    print("SECTION 5: CUSTODY, LIVE LEAN 4.35.0 & REPRODUCIBILITY AUDIT")
    print("=" * 72)

    ev_audit_errs = audit_evidence_file(EVIDENCE_PATH)
    metrics_sha = hashlib.sha256(METRICS_PATH.read_bytes()).hexdigest()
    metrics_sha_ok = metrics_sha == evidence["metrics_sha256"]
    record_sha = mech.sha256()
    record_sha_ok = (
        record_sha == evidence["formalgen_certification"]["record_sha256"]
        and record_sha == evidence["receipt"]["pre_sha256"]
    )
    parent_link_ok = (
        evidence["receipt"]["parent_receipt_hash"]
        == evidence["formalgen_certification"]["mechanism_receipt_hash"]
    )
    upstream_ok = (
        evidence["formalgen_certification"]["upstream_receipt_hash"] == EXPECTED_Q25_UPSTREAM_HASH
        and evidence["upstream_q25_receipt_hash"] == EXPECTED_Q25_UPSTREAM_HASH
    )
    clean_ev = {
        k: v for k, v in evidence.items() if k not in ("receipt", "formalgen_certification")
    }
    post_sha_ok = evidence["receipt"]["post_sha256"] == sha256_record(clean_ev)

    # Live standalone Lean 4.35.0 registration with exact recorded numerical test values
    live_pipe = FormalGenPipeline()
    replay_specs = [
        NumericalTestSpec(
            test_id=r["test_id"],
            description=r["description"],
            evaluator=(lambda val=r["actual"]: float(val)),
            predicted=float(r["predicted"]),
            rel_tol=float(r["rel_tol"]),
        )
        for r in recorded_tests
    ]
    live_rec = live_pipe.register_mechanism(
        mech,
        numerical_tests=replay_specs,
        parent_receipt_hash=EXPECTED_Q25_UPSTREAM_HASH,
    )
    live_lean_ok = (
        live_rec.accepted
        and live_rec.lean_certification["status"] == "lean_kernel_verified"
        and live_rec.lean_certification["lock_sha256"]
        == evidence["formalgen_certification"]["lean_lock_sha256"]
    )
    live_mech_rcpt_ok = (
        live_rec.canonical_receipt["receipt_hash"]
        == evidence["formalgen_certification"]["mechanism_receipt_hash"]
    )

    # ASCII purity check on all audited files
    ascii_ok = True
    for p in (Q57_MECH_PATH, RUNNER_PATH, METRICS_PATH, EVIDENCE_PATH):
        non_ascii = sum(1 for b in p.read_bytes() if b >= 128)
        if non_ascii > 0:
            ascii_ok = False
            findings.append(f"ASCII: {p.name} contains {non_ascii} non-ASCII bytes")

    # Bit-for-bit in-memory recomputation of key sweeps/controls vs q57_metrics.json
    recomp_tracker = q57mod.MaxFlowAuditTracker()
    nv, bm, ed = q57mod.build_mera_primary_graph(32, 2)
    a1_32 = q57mod.evaluate_all_shifts_sweep(recomp_tracker, 32, nv, bm, ed, [2, 4, 8, 12, 16])
    nv, bm, ed = q57mod.build_mera_primary_graph(64, 2)
    a1_64_c1 = q57mod.evaluate_all_shifts_sweep(recomp_tracker, 64, nv, bm, ed, [4, 8, 12, 16, 24, 32])
    nv, bm, ed = q57mod.build_mera_primary_graph(64, 6)
    a1_64_r6 = q57mod.evaluate_all_shifts_sweep(recomp_tracker, 64, nv, bm, ed, [2, 4, 8, 12, 16, 24, 32])
    nv, bm, ed = q57mod.build_standard_feistel_graph(64, 2)
    b_64 = q57mod.evaluate_all_shifts_sweep(recomp_tracker, 64, nv, bm, ed, [2, 4, 8, 12, 16, 24, 32])
    rev_check = q57mod.run_reversibility_controls(q57mod.SEEDS["reversibility_64bit"], n_trials=50)
    recomp_ok = (
        a1_32 == metrics["topology_a1_mera_primary"]["n32_r_small_2"]
        and a1_64_c1 == metrics["topology_a1_mera_primary"]["n64_r_small_2_c1_grid"]
        and a1_64_r6 == metrics["topology_a1_mera_primary"]["n64_r_full_6"]
        and b_64 == metrics["topology_b_standard_feistel"]["n64_r_small_2"]
        and rev_check == metrics["controls"]["bit_reversibility_64bit"]
        and recomp_tracker.failures == 0
    )

    print(f"  audit_evidence_file(evidence_q57.json): {ev_audit_errs}")
    print(f"  metrics_sha256 match: {metrics_sha_ok} ({metrics_sha})")
    print(f"  record_sha256 & receipt.pre_sha256 match: {record_sha_ok} ({record_sha})")
    print(
        f"  parent_receipt_hash == mechanism_receipt_hash: {parent_link_ok} "
        f"({evidence['formalgen_certification']['mechanism_receipt_hash']})"
    )
    print(f"  upstream_receipt_hash matches Q25: {upstream_ok} ({EXPECTED_Q25_UPSTREAM_HASH})")
    print(f"  receipt.post_sha256 == sha256_record(clean_evidence): {post_sha_ok}")
    print(
        f"  live Lean 4.35.0: status={live_rec.lean_certification['status']}, "
        f"accepted={live_rec.accepted}, lock_match={live_lean_ok} "
        f"({live_rec.lean_certification['lock_sha256']})"
    )
    print(f"  live recomputed mechanism_receipt_hash exact match: {live_mech_rcpt_ok}")
    print(f"  ASCII-only across all 4 Q57 artifacts: {ascii_ok}")
    print(f"  In-memory recomputation matches q57_metrics.json bit-for-bit: {recomp_ok}")

    if not (
        ev_audit_errs == []
        and metrics_sha_ok
        and record_sha_ok
        and parent_link_ok
        and upstream_ok
        and post_sha_ok
        and live_lean_ok
        and live_mech_rcpt_ok
        and ascii_ok
        and recomp_ok
    ):
        findings.append("CUSTODY: one or more custody, Lean lock, or reproducibility checks failed")

    # ======================================================================= #
    # SECTION 6: BIT-LEVEL FEISTEL REVERSIBILITY, GRAPH MATCH & BOTTLENECK
    # ======================================================================= #
    print("\n" + "=" * 72)
    print("SECTION 6: BIT-LEVEL FEISTEL EXECUTION, GRAPH MATCH & BOTTLENECK")
    print("=" * 72)

    rng = random.Random(20261299)
    rev_conditions = [
        ("primary_n32_r2", 32, 2, False, True, "mera"),
        ("primary_n64_r2", 64, 2, False, True, "mera"),
        ("primary_n64_r6", 64, 6, False, True, "mera"),
        ("diag_n32_r2", 32, 2, True, False, "mera"),
        ("diag_n64_r2", 64, 2, True, False, "mera"),
        ("diag_n64_r6", 64, 6, True, False, "mera"),
        ("std_n64_r2", 64, 2, False, False, "std"),
        ("std_n64_r6", 64, 6, False, False, "std"),
        ("primary_n128_r2", 128, 2, False, True, "mera"),
        ("primary_n128_r7", 128, 7, False, True, "mera"),
        ("diag_n128_r2", 128, 2, True, False, "mera"),
        ("diag_n128_r7", 128, 7, True, False, "mera"),
    ]
    for label, n_bits, d_rounds, use_dis, use_top, kind in rev_conditions:
        exact = 0
        res_bits = 0
        changed = 0
        key_dep = 0
        for _ in range(200):
            k1 = rng.randbytes(16)
            k2 = rng.randbytes(16)
            while k2 == k1:
                k2 = rng.randbytes(16)
            if kind == "std":
                val = rng.getrandbits(64)
                f1 = q57mod.standard_feistel_forward(val, d_rounds, k1)
                f2 = q57mod.standard_feistel_forward(val, d_rounds, k2)
                rec = q57mod.standard_feistel_inverse(f1, d_rounds, k1)
                rb = (val ^ rec).bit_count()
                if rb == 0:
                    exact += 1
                res_bits += rb
                if f1 != val:
                    changed += 1
                if f1 != f2:
                    key_dep += 1
            else:
                bits = [rng.getrandbits(1) for _ in range(n_bits)]
                f1 = q57mod.mera_feistel_forward(
                    bits, d_rounds, k1, use_disentanglers=use_dis, use_top_ring=use_top
                )
                f2 = q57mod.mera_feistel_forward(
                    bits, d_rounds, k2, use_disentanglers=use_dis, use_top_ring=use_top
                )
                rec = q57mod.mera_feistel_inverse(
                    f1, d_rounds, k1, use_disentanglers=use_dis, use_top_ring=use_top
                )
                rb = sum(a != b for a, b in zip(bits, rec))
                if rb == 0:
                    exact += 1
                res_bits += rb
                if f1 != bits:
                    changed += 1
                if f1 != f2:
                    key_dep += 1
        print(
            f"  {label:16s}: exact={exact}/200, res_bits={res_bits}, "
            f"changed={changed}/200, key_dep={key_dep}/200"
        )
        if exact != 200 or res_bits != 0 or changed != 200 or key_dep != 200:
            findings.append(f"FEISTEL-REV: {label} failed reversibility or nontriviality")

    # Exact gate-graph to min-cut graph equivalence
    graph_match_cases = [
        ("Primary N=32  R=2", 32, 2, False, True, q57mod.build_mera_primary_graph),
        ("Primary N=64  R=2", 64, 2, False, True, q57mod.build_mera_primary_graph),
        ("Primary N=64  R=6", 64, 6, False, True, q57mod.build_mera_primary_graph),
        ("Primary N=128 R=2", 128, 2, False, True, q57mod.build_mera_primary_graph),
        ("Primary N=128 R=7", 128, 7, False, True, q57mod.build_mera_primary_graph),
        ("Diag    N=32  R=2", 32, 2, True, False, q57mod.build_mera_disentangler_graph),
        ("Diag    N=64  R=2", 64, 2, True, False, q57mod.build_mera_disentangler_graph),
        ("Diag    N=64  R=6", 64, 6, True, False, q57mod.build_mera_disentangler_graph),
    ]
    for name, n_sites, d_rounds, use_dis, use_top, builder in graph_match_cases:
        _, _, ge = builder(n_sites, d_rounds)
        gset = {tuple(sorted((u, v))) for u, v, _ in ge}
        cset, xops = extract_circuit_edges(n_sites, d_rounds, use_dis, use_top)
        matched = gset == cset
        print(
            f"  {name}: |E_graph|={len(gset):3d}, |E_circuit|={len(cset):3d}, "
            f"xor_ops={xops:3d}, exact_edge_match={matched}"
        )
        if not matched:
            findings.append(f"CIRCUIT-GRAPH: {name} edge-set mismatch")

    # Bit-level information bottleneck on offset=0 (cut=2) and worst shift offset=1, L=8 (cut=4)
    rng_ib = random.Random(20261300)
    for n_sites, length, offset, expected_cut in [(32, 16, 0, 2), (64, 32, 0, 2), (64, 8, 1, 4)]:
        subset_a = {(offset + j) % n_sites for j in range(length)}
        a_list = sorted(subset_a)
        ac_list = [i for i in range(n_sites) if i not in subset_a]
        max_out_distinct = 0
        max_in_distinct = 0
        for _ in range(15):
            key = rng_ib.randbytes(16)
            base = [rng_ib.getrandbits(1) for _ in range(n_sites)]
            outs_ac = set()
            for _ in range(128):
                st = list(base)
                for idx in a_list:
                    st[idx] = rng_ib.getrandbits(1)
                fw = q57mod.mera_feistel_forward(
                    st, 2, key, use_disentanglers=False, use_top_ring=True
                )
                outs_ac.add(tuple(fw[i] for i in ac_list))
            outs_a = set()
            for _ in range(128):
                st = list(base)
                for idx in ac_list:
                    st[idx] = rng_ib.getrandbits(1)
                fw = q57mod.mera_feistel_forward(
                    st, 2, key, use_disentanglers=False, use_top_ring=True
                )
                outs_a.add(tuple(fw[i] for i in a_list))
            max_out_distinct = max(max_out_distinct, len(outs_ac))
            max_in_distinct = max(max_in_distinct, len(outs_a))
        total_bits = math.log2(max_out_distinct) + math.log2(max_in_distinct)
        ok_ib = total_bits <= expected_cut + 1e-9
        print(
            f"  Bit-bottleneck N={n_sites} L={length:2d} off={offset} (graph_cut={expected_cut}): "
            f"distinct_Ac={max_out_distinct}, distinct_A={max_in_distinct}, "
            f"log2_sum={total_bits:.2f} <= {expected_cut} -> ok={ok_ib}"
        )
        if not ok_ib:
            findings.append(f"BIT-BOTTLENECK: N={n_sites} L={length} off={offset} exceeded graph cut {expected_cut}")

    # 100-seed fresh wire-shuffled control sensitivity check
    for label, n_sites, d_rounds, length, mera_max in [
        ("Primary N=64 R=2 L=32", 64, 2, 32, 4),
        ("Primary N=64 R=6 L=32", 64, 6, 32, 6),
    ]:
        nv, bm, ed = q57mod.build_mera_primary_graph(n_sites, d_rounds)
        shuf = q57mod.evaluate_wire_shuffled_control(tracker, n_sites, nv, bm, ed, length, 100, 999999)
        ratio = shuf["mean"] / float(mera_max)
        print(
            f"  100-seed shuffle {label}: mean={shuf['mean']:.2f}, range=[{shuf['min']},{shuf['max']}], "
            f"mean/mera_max={ratio:.2f}x >= 3.0x -> ok={ratio >= 3.0}"
        )
        if ratio < 3.0:
            findings.append(f"SHUFFLE-SEED: {label} 100-seed ratio {ratio:.2f}x < 3.0x")

    # ======================================================================= #
    # FINAL SUMMARY
    # ======================================================================= #
    print("\n" + "=" * 72)
    print("FINAL SUMMARY")
    print("=" * 72)
    if findings:
        for i, item in enumerate(findings, 1):
            print(f"  [{i}] {item}")
        print("FINAL VERDICT: REFUTATION")
        return 1
    print("  0 refutation findings across R1/R2/R3, 10752 exhaustive R_small=2 subregions,")
    print("  Q57->EH-11 bridge, 13/13 NumericalTestSpec probes, Lean 4.35.0 custody,")
    print("  and 200-trial bit-level Feistel / graph-equivalence / bottleneck checks.")
    print("FINAL VERDICT: UNREFUTED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
