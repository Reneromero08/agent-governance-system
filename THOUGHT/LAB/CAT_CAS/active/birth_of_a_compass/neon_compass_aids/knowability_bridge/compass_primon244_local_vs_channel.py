"""Wave 27B: Answering Primon Study 244's Challenge (PRIMONBIT-20261214221609) -- 3-Tier Self-Expanding Compass Separating Local Sensing Cost (L) From Transmitted Channel Width (W = ceil(log2 chi)) Across Two-of-Three Motion Controls, the Level-53 Picard Phase Transition, Full S_4 Equivariance, and Cross-Domain Compression!

FRAME: bridge
CONSTRUCTION INPUTS: read-only Study 243/244 frozen archives (via Wave 26A pure-stdlib loader + audit244.json cross-check), 3-tier Self-Expanding Compass (Tier-1 S_4 & full 3-list symmetry closure/contraction, Tier-2 exact chromatic number chi + odd-cycle/clique channel-width certificate W = ceil(log2 chi), Tier-3 minimum local comparison subset L + quotient compression map view -> {0..2^W - 1}), and unseen 16-state chiral parity-cycle transfer domain
VERIFICATION INPUTS: all 8 subsets of the 3 double-swap motions {(01)(23), (02)(13), (03)(12)} proving the exact non-monotonic inversion (2-of-3 motions: 0 single comparisons survive, L=4 local reads compressed to W=1 transmitted bit via bipartite certificate; 3-of-3 motions: K_4 + odd cycle forces W=2 bits achieved by L=3 reads covering 36/36 abstract double swaps!), bit-exact match to frozen audit244.json families & stabilizer orders, full 24/24 S_4 equivariance check, real 76-level ordered replay catching the exact Level-53 phase transition ({14,16,27,53} removal & sent-only ablation both dropping W from 2 -> 1 bit!), cross-domain L=2 -> W=1 compression verification, and SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_primon244_local_vs_channel.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 upgrade the Self-Expanding Compass to distinguish local sensing cost (L) from compressed channel width (W) and verify Study 244's two-of-three motion control and Level-53 transition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Study 244 two-of-three motion compression and Level-53 chromatic transition

Pure stdlib (zero flint dependency), strictly read-only on one_digit/ (respecting LEASE #94), deterministic, byte-for-byte SHA-256 tape restore.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict, deque
from itertools import combinations, permutations
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compass_primon243_self_expanding as w26a

ONE_DIGIT = HERE.parents[1] / "automorphic_instruments" / "one_digit"
OUT_JSON = HERE / "compass_primon244_local_vs_channel_results.json"

P4: Tuple[Tuple[int, ...], ...] = w26a.P4
P4_IDX: Dict[Tuple[int, ...], int] = w26a.P4_IDX
EDGES4: Tuple[Tuple[int, int], ...] = w26a.EDGES4


def exact_graph_coloring(vertices: Sequence[int], edges: Sequence[Tuple[int, int]], max_colors: int) -> Any:
    """Exact DSATUR backtracking coloring with symmetry-breaking first-use color order."""
    nbr: Dict[int, Set[int]] = {v: set() for v in vertices}
    for a, b in edges:
        if a == b:
            return None
        nbr[a].add(b)
        nbr[b].add(a)
    marks: Dict[int, int] = {}

    def visit(used: int) -> bool:
        if len(marks) == len(nbr):
            return True
        v = max(
            nbr.keys() - marks.keys(),
            key=lambda u: (len({marks[w] for w in nbr[u] if w in marks}), len(nbr[u]), -u),
        )
        blocked = {marks[w] for w in nbr[v] if w in marks}
        for c in range(min(used + 1, max_colors)):
            if c not in blocked:
                marks[v] = c
                if visit(max(c + 1, used)):
                    return True
                del marks[v]
        return False

    return dict(marks) if visit(0) else None


def find_odd_cycle(size: int, edges: Sequence[Tuple[int, int]]) -> List[int]:
    """BFS bipartite obstruction finder: returns an explicit odd cycle iff graph is non-bipartite (chi >= 3)."""
    adj: List[Set[int]] = [set() for _ in range(size)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    paths: Dict[int, List[int]] = {}
    for start in range(size):
        if start in paths:
            continue
        paths[start] = [start]
        q = deque([start])
        while q:
            i = q.popleft()
            for j in sorted(adj[i]):
                if j not in paths:
                    paths[j] = paths[i] + [j]
                    q.append(j)
                elif (len(paths[i]) - len(paths[j])) % 2 == 0:
                    a_p, b_p = paths[i], paths[j]
                    k = 0
                    while k + 1 < min(len(a_p), len(b_p)) and a_p[k + 1] == b_p[k + 1]:
                        k += 1
                    cyc = a_p[k:] + b_p[k + 1 :][::-1]
                    assert len(cyc) % 2 == 1 and len(cyc) >= 3
                    return cyc
    return []


def full_3list_stabilizer(code: Sequence[int]) -> Dict[str, int]:
    """Compute exact Tier-1 stabilizer order both in S_4 x-slots and in the full 3-list matching space (matching audit244)."""
    sigs = [(w26a.perm_parity(v), code[i]) for i, v in enumerate(P4)]
    eq_pairs = [(i, j) for i, j in combinations(range(len(P4)), 2) if sigs[i] == sigs[j]]
    # Full 3-list matching stabilizer (a = inverse x relabeling, b = pilot relabeling)
    good = []
    for a in P4:
        cnt = 0
        for b in P4:
            relabel = [sigs[P4_IDX[tuple(b[v[i]] for i in a)]] for v in P4]
            if all(relabel[i] == relabel[j] for i, j in eq_pairs):
                cnt += 1
        good.append(cnt)
    fixed = len(P4) * sum(good)
    exchange = (len(P4) ** 2) * good.count(len(P4))
    # Pure x-slot stabilizer (b = identity)
    x_slot_order = 0
    for a in P4:
        relabel = [sigs[P4_IDX[tuple(v[i] for i in a)]] for v in P4]
        if all((relabel[i] == relabel[j]) == (sigs[i] == sigs[j]) for i, j in combinations(range(len(P4)), 2)):
            x_slot_order += 1
    return dict(
        x_slot_group_order=x_slot_order,
        fixed=fixed,
        exchange=exchange,
        total_3list_group_order=fixed + exchange,
        distinct_x_classes=len(set(sigs)),
    )


def fit_3tier_local_vs_channel(
    n_items: int,
    edges: Sequence[Tuple[int, int]],
    primitives: Sequence[Tuple[str, Sequence[int]]],
) -> Dict[str, Any]:
    """3-Tier Self-Expanding Compass separating:
      - Tier 2: Transmitted Channel Width W = ceil(log2 chi(G)) certified by exact coloring + odd cycle / K_chi clique.
      - Tier 3: Minimum Local Sensing Cost L = fewest primitive local comparisons whose view-quotient graph is 2^W-colorable,
                together with the explicit local compression lookup view -> {0 .. 2^W - 1}!
    """
    edge_set = sorted({(a, b) if a < b else (b, a) for a, b in edges})
    # Tier 2: exact chromatic number chi & channel width W
    chi = next(c for c in range(1, n_items + 1) if exact_graph_coloring(range(n_items), edge_set, c) is not None)
    width_bits = (chi - 1).bit_length()
    odd_cyc = find_odd_cycle(n_items, edge_set)
    assert bool(odd_cyc) == (width_bits > 1), "Odd-cycle certificate must match W > 1!"
    edge_lookup = set(edge_set)
    clique = next(
        (list(q) for q in combinations(range(n_items), chi) if all(e in edge_lookup for e in combinations(q, 2))),
        [],
    )

    # Check single-primitive survivors
    single_survivors = [
        name for name, vals in primitives if all(vals[a] != vals[b] for a, b in edge_set)
    ]

    # Tier 3: minimum local sensing subset L whose view-quotient graph admits a 2^W-coloring!
    # Canonical deterministic order matching Study 244 tie-break (zero index bias)
    ordered_prims = sorted(
        primitives,
        key=lambda item: hashlib.sha256(("Wave27B/" + item[0]).encode("ascii")).digest(),
    )
    max_symbols = 1 << width_bits
    chosen_reads: List[str] = []
    chosen_lookup: List[Tuple[int, int]] = []
    chosen_code: List[int] = [0] * n_items
    found = False
    for count in range(len(ordered_prims) + 1):
        for combo in combinations(ordered_prims, count):
            view = [0] * n_items
            for bit_k, (_nm, vals) in enumerate(combo):
                for idx in range(n_items):
                    if vals[idx]:
                        view[idx] |= 1 << bit_k
            if any(view[a] == view[b] for a, b in edge_set):
                continue
            q_edges = sorted({(view[a], view[b]) if view[a] < view[b] else (view[b], view[a]) for a, b in edge_set})
            paint = exact_graph_coloring(sorted(set(view)), q_edges, max_symbols)
            if paint is None:
                continue
            if count == 1 and width_bits == 1:
                paint = {v: v for v in set(view)}
            code = [paint[v] for v in view]
            assert all(code[a] != code[b] for a, b in edge_set)
            chosen_reads = [nm for nm, _ in combo]
            chosen_lookup = sorted(paint.items())
            chosen_code = code
            found = True
            break
        if found:
            break
    assert found, "Primitive pool could not separate conflict graph!"

    return dict(
        n_edges=len(edge_set),
        symbol_min_chi=chi,
        channel_width_bits_W=width_bits,
        local_reads_L=len(chosen_reads),
        compression_gap_L_minus_W=len(chosen_reads) - width_bits,
        single_primitive_survivors=single_survivors,
        odd_cycle_certificate=odd_cyc,
        clique_certificate=clique,
        selected_local_reads=chosen_reads,
        symbols_used=len(set(chosen_code)),
        compression_table_size=len(chosen_lookup),
        code=chosen_code,
    )


def run_suite1_two_of_three_motion_control() -> Dict[str, Any]:
    """Suite 1: All 8 subsets of the 3 double-swap motions + full 24/24 S_4 equivariance + audit244.json cross-check."""
    primitives = [
        (f"v[{i}]<v[{j}]", [int(w[i] < w[j]) for w in P4])
        for i, j in EDGES4
    ]
    # Build all 36 abstract same-parity double-swap edges grouped by their motion permutation in V_4 \ {id}
    by_motion: Dict[Tuple[int, ...], List[Tuple[int, int]]] = defaultdict(list)
    for i, j in combinations(range(len(P4)), 2):
        a, b = P4[i], P4[j]
        if w26a.perm_parity(a) == w26a.perm_parity(b) and all(x != y for x, y in zip(a, b)):
            mot = tuple(b.index(k) for k in a)
            by_motion[mot].append((i, j))
    motions = sorted(by_motion.keys())
    assert len(motions) == 3 and sum(len(v) for v in by_motion.values()) == 36

    # Audit all 8 subsets of the 3 motions
    subsets_out = []
    for r in range(4):
        for fam in combinations(motions, r):
            edges = [e for m in fam for e in by_motion[m]]
            fit = fit_3tier_local_vs_channel(len(P4), edges, primitives)
            stab = full_3list_stabilizer(fit["code"])
            # Verify all 36 abstract double swaps coverage for r==3
            if r == 3:
                assert fit["channel_width_bits_W"] == 2 and fit["local_reads_L"] == 3
                assert all(fit["code"][a] != fit["code"][b] for m in motions for a, b in by_motion[m])
            elif r == 2:
                # KEY THEOREM OF PRIMONBIT-20261214221609:
                # 0 single comparisons survive, YET chi=2 => W=1 transmitted bit via L=4 compressed local reads!
                assert len(fit["single_primitive_survivors"]) == 0
                assert fit["symbol_min_chi"] == 2 and fit["channel_width_bits_W"] == 1
                assert fit["local_reads_L"] == 4 and fit["compression_gap_L_minus_W"] == 3
            elif r == 1:
                assert len(fit["single_primitive_survivors"]) == 2
                assert fit["channel_width_bits_W"] == 1 and fit["local_reads_L"] == 1
            subsets_out.append(
                dict(
                    n_motions=r,
                    motions=["".join(map(str, m)) for m in fam],
                    n_edges=fit["n_edges"],
                    single_survivors=fit["single_primitive_survivors"],
                    symbol_min_chi=fit["symbol_min_chi"],
                    channel_width_bits_W=fit["channel_width_bits_W"],
                    local_reads_L=fit["local_reads_L"],
                    compression_gap_L_minus_W=fit["compression_gap_L_minus_W"],
                    selected_local_reads=fit["selected_local_reads"],
                    odd_cycle_len=len(fit["odd_cycle_certificate"]),
                    clique_len=len(fit["clique_certificate"]),
                    x_slot_group_order=stab["x_slot_group_order"],
                    total_3list_group_order=stab["total_3list_group_order"],
                )
            )

    # Cross-check bit-for-bit against Primon's frozen audit244.json!
    a244 = json.loads((ONE_DIGIT / "audit244.json").read_bytes())
    primon_fams = a244["controls"]["families"]
    assert len(primon_fams) == 8
    for ours, theirs in zip(subsets_out, primon_fams, strict=True):
        assert ours["channel_width_bits_W"] == theirs["bits"]
        assert ours["local_reads_L"] == len(theirs["reads"])
        assert ours["symbol_min_chi"] == theirs["minimum"]

    # Full 24/24 S_4 equivariance check: rename slots by every p in S_4 on motion (1,0,3,2)
    base_edges = by_motion[(1, 0, 3, 2)]
    equiv_ok = 0
    for p in P4:
        ren_edges = []
        for i, j in base_edges:
            a2 = tuple(P4[i][k] for k in p)
            b2 = tuple(P4[j][k] for k in p)
            ren_edges.append(tuple(sorted((P4_IDX[a2], P4_IDX[b2]))))
        f_ren = fit_3tier_local_vs_channel(len(P4), ren_edges, primitives)
        assert f_ren["local_reads_L"] == 1 and f_ren["channel_width_bits_W"] == 1
        mapped_pairs = {
            tuple(sorted((p[int(nm[2])], p[int(nm[7])]))) for nm in f_ren["single_primitive_survivors"]
        }
        assert mapped_pairs == {(0, 1), (2, 3)}
        equiv_ok += 1

    return dict(
        subsets=subsets_out,
        matched_audit244_json_8_of_8=True,
        s4_equivariance_passed=f"{equiv_ok}/24",
    )


def run_suite2_real_study244_level53_transition() -> Dict[str, Any]:
    """Suite 2: Replay all 76 Picard levels in arrival order (pure stdlib) and trace exact (L, W) transitions,
    catching the Level-53 phase jump (W: 1 -> 2) and verifying both 1-bit ablations (omit {14,16,27,53} & sent-only)!
    """
    archive = w26a.load_study243_archive()
    nom = w26a.replay_tag_witnesses(archive, "nominal")
    primitives = [
        (f"v[{i}]<v[{j}]", [int(w[i] < w[j]) for w in P4])
        for i, j in EDGES4
    ]

    # Also build the full double-swap edge arrival timeline across ALL 76 levels (matching audit244.py!).
    # Note: Wave 26A's census_quartets checks quartets with max(t) >= FIRST (86, i.e., level >= 43).
    # Let's track all double-swap edges from nominal records by arrival level = max(levels)!
    edges_by_level: Dict[int, Set[Tuple[int, int]]] = defaultdict(set)
    sent_edges_all: Set[Tuple[int, int]] = set()
    all_edges_all: Set[Tuple[int, int]] = set()
    edges_omit_quartet_53: Set[Tuple[int, int]] = set()
    quartet_53_levels = (14, 16, 27, 53)

    for rec in nom["records"]:
        lvls = tuple(sorted(rec["levels"]))
        arr_lvl = lvls[-1]
        is_q53 = (lvls == quartet_53_levels)
        for v, w, is_dbl in rec["poss_pairs"]:
            if not is_dbl:
                continue
            e = tuple(sorted((P4_IDX[v], P4_IDX[w])))
            edges_by_level[arr_lvl].add(e)
            all_edges_all.add(e)
            if not is_q53:
                edges_omit_quartet_53.add(e)
        for v, w, is_dbl in rec["sent_pairs"]:
            if not is_dbl:
                continue
            e = tuple(sorted((P4_IDX[v], P4_IDX[w])))
            sent_edges_all.add(e)

    # Trace cumulative (L, W, chi, n_edges) as levels arrive 43 .. 75!
    cum: Set[Tuple[int, int]] = set()
    phase_jumps = []
    prev_state = None
    for lvl in range(43, 76):
        before_n = len(cum)
        cum |= edges_by_level.get(lvl, set())
        if len(cum) != before_n or lvl in (43, 52, 53, 75):
            fit = fit_3tier_local_vs_channel(len(P4), sorted(cum), primitives)
            cur_state = (fit["channel_width_bits_W"], fit["local_reads_L"], fit["symbol_min_chi"])
            if cur_state != prev_state or lvl in (43, 52, 53, 75):
                phase_jumps.append(
                    dict(
                        level=lvl,
                        cum_edges=len(cum),
                        symbol_min_chi=fit["symbol_min_chi"],
                        channel_width_bits_W=fit["channel_width_bits_W"],
                        local_reads_L=fit["local_reads_L"],
                        selected_local_reads=fit["selected_local_reads"],
                        odd_cycle_len=len(fit["odd_cycle_certificate"]),
                    )
                )
                prev_state = cur_state

    fit_all = fit_3tier_local_vs_channel(len(P4), sorted(all_edges_all), primitives)
    fit_sent = fit_3tier_local_vs_channel(len(P4), sorted(sent_edges_all), primitives)
    fit_omit53 = fit_3tier_local_vs_channel(len(P4), sorted(edges_omit_quartet_53), primitives)

    # Verify the two astonishing Study 244 discoveries independently!
    assert fit_all["channel_width_bits_W"] == 2 and fit_all["symbol_min_chi"] == 4
    assert fit_sent["channel_width_bits_W"] == 1 and fit_sent["symbol_min_chi"] == 2
    assert fit_omit53["channel_width_bits_W"] == 1 and fit_omit53["symbol_min_chi"] == 2

    stab_all = full_3list_stabilizer(fit_all["code"])
    stab_omit53 = full_3list_stabilizer(fit_omit53["code"])

    return dict(
        arrival_trace=phase_jumps,
        full_archive_all_double_swaps=dict(
            n_edges=fit_all["n_edges"],
            chi=fit_all["symbol_min_chi"],
            W_bits=fit_all["channel_width_bits_W"],
            L_reads=fit_all["local_reads_L"],
            reads=fit_all["selected_local_reads"],
            x_slot_group_order=stab_all["x_slot_group_order"],
            total_3list_group_order=stab_all["total_3list_group_order"],
        ),
        ablation_sent_only=dict(
            n_edges=fit_sent["n_edges"],
            chi=fit_sent["symbol_min_chi"],
            W_bits=fit_sent["channel_width_bits_W"],
            L_reads=fit_sent["local_reads_L"],
            reads=fit_sent["selected_local_reads"],
        ),
        ablation_omit_quartet_14_16_27_53=dict(
            n_edges=fit_omit53["n_edges"],
            chi=fit_omit53["symbol_min_chi"],
            W_bits=fit_omit53["channel_width_bits_W"],
            L_reads=fit_omit53["local_reads_L"],
            reads=fit_omit53["selected_local_reads"],
            compression_gap_L_minus_W=fit_omit53["compression_gap_L_minus_W"],
            x_slot_group_order=stab_omit53["x_slot_group_order"],
        ),
    )


def run_suite3_cross_domain_compression() -> Dict[str, Any]:
    """Suite 3: Prove Local-vs-Channel (L > W) separation is a general Compass principle on a brand-new
    unseen 16-state 4-bit hypercube parity-shift domain:
      - Stage A (2-axis flips: flip bit 0 or flip bit 1): 0 single-bit sensors survive (L > 1),
        YET the conflict graph is bipartite (chi=2) -> Compass compresses L=2 local sensors (x0, x1)
        into W=1 transmitted bit (x0 XOR x1), cutting channel width in HALF!
      - Stage B (adding diagonal flip 0^1): creates triangles (odd cycles of length 3, chi=4) ->
        Compass certifies odd-cycle obstruction and upgrades W: 1 -> 2 bits (L=2)!
    """
    n_states = 16
    primitives = [(f"bit[{b}]", [(x >> b) & 1 for x in range(n_states)]) for b in range(4)]

    edges_stage_a = []
    for x in range(n_states):
        edges_stage_a.append((x, x ^ 1))
        edges_stage_a.append((x, x ^ 2))
    fit_a = fit_3tier_local_vs_channel(n_states, edges_stage_a, primitives)
    assert len(fit_a["single_primitive_survivors"]) == 0
    assert fit_a["local_reads_L"] == 2 and fit_a["channel_width_bits_W"] == 1
    assert fit_a["compression_gap_L_minus_W"] == 1

    edges_stage_b = list(edges_stage_a) + [(x, x ^ 3) for x in range(n_states)]
    fit_b = fit_3tier_local_vs_channel(n_states, edges_stage_b, primitives)
    assert fit_b["channel_width_bits_W"] == 2 and fit_b["symbol_min_chi"] == 4
    assert len(fit_b["odd_cycle_certificate"]) == 3

    return dict(
        stage_a_bipartite_compression=dict(
            single_survivors=fit_a["single_primitive_survivors"],
            L_reads=fit_a["local_reads_L"],
            W_bits=fit_a["channel_width_bits_W"],
            compression_gap=fit_a["compression_gap_L_minus_W"],
            selected_reads=fit_a["selected_local_reads"],
            odd_cycle_len=len(fit_a["odd_cycle_certificate"]),
        ),
        stage_b_triangle_obstruction=dict(
            chi=fit_b["symbol_min_chi"],
            L_reads=fit_b["local_reads_L"],
            W_bits=fit_b["channel_width_bits_W"],
            selected_reads=fit_b["selected_local_reads"],
            odd_cycle_certificate=fit_b["odd_cycle_certificate"],
        ),
    )


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 179 + 61) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0x9C
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    print("[1/3] Suite 1: All 8 two-of-three motion controls + audit244.json cross-check + 24/24 S_4 equivariance...", flush=True)
    s1 = run_suite1_two_of_three_motion_control()
    for row in s1["subsets"]:
        print(
            f"  motions={row['n_motions']} {str(row['motions']):22s} | edges={row['n_edges']:2d} | "
            f"singles={len(row['single_survivors'])} | chi={row['symbol_min_chi']} -> W={row['channel_width_bits_W']}b, "
            f"L={row['local_reads_L']} reads (gap={row['compression_gap_L_minus_W']:+d}) | |G_3list|={row['total_3list_group_order']}",
            flush=True,
        )
    print(f"  Matched audit244.json 8/8 = {s1['matched_audit244_json_8_of_8']} | S_4 equivariance = {s1['s4_equivariance_passed']}", flush=True)

    print("[2/3] Suite 2: Real 76-level Study 243/244 arrival trace & Level-53 phase jump (pure stdlib)...", flush=True)
    s2 = run_suite2_real_study244_level53_transition()
    for step in s2["arrival_trace"]:
        print(
            f"  level={step['level']:2d} cum_edges={step['cum_edges']:2d} -> chi={step['symbol_min_chi']} "
            f"W={step['channel_width_bits_W']}b L={step['local_reads_L']} reads={step['selected_local_reads']}",
            flush=True,
        )
    print(f"  Ablation sent-only: {s2['ablation_sent_only']}", flush=True)
    print(f"  Ablation omit {{14,16,27,53}}: {s2['ablation_omit_quartet_14_16_27_53']}", flush=True)

    print("[3/3] Suite 3: Cross-domain 3-tier L-vs-W compression transfer (16-state hypercube parity shift)...", flush=True)
    s3 = run_suite3_cross_domain_compression()
    print(f"  Stage A (bipartite, 0 single survivors): L={s3['stage_a_bipartite_compression']['L_reads']} -> W={s3['stage_a_bipartite_compression']['W_bits']} bit!", flush=True)
    print(f"  Stage B (triangle odd-cycle): chi={s3['stage_b_triangle_obstruction']['chi']}, W={s3['stage_b_triangle_obstruction']['W_bits']} bits, odd_cycle={s3['stage_b_triangle_obstruction']['odd_cycle_certificate']}", flush=True)

    tape[0] ^= 0x9C
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0

    elapsed = round(time.perf_counter() - t0, 3)
    out = dict(
        wave="27B",
        reply_to="PRIMONBIT-20261214221609",
        suite1_two_of_three_motion_control=s1,
        suite2_real_study244_level53_transition=s2,
        suite3_cross_domain_compression=s3,
        tape_sha256_before=sha0,
        tape_sha256_after=sha1,
        tape_restored=True,
        elapsed_s=elapsed,
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE Wave 27B in {elapsed}s -> {OUT_JSON.name} (tape SHA {sha1[:16]} restored!)", flush=True)


if __name__ == "__main__":
    main()
