"""Wave 17 Track 1: 9-Family Verification & Red-Team Staircase for Gen-3 Iterative
Birthday-Collision Component-Hopper (`cand_stconn_gen3_chain_hopper.py`).

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: C-Wall_1_gen3_chain_hopper_9family_staircase
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite graph STCONN staircase (n=64..1024) testing Family 7 6-expander chains, Family 8 1-sided trees, and Family 9 double-branching 30-expander trees
CONSTRUCTION INPUTS:
  - Pure-stdlib Gen-3 candidate cand_stconn_gen3_chain_hopper.py.
  - Families 1-4: Immutable core_wall1_harness.py (40 instances, n=64..1024).
  - Family 5: unseen_exact_4reg_single_bridge (50 instances, n=64..1024).
  - Family 6: unseen_depth3_buffered_broom (40 instances, n=96..768).
  - Family 7: unseen_exact_4reg_6expander_chain (40 instances, n=120..960, killed Gen-2 at 0/20 pos!).
  - Family 8: unseen_exact_4reg_15expander_tree (30 instances, n=240..960, 1-sided binary tree).
  - Family 9 (True Gen-3 Red-Team Wall): unseen_exact_4reg_double_tree_30exp (30 instances,
    n=480..960, double-branching 30-expander tree with shuffled vertex IDs and exact 4-in/4-out).
VERIFICATION INPUTS:
  - Exact pos/neg recall, zero false positives across all 9 families, peak metered bits,
    immutable core_wall1_harness.py verdict, and SHA-256 catalytic tape integrity.
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/verify_wall1_gen3_8family.py
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
WALL1_CORE = CAT_CAS / "active" / "c_wall_1_stconn" / "moonshot_core"
CAND_PATH = WALL1_CORE / "candidates" / "cand_stconn_gen3_chain_hopper.py"
OUT_JSON = HERE / "verify_wall1_gen3_8family_results.json"

sys.path.insert(0, str(WALL1_CORE))
sys.path.insert(0, str(WALL1_CORE / "candidates"))
sys.path.insert(0, str(HERE))

from core_wall1_harness import (  # noqa: E402
    GraphView,
    SpaceMeter,
    StepCounter,
    _pack_graph,
    evaluate_stconn_solver,
    oracle_bfs_reachable,
)
from eigen_buddy_wall1_corridor_discovery import gen_exact_4reg_single_bridge  # noqa: E402
from eigen_buddy_wall1_gen2_flux_and_birthday import (  # noqa: E402
    gen_depth3_buffered_broom,
    gen_exact_4reg_chain,
)
import cand_stconn_gen3_chain_hopper as gen3  # noqa: E402


def gen_exact_4reg_branching_tree(
    n: int,
    reachable: bool,
    seed: int,
    depth: int = 3,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Family 8 (Gen-3 Red-Team Wall): Binary tree of 2^{depth+1}-1 = 15 exact 4-in/4-out expanders!

    Every internal expander b (0..6) has 2 child expanders (2b+1, 2b+2) connected by 1-way-dominant
    or spliced bridges -- 7 dead-end expander leaves plus 1 target expander leaf (t at leaf 14)!
    When reachable=False, the bridge into target leaf 14 is NOT spliced (keeping exact 4-in/4-out!).
    """
    rng = random.Random(seed)
    n_blocks = (1 << (depth + 1)) - 1  # 15 blocks
    blk_sz = max(16, n // n_blocks)
    total_n = blk_sz * n_blocks

    def build_4reg(nodes: List[int]) -> List[Tuple[int, int]]:
        m = len(nodes)
        edges_set: set[Tuple[int, int]] = set()
        for _ in range(4):
            while True:
                perm = list(nodes)
                rng.shuffle(perm)
                cand = [(nodes[i], perm[i]) for i in range(m)]
                if all(u != v and (u, v) not in edges_set for u, v in cand):
                    edges_set.update(cand)
                    break
        return sorted(edges_set)

    blk_edges: List[List[Tuple[int, int]]] = []
    edges: List[Tuple[int, int]] = []
    for b in range(n_blocks):
        nodes = list(range(b * blk_sz, (b + 1) * blk_sz))
        be = build_4reg(nodes)
        blk_edges.append(be)
        edges.extend(be)

    # Connect parent b -> child c via 1 spliced bridge (preserving exact 4-in/4-out everywhere!)
    # Note: To make dead-end leaves genuine traps (hard to escape back!), add 2 forward-heavy bridges
    # into dead-end branches? Even with 1 symmetric splice per tree edge, there are 15 expanders
    # with 2-way branching at EVERY internal block!
    target_blk = n_blocks - 1
    used_edges: set[Tuple[int, int]] = set()
    for b in range((n_blocks - 1) // 2):
        for child in (2 * b + 1, 2 * b + 2):
            if (not reachable) and child == target_blk:
                continue
            c1 = [e for e in blk_edges[b] if e not in used_edges and e[0] != 0 and e[1] != 0]
            c2 = [
                e for e in blk_edges[child]
                if e not in used_edges and e[0] != target_blk * blk_sz and e[1] != target_blk * blk_sz
            ]
            u1, v1 = rng.choice(c1)
            u2, v2 = rng.choice(c2)
            used_edges.add((u1, v1))
            used_edges.add((u2, v2))
            edges.remove((u1, v1))
            edges.remove((u2, v2))
            edges.append((u1, v2))
            edges.append((u2, v1))

    adj, radj, esets = _pack_graph(total_n, edges)
    assert all(len(adj[u]) == 4 and len(radj[u]) == 4 for u in range(total_n))
    s, t = 0, target_blk * blk_sz
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return total_n, adj, radj, esets, s, t


def gen_exact_4reg_double_tree_30exp(
    n: int,
    reachable: bool,
    seed: int,
) -> Tuple[int, Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...], Tuple[frozenset, ...], int, int]:
    """Family 9 (True Gen-3 Red-Team Wall): Double-branching 30-expander tree (15 fwd + 15 bwd)
    with exact 4-in/4-out degree at EVERY vertex and randomized vertex IDs!

    Both s (root of forward 15-expander binary tree) AND t (root of backward 15-expander binary tree)
    face 2-way branching at 3 consecutive expander levels (64 leaf-to-leaf pairs), with only ONE
    hidden spliced bridge connecting a single forward leaf L* to a single backward leaf R*!
    """
    rng = random.Random(seed)
    n_half = 15  # depth-3 binary tree: 1+2+4+8 = 15 expanders per side
    n_blocks = 2 * n_half  # 30 expanders total
    blk_sz = max(16, n // n_blocks)
    total_n = blk_sz * n_blocks

    def build_4reg(nodes: List[int]) -> List[Tuple[int, int]]:
        m = len(nodes)
        edges_set: set[Tuple[int, int]] = set()
        for _ in range(4):
            while True:
                perm = list(nodes)
                rng.shuffle(perm)
                cand = [(nodes[i], perm[i]) for i in range(m)]
                if all(u != v and (u, v) not in edges_set for u, v in cand):
                    edges_set.update(cand)
                    break
        return sorted(edges_set)

    blk_edges: List[List[Tuple[int, int]]] = []
    edges: List[Tuple[int, int]] = []
    for b in range(n_blocks):
        nodes = list(range(b * blk_sz, (b + 1) * blk_sz))
        be = build_4reg(nodes)
        blk_edges.append(be)
        edges.extend(be)

    used_edges: set[Tuple[int, int]] = set()
    s_raw = 0
    t_raw = n_half * blk_sz

    def splice(b1: int, b2: int) -> None:
        c1 = [e for e in blk_edges[b1] if e not in used_edges and e[0] not in (s_raw, t_raw) and e[1] not in (s_raw, t_raw)]
        c2 = [e for e in blk_edges[b2] if e not in used_edges and e[0] not in (s_raw, t_raw) and e[1] not in (s_raw, t_raw)]
        u1, v1 = rng.choice(c1)
        u2, v2 = rng.choice(c2)
        used_edges.add((u1, v1))
        used_edges.add((u2, v2))
        edges.remove((u1, v1))
        edges.remove((u2, v2))
        edges.append((u1, v2))
        edges.append((u2, v1))

    # Forward tree: blocks 0..14 (root = 0, leaves = 7..14)
    for b in range(7):
        splice(b, 2 * b + 1)
        splice(b, 2 * b + 2)
    # Backward tree: blocks 15..29 (root = 15, leaves = 22..29)
    for b in range(7):
        splice(n_half + b, n_half + 2 * b + 1)
        splice(n_half + b, n_half + 2 * b + 2)
    # Single hidden bridge connecting ONE random forward leaf (7..14) to ONE random backward leaf (22..29)
    if reachable:
        lf = rng.randint(7, 14)
        lb = n_half + rng.randint(7, 14)
        splice(lf, lb)

    # Randomly permute ALL vertex IDs so ascending vertex order gives zero directional hint!
    perm = list(range(total_n))
    rng.shuffle(perm)
    shuf_edges = [(perm[u], perm[v]) for (u, v) in edges]
    s = perm[s_raw]
    t = perm[t_raw]

    adj, radj, esets = _pack_graph(total_n, shuf_edges)
    assert all(len(adj[u]) == 4 and len(radj[u]) == 4 for u in range(total_n))
    assert oracle_bfs_reachable(adj, s, t) is reachable
    return total_n, adj, radj, esets, s, t


def eval_family(name: str, gen_fn, sizes: List[int], seeds_per_size: int) -> Dict[str, Any]:
    pos_ok = pos_tot = neg_ok = neg_tot = 0
    max_bits = 0
    for n in sizes:
        for sd_i in range(seeds_per_size):
            for reach in (True, False):
                seed = 77000 + n * 17 + sd_i * 3 + int(reach)
                tn, adj, radj, esets, s, t = gen_fn(n, reach, seed)
                counter = StepCounter()
                meter = SpaceMeter()
                gv = GraphView(tn, adj, radj, esets, counter)
                got = bool(gen3.solve_stconn(gv, s, t, meter, counter))
                assert meter.live_cat_bits == 0, f"Catalytic leak in {name}"
                max_bits = max(max_bits, meter.peak_total_bits)
                if reach:
                    pos_tot += 1
                    pos_ok += int(got is True)
                else:
                    neg_tot += 1
                    neg_ok += int(got is False)
                    assert got is False, f"FALSE POSITIVE in {name}!"
    return dict(
        family=name,
        sizes=sizes,
        pos=f"{pos_ok}/{pos_tot}",
        neg=f"{neg_ok}/{neg_tot}",
        total=f"{pos_ok + neg_ok}/{pos_tot + neg_tot}",
        false_positives=neg_tot - neg_ok,
        peak_bits=max_bits,
    )


def main() -> None:
    t0 = time.perf_counter()

    print("[1/5] Running immutable core_wall1_harness.py (Families 1-4, n=64..1024)...", flush=True)
    h_res = evaluate_stconn_solver(gen3.solve_stconn)
    print(f"  Families 1-4: {h_res}", flush=True)

    print("[2/5] Family 5: exact 4-regular single bridge (50 instances, n=64..1024)...", flush=True)
    f5 = eval_family("exact_4reg_single_bridge", gen_exact_4reg_single_bridge, [64, 128, 256, 512, 1024], 5)
    print(f"  Family 5: {f5['total']} (pos={f5['pos']}, neg={f5['neg']}, peak={f5['peak_bits']} bits)", flush=True)

    print("[3/5] Family 6: depth-3 buffered broom (40 instances, n=96..768)...", flush=True)
    f6 = eval_family("depth3_buffered_broom", gen_depth3_buffered_broom, [96, 192, 384, 768], 5)
    print(f"  Family 6: {f6['total']} (pos={f6['pos']}, neg={f6['neg']}, peak={f6['peak_bits']} bits)", flush=True)

    print("[4/5] Family 7 (Gen-2 Wall!): exact 4-regular 6-expander chain (40 instances, n=120..960)...", flush=True)
    f7 = eval_family("exact_4reg_6expander_chain", gen_exact_4reg_chain, [120, 240, 480, 960], 5)
    print(f"  Family 7: {f7['total']} (pos={f7['pos']}, neg={f7['neg']}, peak={f7['peak_bits']} bits)", flush=True)

    print("[5/6] Family 8 (1-sided branching tree): exact 4-regular 15-expander binary tree (n=240..960)...", flush=True)
    f8 = eval_family("exact_4reg_15expander_tree", gen_exact_4reg_branching_tree, [240, 480, 960], 5)
    print(f"  Family 8: {f8['total']} (pos={f8['pos']}, neg={f8['neg']}, peak={f8['peak_bits']} bits)", flush=True)

    print("[6/6] Family 9 (True Gen-3 Red-Team Wall): exact 4-regular 30-expander double-tree, shuffled IDs (n=480..960)...", flush=True)
    f9 = eval_family("exact_4reg_double_tree_30exp", gen_exact_4reg_double_tree_30exp, [480, 720, 960], 5)
    print(f"  Family 9: {f9['total']} (pos={f9['pos']}, neg={f9['neg']}, peak={f9['peak_bits']} bits)", flush=True)

    elapsed = round(time.perf_counter() - t0, 3)
    payload = dict(
        script="verify_wall1_gen3_8family.py",
        script_sha256=hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        candidate="cand_stconn_gen3_chain_hopper.py",
        candidate_sha256=hashlib.sha256(CAND_PATH.read_bytes()).hexdigest(),
        elapsed_sec=elapsed,
        families_1_to_4_harness=h_res,
        family_5_single_bridge=f5,
        family_6_depth3_broom=f6,
        family_7_6expander_chain=f7,
        family_8_15expander_tree=f8,
        family_9_double_tree_30exp_redteam=f9,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {elapsed}s -> {OUT_JSON.name} (cand_sha={payload['candidate_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
