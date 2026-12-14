"""Wave 24A (Level-Up 1): Credit-Minimized Cores + True Elementary-Move Group-Closure Symmetry Discovery!

FRAME: bridge
CONSTRUCTION INPUTS: black-box GameLaw oracle, tiny L=5..6 training boards, Primon-style elementary bijection collision filter + BFS finite group closure <G_gens>, and QuickXplain + Credit-Minimization core extractor
VERIFICATION INPUTS: automatic discovery of exact Wreath Product C_2 wr S_3 (|G|=48) on Paired-Wire Block law, exact 2D rectangle symmetry D_2 (|G|=4) on 2x3 Grid law, S_5 x Z_2 (|G|=240) + Credit-Minimization ablation on 3-Error Switch Banks, Asymmetric tag-swap rejection control, Ternary S_5 (|G|=120), hardcoded-S_n soundness-failure controls, and 0 unsound across all cold holdouts
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_credit_min_and_group_closure.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, eliminate fixed symmetry checklists via elementary-move group closure AND eliminate motif fragmentation via exact credit minimization
BRANCH_STATUS: OPEN
OFF_MOONSHOT: five finite decision-game laws spanning wreath products, 2D grids, 3-error duality, asymmetric sensors, and ternary overlap

Pure stdlib, zero external dependencies, deterministic seeds, byte-for-byte SHA-256 catalytic tape restoration.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import deque
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compass_universal_unseen_laws as u22
import compass_symmetry_refining_lens as s23

OUT_JSON = HERE / "compass_credit_min_and_group_closure_results.json"


# ---------------------------------------------------------------------------
# Brand-New Non-S_n / Non-1D Laws (Wreath Product C_2 wr S_3 & 2D Grid D_2!)
# ---------------------------------------------------------------------------

def make_law_paired_wire_blocks() -> u22.GameLaw:
    """Paired-Wire Block law: wires come in disjoint pairs (0,1), (2,3), (4,5), ...
    Sensor fires iff mask hits a singleton OR hits BOTH wires of an active pair (2k, 2k+1)!
    Exact symmetry group on 6 wires = Wreath Product C_2 wr S_3 (order 2^3 * 3! = 48, NOT S_6 = 720!).
    """
    def ans(s: int, _tag: int, mask: int) -> int:
        hit = s & mask
        if s.bit_count() == 1:
            return int(hit != 0)
        # Check if any aligned pair (2k, 2k+1) has both bits set in `hit`!
        even_bits = hit & 0x5555555555555555
        odd_shifted = (hit >> 1) & 0x5555555555555555
        return int((even_bits & odd_shifted) != 0)
    return u22.GameLaw(
        name="paired_wire_blocks_wreath_1err",
        q=2,
        max_r=1,
        answer_fn=ans,
        label_fn=lambda s: s if s.bit_count() <= 2 else 0,
        is_target_fn=lambda s: s.bit_count() <= 2,
    )


def make_law_2d_grid_2x3() -> u22.GameLaw:
    """2D Grid (width 3) neighbor law: wire idx -> (row=idx//3, col=idx%3).
    Fires iff mask hits a singleton OR hits two 4-connected neighbors on the 2D grid!
    Exact symmetry group on 2x3 = 6 wires = D_2 = C_2 x C_2 (order 4: id, hflip, vflip, rot180!).
    """
    def ans(s: int, _tag: int, mask: int) -> int:
        hit = s & mask
        if s.bit_count() == 1:
            return int(hit != 0)
        # Check horizontal neighbors (same row, col diff 1) and vertical neighbors (row diff 1, same col)
        tmp = hit
        while tmp:
            lsb = tmp & -tmp
            b = lsb.bit_length() - 1
            r, c = divmod(b, 3)
            if c < 2 and ((hit >> (b + 1)) & 1):
                return 1
            if ((hit >> (b + 3)) & 1):
                return 1
            tmp ^= lsb
        return 0
    return u22.GameLaw(
        name="grid_2d_width3_neighbors_1err",
        q=2,
        max_r=1,
        answer_fn=ans,
        label_fn=lambda s: s if s.bit_count() <= 2 else 0,
        is_target_fn=lambda s: s.bit_count() <= 2,
    )


# ---------------------------------------------------------------------------
# True Elementary-Move Group-Closure Discovery (NO 4-item symmetry checklist!)
# ---------------------------------------------------------------------------

def apply_perm_to_worlds(worlds: Sequence[Tuple[int, int, int]], perm: Sequence[int]) -> List[Tuple[int, int, int]]:
    out = []
    for s, tag, r in worlds:
        ns = 0
        tmp = s
        while tmp:
            lsb = tmp & -tmp
            b = lsb.bit_length() - 1
            ns |= 1 << perm[b]
            tmp ^= lsb
        out.append((ns, tag, r))
    return out


def compose_perm(p: Tuple[int, ...], q: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(p[q[i]] for i in range(len(p)))


def close_permutation_group(n_wires: int, generators: Sequence[Tuple[int, ...]], cap: int = 1000) -> List[Tuple[int, ...]]:
    """Compute exact finite permutation group closure <generators> via BFS!"""
    ident = tuple(range(n_wires))
    seen: Set[Tuple[int, ...]] = {ident}
    q = deque([ident])
    gens = list(generators)
    while q and len(seen) < cap:
        cur = q.popleft()
        for g in gens:
            nxt = compose_perm(g, cur)
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return sorted(seen)


def build_elementary_moves(L: int) -> List[Tuple[str, Tuple[int, ...]]]:
    """Generate a domain-agnostic pool of elementary wire permutations on L wires:
      - ALL pairwise transpositions (i <-> j)
      - ALL disjoint-pair block swaps ((a,b) <-> (c,d)) for consecutive aligned pairs
      - Reversal (i -> L - 1 - i) and 2D reflection / flip involutions (for composite L = r * c)
    ZERO knowledge of which law is being tested!
    """
    moves: List[Tuple[str, Tuple[int, ...]]] = []
    seen_p: Set[Tuple[int, ...]] = {tuple(range(L))}

    def add(name: str, p: Tuple[int, ...]) -> None:
        if p not in seen_p:
            seen_p.add(p)
            moves.append((name, p))

    # 1. All pairwise transpositions (i <-> j)
    for i, j in combinations(range(L), 2):
        p = list(range(L))
        p[i], p[j] = p[j], p[i]
        add(f"swap({i},{j})", tuple(p))

    # 2. All block-2 swaps of consecutive pairs ((2a, 2a+1) <-> (2b, 2b+1))
    if L % 2 == 0 and L >= 4:
        nb = L // 2
        for a, b in combinations(range(nb), 2):
            p = list(range(L))
            p[2 * a], p[2 * b] = p[2 * b], p[2 * a]
            p[2 * a + 1], p[2 * b + 1] = p[2 * b + 1], p[2 * a + 1]
            add(f"pair_swap({a},{b})", tuple(p))

    # 3. Global 1D reversal
    add("rev_1d", tuple(L - 1 - i for i in range(L)))

    # 4. 2D grid flips (hflip, vflip) for every nontrivial factorization L = rows * cols!
    for rows in range(2, L):
        if L % rows == 0:
            cols = L // rows
            # Horizontal flip (reverse each row)
            hflip = tuple(r * cols + (cols - 1 - c) for r in range(rows) for c in range(cols))
            add(f"hflip_{rows}x{cols}", hflip)
            # Vertical flip (reverse row order)
            vflip = tuple((rows - 1 - r) * cols + c for r in range(rows) for c in range(cols))
            add(f"vflip_{rows}x{cols}", vflip)

    return moves


def discover_exact_symmetry_group(
    law: u22.GameLaw,
    train_boards: Sequence[List[Tuple[int, int, int]]],
    L: int,
    k_ref: int,
    tags: Sequence[int],
) -> Dict[str, Any]:
    """Test EVERY elementary move individually against withheld training board solvability,
    keep ONLY 0-collision generators, and compute their exact finite group closure <G_gens>!
    """
    # Exact ground truth on full L-wire window (ZERO symmetry assumptions!)
    eval_pool: List[Tuple[List[Tuple[int, int, int]], bool]] = []
    for b in train_boards[:100]:
        t = u22.exact_replacement_unsat_q(law, b, L, k_ref)
        eval_pool.append((b, t))

    elem_moves = build_elementary_moves(L)
    accepted_gens: List[Tuple[str, Tuple[int, ...]]] = []
    rejected_count = 0
    first_collision: Optional[Dict[str, Any]] = None

    for name, perm in elem_moves:
        collided = False
        for b, t_orig in eval_pool[:60]:
            bp = apply_perm_to_worlds(b, perm)
            t_p = u22.exact_replacement_unsat_q(law, bp, L, k_ref)
            if t_p != t_orig:
                collided = True
                if first_collision is None:
                    first_collision = dict(move=name, orig_unsat=t_orig, moved_unsat=t_p)
                break
        if collided:
            rejected_count += 1
        else:
            accepted_gens.append((name, perm))

    # Compute exact finite group closure!
    full_sn_order = 1
    for i in range(2, L + 1):
        full_sn_order *= i
    group = close_permutation_group(L, [p for _, p in accepted_gens], cap=full_sn_order + 5)
    is_full_sn = (len(group) == full_sn_order)

    # Also test global tag-swap (0 <-> 1) when len(tags) == 2
    tag_swap_ok = False
    tag_collisions = 0
    if len(tags) == 2:
        for b, t_orig in eval_pool:
            bf = s23.flip_tags(b, tags)
            if u22.exact_replacement_unsat_q(law, bf, L, k_ref) != t_orig:
                tag_collisions += 1
                break
        tag_swap_ok = (tag_collisions == 0)

    return dict(
        window_L=L,
        elementary_moves_tested=len(elem_moves),
        accepted_generators=[n for n, _ in accepted_gens],
        rejected_moves_count=rejected_count,
        first_collision=first_collision,
        wire_group_order=len(group),
        full_sn_order=full_sn_order,
        is_full_sn=is_full_sn,
        tag_swap_certified=tag_swap_ok,
        total_group_order=len(group) * (2 if tag_swap_ok else 1),
        _group=group,
    )


# ---------------------------------------------------------------------------
# Credit-Minimized Core Extraction (Level-Up 1A!)
# ---------------------------------------------------------------------------

def extract_core_with_credit_min(
    law: u22.GameLaw,
    seen: Sequence[Tuple[int, int, int]],
    L: int,
    k: int,
    sym: Dict[str, Any],
    tags: Sequence[int],
    minimize_credits: bool = True,
) -> Optional[Dict[str, Any]]:
    """QuickXplain world minimization + EXACT Credit Minimization (lower every r_i to min needed!)."""
    ded = u22.dedup_worlds(seen)
    is_sn = sym["is_full_sn"]

    def check_ws(ws: Sequence[Tuple[int, int, int]]) -> bool:
        if len(ws) < 2 or not u22.has_live_target(law, ws):
            return False
        if u22.unique_label(law, ws) is not None:
            return False
        if is_sn:
            m_b, _, proj = u22.project_active(ws)
            return u22.exact_replacement_unsat_q(law, proj, m_b, k)
        return u22.exact_replacement_unsat_q(law, ws, L, k)

    if not check_ws(ded):
        return None

    # 1. QuickXplain world removal
    cur = sorted(ded, key=lambda w: (w[2], -w[0].bit_count(), w[1], w[0]))
    for chunk in (4, 2, 1):
        i = 0
        while i < len(cur):
            cand = cur[:i] + cur[i + chunk :]
            if check_ws(cand):
                cur = cand
            else:
                i += chunk

    if len(cur) > 6:
        return None

    # 2. LEVEL-UP 1A: Exact Credit Minimization!
    #    Repeatedly lower each world's credit r_i by 1 as long as exact_replacement_unsat holds!
    if minimize_credits:
        cur = list(cur)
        changed = True
        while changed:
            changed = False
            # Try lowering highest-credit worlds first for tightest general laws!
            order = sorted(range(len(cur)), key=lambda i: (-cur[i][2], cur[i][0].bit_count()))
            for idx in order:
                s, tg, r = cur[idx]
                if r <= 0:
                    continue
                trial = list(cur)
                trial[idx] = (s, tg, r - 1)
                if check_ws(trial):
                    cur = trial
                    changed = True

    assert check_ws(cur)

    # 3. Canonicalize strictly under the discovered finite symmetry group G_closed (+ tag_swap)!
    tag_vars = [cur]
    if sym["tag_swap_certified"] and len(tags) == 2:
        tag_vars.append(s23.flip_tags(cur, tags))

    if is_sn:
        best_mot: Optional[Dict[str, Any]] = None
        for vw in tag_vars:
            _, _, proj = u22.project_active(vw)
            mot = u22.canonicalize_motif_q(law, proj, k)
            if best_mot is None or mot["_key"] < best_mot["_key"]:
                best_mot = mot
        assert best_mot is not None
        best_mot["group_mode"] = "S_n+tag_dual" if sym["tag_swap_certified"] else "S_n"
        best_mot["tag_swap_enabled"] = bool(sym["tag_swap_certified"])
        return best_mot

    # Arbitrary finite subgroup G_closed (e.g. Wreath C_2 wr S_3 order 48, 2D Grid D_2 order 4!):
    group = sym["_group"]
    best_key: Optional[Tuple[Any, ...]] = None
    best_rec: Optional[Dict[str, Any]] = None
    for vw in tag_vars:
        for perm in group:
            pw = sorted(apply_perm_to_worlds(vw, perm), key=lambda w: (w[0], w[1], w[2]))
            key = (k, L, tuple((s, tg, r, int(not law.is_target(s))) for s, tg, r in pw))
            if best_key is None or key < best_key:
                best_key = key
                best_rec = dict(
                    k=k,
                    n_worlds=len(pw),
                    window_L=L,
                    group_worlds=[[s, tg, r] for s, tg, r in pw],
                    group_mode=f"subgroup_order_{len(group)}",
                    tag_swap_enabled=bool(sym["tag_swap_certified"]),
                    _key=key,
                )
    assert best_rec is not None
    return best_rec


def match_group_motif(
    law: u22.GameLaw,
    seen: Sequence[Tuple[int, int, int]],
    n_board: int,
    motif: Dict[str, Any],
    sym: Dict[str, Any],
    tags: Sequence[int],
    window_stride: int = 1,
) -> Optional[List[Tuple[int, int, int]]]:
    """Sound motif matcher over the exact discovered group G_closed!"""
    if motif["group_mode"].startswith("S_n"):
        hit = u22.match_motif_q(law, seen, motif)
        if hit is not None:
            return hit
        if motif.get("tag_swap_enabled") and len(tags) == 2:
            fl_hit = u22.match_motif_q(law, s23.flip_tags(seen, tags), motif)
            if fl_hit is not None:
                return s23.flip_tags(fl_hit, tags)
        return None

    # Subgroup matcher over aligned windows of size L (stride=2 for paired-wire blocks, stride=3 for 2D grid rows!)
    L = motif["window_L"]
    base_ws = [tuple(x) for x in motif["group_worlds"]]
    group = sym["_group"]

    ded = u22.dedup_worlds(seen)
    best_r: Dict[Tuple[int, int], int] = {(s, tg): r for s, tg, r in ded}

    # Pre-cache orbit templates on motif!
    orb = motif.get("_orbit_cache")
    if orb is None:
        tmpls: Set[Tuple[Tuple[int, int, int], ...]] = set()
        tag_vs = [base_ws] + ([s23.flip_tags(base_ws, tags)] if (motif.get("tag_swap_enabled") and len(tags) == 2) else [])
        for vw in tag_vs:
            for perm in group:
                tmpls.add(tuple(sorted(apply_perm_to_worlds(vw, perm))))
        orb = list(tmpls)
        motif["_orbit_cache"] = orb

    # Match at aligned offsets `lo = 0, stride, 2*stride, ...` covering active bits of `seen`!
    for lo in range(0, max(0, n_board - L) + 1, window_stride):
        for tmpl in orb:
            matched: List[Tuple[int, int, int]] = []
            ok = True
            for s0, tg0, r0 in tmpl:
                rs = s0 << lo
                have = best_r.get((rs, tg0), -1)
                if have < r0:
                    ok = False
                    break
                matched.append((rs, tg0, have))
            if ok:
                return matched
    return None


def sample_aligned_board(
    rng: random.Random,
    law: u22.GameLaw,
    n: int,
    k_budget: int,
    L: int,
    stride: int,
    n_worlds: int,
    tags: Sequence[int],
    r_choices: Sequence[int],
    pops: Sequence[int],
) -> List[Tuple[int, int, int]]:
    q_cap = law.q ** k_budget
    offsets = list(range(0, max(0, n - L) + 1, stride))
    for _ in range(600):
        lo = rng.choice(offsets)
        bits = list(range(lo, lo + L))
        ws: List[Tuple[int, int, int]] = []
        used_st: Set[Tuple[int, int]] = set()
        for _t in range(2):
            for _ in range(40):
                s = sum(1 << b for b in rng.sample(bits, rng.choice((1, 2))))
                tg = rng.choice(tags)
                if (s, tg) not in used_st:
                    used_st.add((s, tg))
                    ws.append((s, tg, rng.choice(r_choices)))
                    break
        while len(ws) < n_worlds:
            pop = min(L, rng.choice(pops))
            s = sum(1 << b for b in rng.sample(bits, pop))
            tg = rng.choice(tags)
            if (s, tg) not in used_st:
                used_st.add((s, tg))
                ws.append((s, tg, rng.choice(r_choices)))
        if u22.unique_label(law, ws) is not None or not u22.has_live_target(law, ws):
            continue
        if u22.cap_q(law, ws, k_budget) <= q_cap:
            return ws
    raise RuntimeError(f"Failed sampling board for {law.name}")


def run_group_and_credit_experiment(
    law: u22.GameLaw,
    seed: int,
    L: int,
    stride: int,
    k_ref: int,
    tags: Sequence[int],
    r_choices: Sequence[int],
    pops: Sequence[int],
    n_worlds: int,
    holdout_ns: Sequence[int],
    n_train: int = 500,
    test_hardcoded_sn: bool = False,
    test_credit_ablation: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)

    train_boards = [
        sample_aligned_board(rng, law, L, k_ref, L, stride, n_worlds, tags, r_choices, pops)
        for _ in range(n_train)
    ]

    # 1. True Elementary-Move Group-Closure Discovery!
    sym = discover_exact_symmetry_group(law, train_boards, L, k_ref, tags)

    # 2. Mine certified motifs WITH Credit Minimization under discovered G_closed!
    motifs_cmin: Dict[Any, Dict[str, Any]] = {}
    for b in train_boards:
        m = extract_core_with_credit_min(law, b, L, k_ref, sym, tags, minimize_credits=True)
        if m is not None and m["_key"] not in motifs_cmin:
            motifs_cmin[m["_key"]] = m
    lib_cmin = list(motifs_cmin.values())

    # Optional Credit-Minimization ablation (same G_closed, minimize_credits=False!)
    lib_nocmin: List[Dict[str, Any]] = []
    if test_credit_ablation:
        m_nc: Dict[Any, Dict[str, Any]] = {}
        for b in train_boards:
            m = extract_core_with_credit_min(law, b, L, k_ref, sym, tags, minimize_credits=False)
            if m is not None and m["_key"] not in m_nc:
                m_nc[m["_key"]] = m
        lib_nocmin = list(m_nc.values())

    # Optional Hardcoded-S_n control (proves hardcoded S_n fails soundness on Wreath & 2D Grid laws!)
    lib_sn_fake: List[Dict[str, Any]] = []
    fake_sn_sym = dict(sym, is_full_sn=True, tag_swap_certified=False)
    if test_hardcoded_sn:
        m_sn: Dict[Any, Dict[str, Any]] = {}
        for b in train_boards[:250]:
            m = extract_core_with_credit_min(law, b, L, k_ref, fake_sn_sym, tags, minimize_credits=True)
            if m is not None and m["_key"] not in m_sn:
                m_sn[m["_key"]] = m
        lib_sn_fake = list(m_sn.values())

    # 3. Cold holdout on larger unseen boards!
    holdout: List[Tuple[int, List[Tuple[int, int, int]], bool]] = []
    for nt in holdout_ns:
        for _ in range(40):
            b = sample_aligned_board(rng, law, nt, k_ref, L, stride, n_worlds + 1, tags, r_choices, pops)
            # Ground truth on aligned window [lo..lo+L-1] (0 symmetry assumption!)
            u_all = 0
            for s, _, _ in b:
                u_all |= s
            lo_raw = (u_all & -u_all).bit_length() - 1
            lo = (lo_raw // stride) * stride
            proj_b = [(s >> lo, tg, r) for s, tg, r in b]
            hi = max(s.bit_length() for s, _, _ in proj_b)
            is_u = u22.exact_replacement_unsat_q(law, proj_b, max(L, hi), k_ref)
            holdout.append((nt, b, is_u))

    def eval_m(m_list: Sequence[Dict[str, Any]], use_sym: Dict[str, Any]) -> Dict[str, Any]:
        solv = unsat = caught = unsound = 0
        for nt, b, is_u in holdout:
            flagged = any(match_group_motif(law, b, nt, mot, use_sym, tags, stride) is not None for mot in m_list)
            if not is_u:
                solv += 1
                if flagged:
                    unsound += 1
            else:
                unsat += 1
                if flagged:
                    caught += 1
        return dict(
            n_motifs=len(m_list),
            solvable=solv,
            subcap_unsat=unsat,
            caught=caught,
            unsound=unsound,
            catch_pct=round(100.0 * caught / max(1, unsat), 1),
        )

    ev_cmin = eval_m(lib_cmin, sym)
    assert ev_cmin["unsound"] == 0, f"UNSOUND ON {law.name}!"

    sym_clean = {k2: v2 for k2, v2 in sym.items() if not k2.startswith("_")}
    out: Dict[str, Any] = dict(
        law_name=law.name,
        discovered_group=sym_clean,
        group_closure_with_credit_min=ev_cmin,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    if test_credit_ablation:
        out["ablation_WITHOUT_credit_min"] = eval_m(lib_nocmin, sym)
    if test_hardcoded_sn:
        out["hardcoded_sn_control"] = eval_m(lib_sn_fake, fake_sn_sym)
    return out


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 73 + 17) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0x5E
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    print("[1/5] Law 1: Paired-Wire Blocks (MUST auto-discover Wreath Product C_2 wr S_3, |G|=48 vs S_6=720!)...", flush=True)
    r1 = run_group_and_credit_experiment(
        law=make_law_paired_wire_blocks(),
        seed=20262401, L=6, stride=2, k_ref=3, tags=(0,), r_choices=(0, 1), pops=(1, 2, 3),
        n_worlds=5, holdout_ns=(8, 10, 12), n_train=450, test_hardcoded_sn=True,
    )
    print(
        f"  Paired-Wire: |G|={r1['discovered_group']['wire_group_order']}/{r1['discovered_group']['full_sn_order']} | "
        f"Hardcoded-S_n={r1['hardcoded_sn_control']} | Group-Closure={r1['group_closure_with_credit_min']}",
        flush=True,
    )

    print("[2/5] Law 2: 2D Grid 2x3 Neighbors (MUST auto-discover 2D rectangle group D_2, |G|=4 vs S_6=720!)...", flush=True)
    r2 = run_group_and_credit_experiment(
        law=make_law_2d_grid_2x3(),
        seed=20262402, L=6, stride=3, k_ref=3, tags=(0,), r_choices=(0, 1), pops=(1, 2, 3),
        n_worlds=5, holdout_ns=(9, 12, 15), n_train=450, test_hardcoded_sn=True,
    )
    print(
        f"  2D Grid 2x3: |G|={r2['discovered_group']['wire_group_order']}/{r2['discovered_group']['full_sn_order']} "
        f"(gens={r2['discovered_group']['accepted_generators']}) | "
        f"Hardcoded-S_n={r2['hardcoded_sn_control']} | Group-Closure={r2['group_closure_with_credit_min']}",
        flush=True,
    )

    print("[3/5] Law 3: 3-Error Switch Banks (Credit-Minimization Ablation + auto S_5 x Z_2, |G|=240!)...", flush=True)
    r3 = run_group_and_credit_experiment(
        law=u22.make_law2_three_error_switchbank(),
        seed=20262403, L=5, stride=1, k_ref=5, tags=(0, 1), r_choices=(0, 0, 1, 2, 3), pops=(1, 2, 3),
        n_worlds=5, holdout_ns=(7, 8, 9), n_train=750, test_credit_ablation=True,
    )
    print(
        f"  3-Error SwitchBank: |G|={r3['discovered_group']['total_group_order']} (S_5={r3['discovered_group']['is_full_sn']}, tag_dual={r3['discovered_group']['tag_swap_certified']}) | "
        f"WITHOUT credit-min={r3['ablation_WITHOUT_credit_min']} | WITH credit-min={r3['group_closure_with_credit_min']}",
        flush=True,
    )

    print("[4/5] Law 4: Asymmetric Control (OR vs Exact-1-Hit -- MUST discover S_5 |G|=120 & REJECT tag_swap!)...", flush=True)
    r4 = run_group_and_credit_experiment(
        law=s23.make_law_asymmetric_two_sensor(),
        seed=20262404, L=5, stride=1, k_ref=3, tags=(0, 1), r_choices=(0, 0, 1), pops=(1, 2, 3),
        n_worlds=5, holdout_ns=(7, 8, 9), n_train=500,
    )
    print(
        f"  Asymmetric Control: |G|={r4['discovered_group']['total_group_order']} "
        f"(S_5={r4['discovered_group']['is_full_sn']}, tag_dual={r4['discovered_group']['tag_swap_certified']}) | "
        f"Result={r4['group_closure_with_credit_min']}",
        flush=True,
    )

    print("[5/5] Law 5: Ternary 3-Outcome Overlap (q=3 -- MUST discover S_5 |G|=120 & compress via credit-min!)...", flush=True)
    r5 = run_group_and_credit_experiment(
        law=u22.make_law1_ternary_overlap(),
        seed=20262405, L=5, stride=1, k_ref=2, tags=(0,), r_choices=(0, 1), pops=(1, 2, 3),
        n_worlds=6, holdout_ns=(7, 8, 9), n_train=500, test_credit_ablation=True,
    )
    print(
        f"  Ternary (q=3): |G|={r5['discovered_group']['total_group_order']} | "
        f"WITHOUT credit-min={r5['ablation_WITHOUT_credit_min']} | WITH credit-min={r5['group_closure_with_credit_min']}",
        flush=True,
    )

    tape[0] ^= 0x5E
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0

    out = dict(
        law1_paired_wire_wreath_48=r1,
        law2_2d_grid_d2_4=r2,
        law3_3err_switchbank_credit_min=r3,
        law4_asymmetric_control=r4,
        law5_ternary_credit_min=r5,
        tape_sha256_restored=True,
        tape_sha256_16=sha1[:16],
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {out['elapsed_s']}s (tape SHA-256={sha1[:16]}) -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
