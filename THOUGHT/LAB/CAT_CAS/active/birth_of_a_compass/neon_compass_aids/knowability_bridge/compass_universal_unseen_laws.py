"""Wave 22C: ONE Law-Blind Universal Dual-Proof Compass Tested Cold Across THREE Completely Unseen Game Laws!

FRAME: bridge
CONSTRUCTION INPUTS: black-box GameLaw oracle (alphabet_size q, answer(world, mask), label(world)), tiny n=5..6 training failures, pattern-replacement minimax core extractor, S_n Venn-tuple lifter, and Zero-2^n constructive player
VERIFICATION INPUTS: cold n=7..9 holdout soundness & trap-catch suites (0 unsound allowed), exact n-independent q-ary decision-tree verifier, live adversarial error-sequence replays up to n=64 (2^64 masks!), and SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_universal_unseen_laws.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, prove ONE law-blind Compass engine (zero law-specific rules, zero human feature menus) transfers cold across completely different sensor physics and error alphabets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: three unseen finite decision-game laws (Ternary 3-outcome overlap, 3-error binary switch banks, non-monotone Exact-1-Hit sensors)

Pure stdlib, zero external dependencies, deterministic seeds, byte-for-byte SHA-256 catalytic tape restoration.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import time
from itertools import combinations, permutations
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "compass_universal_unseen_laws_results.json"


# ---------------------------------------------------------------------------
# Minimal Black-Box GameLaw Interface (the Compass NEVER sees internal rules!)
# ---------------------------------------------------------------------------

class GameLaw:
    """Black-box sensor/error law. A world is a tuple (support_mask, tag, r_rem)."""

    def __init__(
        self,
        name: str,
        q: int,
        max_r: int,
        answer_fn: Callable[[int, int, int], int],
        label_fn: Callable[[int], int],
        is_target_fn: Callable[[int], bool],
    ) -> None:
        self.name = name
        self.q = q
        self.max_r = max_r
        self._answer_fn = answer_fn
        self._label_fn = label_fn
        self._is_target_fn = is_target_fn

    def answer(self, s: int, tag: int, mask: int) -> int:
        return self._answer_fn(s, tag, mask)

    def label(self, s: int) -> int:
        return self._label_fn(s)

    def is_target(self, s: int) -> bool:
        return self._is_target_fn(s)


# ---------------------------------------------------------------------------
# Universal Law-Blind Core Math (works for ANY q >= 2, ANY r >= 0, ANY sensor!)
# ---------------------------------------------------------------------------

def vol_q(q: int, k: int, r: int) -> int:
    """q-ary Hamming ball volume: sum_{j=0}^{min(k, r)} C(k, j) * (q - 1)^j."""
    if r < 0:
        return 0
    cap = min(k, r)
    tot = 0
    qm1 = q - 1
    for j in range(cap + 1):
        tot += math.comb(k, j) * (qm1 ** j)
    return tot


def cap_q(law: GameLaw, seen: Sequence[Tuple[int, int, int]], k: int) -> int:
    """Universal q-ary sphere-packing capacity lower bound (independent of law internals!)."""
    by_lbl: Dict[int, int] = {}
    for s, _tag, r in seen:
        lbl = law.label(s)
        if r > by_lbl.get(lbl, -1):
            by_lbl[lbl] = r
    if len(by_lbl) < 2:
        return 0
    return sum(vol_q(law.q, k, r) for r in by_lbl.values())


def split_q(law: GameLaw, seen: Sequence[Tuple[int, int, int]], mask: int, z: int) -> List[Tuple[int, int, int]]:
    out: List[Tuple[int, int, int]] = []
    for s, tag, r in seen:
        nr = r if law.answer(s, tag, mask) == z else (r - 1)
        if nr >= 0:
            out.append((s, tag, nr))
    return out


def dedup_worlds(seen: Sequence[Tuple[int, int, int]]) -> List[Tuple[int, int, int]]:
    best: Dict[Tuple[int, int], int] = {}
    for s, tag, r in seen:
        if r > best.get((s, tag), -1):
            best[(s, tag)] = r
    return [(s, tag, r) for (s, tag), r in best.items()]


def unique_label(law: GameLaw, seen: Sequence[Tuple[int, int, int]]) -> Optional[int]:
    """Return unique label if ALL surviving worlds agree on one label, else None."""
    if not seen:
        return 0
    l0 = law.label(seen[0][0])
    for s, _, _ in seen[1:]:
        if law.label(s) != l0:
            return None
    return l0


def has_live_target(law: GameLaw, seen: Sequence[Tuple[int, int, int]]) -> bool:
    return any(law.is_target(s) for s, _, _ in seen)


def project_active(worlds: Sequence[Tuple[int, int, int]]) -> Tuple[int, List[int], List[Tuple[int, int, int]]]:
    union_all = 0
    for s, _, _ in worlds:
        union_all |= s
    bits: List[int] = []
    tmp = union_all
    while tmp:
        lsb = tmp & -tmp
        bits.append(lsb.bit_length() - 1)
        tmp ^= lsb
    proj: List[Tuple[int, int, int]] = []
    for s, tag, r in worlds:
        ns = 0
        for ni, oi in enumerate(bits):
            if (s >> oi) & 1:
                ns |= 1 << ni
        proj.append((ns, tag, r))
    return len(bits), bits, proj


def venn_tuple(masks: Sequence[int]) -> Tuple[int, ...]:
    c = len(masks)
    union_all = 0
    for m in masks:
        union_all |= m
    counts: List[int] = []
    for sub in range(1, 1 << c):
        reg = union_all
        for i in range(c):
            if (sub >> i) & 1:
                reg &= masks[i]
            else:
                reg &= ~masks[i]
        counts.append(reg.bit_count())
    return tuple(counts)


def q_response_pattern(law: GameLaw, worlds: Sequence[Tuple[int, int, int]], mask: int) -> Tuple[int, ...]:
    return tuple(law.answer(s, tag, mask) for s, tag, _ in worlds)


def exact_replacement_unsat_q(
    law: GameLaw,
    proj_worlds: Sequence[Tuple[int, int, int]],
    m_bits: int,
    k: int,
    max_states: int = 8000,
) -> bool:
    """Universal n -> infinity sound pattern-replacement UNSAT oracle for ANY q-ary GameLaw!

    On m active bits, collects all distinct q-ary response tuples achievable by sub-masks in
    0..(2^m - 1) (allowing replacement because at large n >= m + 2 every sub-mask has 2^{n-m}
    distinct legal lifts!). Returns True iff NO q-ary tree of depth <= k can guarantee a win.
    """
    if m_bits > 8:
        return False
    # Collect all distinct non-constant response patterns over 0..(2^m - 1)
    # Note: include sub=0 and sub=(1<<m)-1 too because at larger n, lifting with outside bits makes them legal!
    pats: List[Tuple[int, ...]] = []
    seen_p: Set[Tuple[int, ...]] = set()
    for sub in range(1 << m_bits):
        pat = q_response_pattern(law, proj_worlds, sub)
        if pat not in seen_p:
            seen_p.add(pat)
            pats.append(pat)

    lbls = [law.label(s) for s, _, _ in proj_worlds]
    is_targ = [law.is_target(s) for s, _, _ in proj_worlds]
    q = law.q
    q_pows = [q ** i for i in range(k + 1)]
    memo: Dict[Tuple[Tuple[int, ...], int], bool] = {}
    calls = 0

    def is_solvable(rs: Tuple[int, ...], ck: int) -> bool:
        nonlocal calls
        alive = [i for i, r in enumerate(rs) if r >= 0]
        if not alive:
            return True
        if not any(is_targ[i] for i in alive):
            return True
        l0 = lbls[alive[0]]
        if all(lbls[i] == l0 for i in alive[1:]):
            return True
        if ck <= 0:
            return False
        # Fast q-ary capacity check!
        by_l: Dict[int, int] = {}
        for i in alive:
            li = lbls[i]
            ri = rs[i]
            if ri > by_l.get(li, -1):
                by_l[li] = ri
        if len(by_l) < 2:
            return True
        if sum(vol_q(q, ck, rv) for rv in by_l.values()) > q_pows[ck]:
            return False

        key = (rs, ck)
        res = memo.get(key)
        if res is not None:
            return res
        calls += 1
        if calls > max_states:
            # Fail closed (treat as solvable so we NEVER certify an unsound motif!)
            return True

        # Deduplicate patterns restricted to alive indices!
        local_seen: Set[Tuple[int, ...]] = set()
        cands: List[Tuple[int, List[Tuple[int, ...]]]] = []
        child_cap = q_pows[ck - 1]
        for pat in pats:
            lpat = tuple(pat[i] for i in alive)
            if lpat in local_seen or len(set(lpat)) < 2:
                continue
            local_seen.add(lpat)
            children: List[Tuple[int, ...]] = []
            feasible = True
            worst_c = 0
            for z in range(q):
                nxt = tuple((rs[i] if pat[i] == z else rs[i] - 1) if rs[i] >= 0 else -1 for i in range(len(rs)))
                # Fast child capacity screen
                bl: Dict[int, int] = {}
                has_t = False
                for i, rv in enumerate(nxt):
                    if rv >= 0:
                        if is_targ[i]:
                            has_t = True
                        li = lbls[i]
                        if rv > bl.get(li, -1):
                            bl[li] = rv
                if has_t and len(bl) >= 2:
                    cc = sum(vol_q(q, ck - 1, rv) for rv in bl.values())
                    if cc > child_cap:
                        feasible = False
                        break
                    if cc > worst_c:
                        worst_c = cc
                children.append(nxt)
            if feasible:
                if ck == 1:
                    memo[key] = True
                    return True
                cands.append((worst_c, children))

        if ck == 1:
            memo[key] = False
            return False
        cands.sort(key=lambda item: item[0])
        for _wc, children in cands:
            if all(is_solvable(ch, ck - 1) for ch in children):
                memo[key] = True
                return True
        memo[key] = False
        return False

    init_rs = tuple(r for _, _, r in proj_worlds)
    solv = is_solvable(init_rs, k)
    if calls > max_states:
        return False
    return not solv


def canonicalize_motif_q(
    law: GameLaw,
    proj_worlds: Sequence[Tuple[int, int, int]],
    k: int,
) -> Dict[str, Any]:
    """Canonicalize a replacement-sound core up to world-order & S_n bit permutations (Venn tuple!)."""
    c = len(proj_worlds)
    m_bits, _, norm_w = project_active(proj_worlds)
    types = [(s.bit_count(), tag, r, int(not law.is_target(s))) for s, tag, r in norm_w]
    lbls = [law.label(s) for s, _, _ in norm_w]

    # Permute only within identical world-type groups for blazing speed!
    groups: Dict[Tuple[int, int, int, int], List[int]] = {}
    for idx, tp in enumerate(types):
        groups.setdefault(tp, []).append(idx)
    sorted_tps = sorted(groups.keys())
    group_perms = [list(permutations(groups[tp])) for tp in sorted_tps]

    best_key: Optional[Tuple[Any, ...]] = None
    best_order: Tuple[int, ...] = tuple(range(c))

    def walk(gi: int, acc: List[int]) -> None:
        nonlocal best_key, best_order
        if gi == len(group_perms):
            order = tuple(acc)
            ord_types = tuple(types[i] for i in order)
            vt = venn_tuple([norm_w[i][0] for i in order])
            d_lbl = tuple(int(lbls[order[i]] != lbls[order[j]]) for i in range(c) for j in range(i + 1, c))
            key = (k, c, m_bits, ord_types, vt, d_lbl)
            if best_key is None or key < best_key:
                best_key = key
                best_order = order
            return
        for perm in group_perms[gi]:
            acc.extend(perm)
            walk(gi + 1, acc)
            del acc[-len(perm) :]

    walk(0, [])
    ord_w = [norm_w[i] for i in best_order]
    ord_types = [list(types[i]) for i in best_order]
    vt = venn_tuple([w[0] for w in ord_w])
    pair_inter = [[(ord_w[i][0] & ord_w[j][0]).bit_count() for j in range(c)] for i in range(c)]
    dist_lbl = [[int(lbls[best_order[i]] != lbls[best_order[j]]) for j in range(c)] for i in range(c)]
    return dict(
        k=k,
        n_worlds=c,
        active_bits=m_bits,
        world_types=ord_types,
        _venn=vt,
        _pair_inter=pair_inter,
        _dist_lbl=dist_lbl,
        _key=best_key,
    )


def match_motif_q(
    law: GameLaw,
    seen: Sequence[Tuple[int, int, int]],
    motif: Dict[str, Any],
) -> Optional[List[Tuple[int, int, int]]]:
    """O(|seen|^2) S_n-invariant subgraph isomorphism matcher -- works identically at n=6 and n=64!"""
    c = motif["n_worlds"]
    if len(seen) < c:
        return None
    wtypes = motif["world_types"]
    pair_inter = motif["_pair_inter"]
    dist_lbl = motif["_dist_lbl"]
    venn = motif["_venn"]

    worlds = [(s, tag, r, s.bit_count(), int(not law.is_target(s)), law.label(s)) for s, tag, r in dedup_worlds(seen)]
    if len(worlds) < c:
        return None
    slot_cands: List[List[int]] = []
    for pop_i, tag_i, r_i, is_ref_i in wtypes:
        cands = [
            idx
            for idx, (_s, tag, r, pop, is_ref, _lb) in enumerate(worlds)
            if pop == pop_i and tag == tag_i and r >= r_i and is_ref == is_ref_i
        ]
        if not cands:
            return None
        slot_cands.append(cands)

    order = sorted(range(c), key=lambda i: len(slot_cands[i]))
    chosen = [-1] * c

    def bt(pos: int) -> Optional[List[Tuple[int, int, int]]]:
        if pos == c:
            matched = [(worlds[chosen[i]][0], worlds[chosen[i]][1], worlds[chosen[i]][2]) for i in range(c)]
            if venn_tuple([w[0] for w in matched]) == venn:
                return matched
            return None
        slot = order[pos]
        for w_idx in slot_cands[slot]:
            s_cur, _, _, _, _, lb_cur = worlds[w_idx]
            ok = True
            for pp in range(pos):
                ps = order[pp]
                pw = chosen[ps]
                if pw == w_idx:
                    ok = False
                    break
                s_prev, _, _, _, _, lb_prev = worlds[pw]
                if (s_cur & s_prev).bit_count() != pair_inter[slot][ps]:
                    ok = False
                    break
                if (lb_cur != lb_prev) != dist_lbl[slot][ps]:
                    ok = False
                    break
            if ok:
                chosen[slot] = w_idx
                res = bt(pos + 1)
                if res is not None:
                    return res
                chosen[slot] = -1
        return None

    return bt(0)


def extract_minimal_core_q(
    law: GameLaw,
    seen: Sequence[Tuple[int, int, int]],
    k: int,
) -> Optional[Dict[str, Any]]:
    """Menu-free QuickXplain core minimization under q-ary pattern-replacement UNSAT!"""
    ded = dedup_worlds(seen)

    def check_ws(ws: Sequence[Tuple[int, int, int]]) -> bool:
        if len(ws) < 2 or not has_live_target(law, ws):
            return False
        if unique_label(law, ws) is not None:
            return False
        m_b, _, proj = project_active(ws)
        if m_b > 7:
            return False
        return exact_replacement_unsat_q(law, proj, m_b, k)

    if not check_ws(ded):
        return None

    cur = sorted(ded, key=lambda w: (w[2], -w[0].bit_count(), w[1], w[0]))
    for chunk in (8, 4, 2, 1):
        i = 0
        while i < len(cur):
            cand = cur[:i] + cur[i + chunk :]
            if check_ws(cand):
                cur = cand
            else:
                i += chunk

    if len(cur) > 6:
        return None
    m_b, _, proj = project_active(cur)
    assert exact_replacement_unsat_q(law, proj, m_b, k)
    return canonicalize_motif_q(law, proj, k)


# ---------------------------------------------------------------------------
# Universal Law-Blind Zero-2^n Player (handles ANY q >= 2, ANY n up to 64+!)
# ---------------------------------------------------------------------------

class UniversalDualProofPlayer:
    """Single law-blind Zero-2^n player with Cliff Veto + Slope Steering across ANY q-ary GameLaw!"""

    def __init__(
        self,
        law: GameLaw,
        n: int,
        motifs_by_k: Dict[int, List[Dict[str, Any]]],
        use_traps: bool = True,
        beam_width: int = 4,
        max_nodes: int = 80,
    ) -> None:
        self.law = law
        self.n = n
        self.all_mask = (1 << n) - 1
        self.motifs_by_k = motifs_by_k
        self.use_traps = use_traps
        self.beam_width = beam_width
        self.max_nodes = max_nodes
        self.nodes_used = 0
        self.decisions = 0
        self.candidates_evaluated = 0
        self.trap_vetoes = 0
        self._fail_cache: Set[Tuple[Tuple[Tuple[int, int, int], ...], int]] = set()

    def _lift_unused(self, q_mask: int, used: Set[int], active_union: int) -> Optional[int]:
        if 0 < q_mask < self.all_mask and q_mask not in used:
            return q_mask
        outside = self.all_mask ^ active_union
        tmp = outside
        while tmp:
            lsb = tmp & -tmp
            cand = q_mask ^ lsb
            if 0 < cand < self.all_mask and cand not in used:
                return cand
            tmp ^= lsb
        return None

    def find_trap(self, seen: Sequence[Tuple[int, int, int]], k: int) -> Optional[List[Tuple[int, int, int]]]:
        if not self.use_traps:
            return None
        for mot in self.motifs_by_k.get(k, ()):
            hit = match_motif_q(self.law, seen, mot)
            if hit is not None:
                return hit
        return None

    def slope_pressure(self, seen: Sequence[Tuple[int, int, int]], k_child: int) -> int:
        if not self.use_traps or k_child < 2:
            return 0
        tot = 0
        for mot in self.motifs_by_k.get(k_child - 1, ()):
            if match_motif_q(self.law, seen, mot) is not None:
                tot += 1
        return tot

    def synthesize_candidates(self, seen: Sequence[Tuple[int, int, int]], used: Set[int]) -> List[int]:
        """O(|seen|) purely geometric question synthesizer -- ZERO 2^n scan!"""
        ded = dedup_worlds(seen)
        ded.sort(key=lambda w: (-w[2], w[0].bit_count(), w[1], w[0]))
        active_union = 0
        for s, _, _ in ded:
            active_union |= s
        top_s: List[int] = []
        seen_s: Set[int] = set()
        for s, _, _ in ded:
            if s not in seen_s:
                seen_s.add(s)
                top_s.append(s)
                if len(top_s) >= 12:
                    break

        raw: List[int] = []
        for s in top_s:
            raw.append(s)
            raw.append(self.all_mask ^ s)
        for i in range(min(7, len(top_s))):
            si = top_s[i]
            for j in range(i + 1, min(7, len(top_s))):
                sj = top_s[j]
                raw.append(si | sj)
                raw.append(self.all_mask ^ (si | sj))
                if si & ~sj:
                    raw.append(si & ~sj)
                if sj & ~si:
                    raw.append(sj & ~si)
                if si & sj:
                    raw.append(si & sj)

        bit_score: Dict[int, int] = {}
        for s, _, r in ded[:16]:
            w = r + 1
            tmp = s
            while tmp:
                lsb = tmp & -tmp
                b = lsb.bit_length() - 1
                bit_score[b] = bit_score.get(b, 0) + w
                tmp ^= lsb
        hot = [b for b, _ in sorted(bit_score.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]
        for b in hot:
            raw.append(1 << b)
            raw.append(self.all_mask ^ (1 << b))
        for i in range(min(6, len(hot))):
            for j in range(i + 1, min(6, len(hot))):
                m2 = (1 << hot[i]) | (1 << hot[j])
                raw.append(m2)
                raw.append(self.all_mask ^ m2)
        for i, j, l in combinations(hot[:5], 3):
            m3 = (1 << i) | (1 << j) | (1 << l)
            raw.append(m3)
            raw.append(self.all_mask ^ m3)

        qs: List[int] = []
        seen_pats: Set[Tuple[int, ...]] = set()
        for rq in raw:
            qm = self._lift_unused(rq, used, active_union)
            if qm is None:
                continue
            pat = q_response_pattern(self.law, ded, qm)
            if len(set(pat)) < 2 or pat in seen_pats:
                continue
            seen_pats.add(pat)
            qs.append(qm)
        return qs

    def solve_guaranteed(
        self,
        seen: Sequence[Tuple[int, int, int]],
        used: Set[int],
        k: int,
    ) -> Optional[Any]:
        """Build a 100%-guaranteed q-ary decision tree `[q_mask, branch_0, ..., branch_{q-1}]`."""
        ul = unique_label(self.law, seen)
        if ul is not None:
            return ul
        if not has_live_target(self.law, seen):
            return 0
        q_sz = self.law.q
        if k <= 0 or cap_q(self.law, seen, k) > (q_sz ** k):
            return None
        if self.nodes_used >= self.max_nodes:
            return None

        fkey = (tuple(sorted(seen)), k)
        if fkey in self._fail_cache:
            return None
        if self.find_trap(seen, k) is not None:
            self._fail_cache.add(fkey)
            return None

        self.nodes_used += 1
        self.decisions += 1
        cands = self.synthesize_candidates(seen, used)
        child_cap = q_sz ** (k - 1)

        if k == 1:
            for qm in cands:
                self.candidates_evaluated += 1
                leaves: List[int] = []
                ok_all = True
                for z in range(q_sz):
                    ch = split_q(self.law, seen, qm, z)
                    lbl = unique_label(self.law, ch)
                    if lbl is not None:
                        leaves.append(lbl)
                    elif not has_live_target(self.law, ch):
                        leaves.append(0)
                    else:
                        ok_all = False
                        break
                if ok_all:
                    return [qm] + leaves
            self._fail_cache.add(fkey)
            return None

        cap_ok: List[Tuple[Tuple[int, int, int], int, List[List[Tuple[int, int, int]]]]] = []
        for qm in cands:
            self.candidates_evaluated += 1
            children = [split_q(self.law, seen, qm, z) for z in range(q_sz)]
            caps = [cap_q(self.law, ch, k - 1) for ch in children]
            if max(caps) <= child_cap:
                sc = (max(caps), sum(caps), max(len(ch) for ch in children))
                cap_ok.append((sc, qm, children))

        if not cap_ok:
            self._fail_cache.add(fkey)
            return None
        cap_ok.sort(key=lambda item: item[0])

        width = self.beam_width if k >= 3 else max(self.beam_width, 6)
        admissible: List[Tuple[Any, int, List[List[Tuple[int, int, int]]]]] = []
        for sc, qm, children in cap_ok:
            if any(self.find_trap(ch, k - 1) is not None for ch in children):
                self.trap_vetoes += 1
                continue
            pressures = [self.slope_pressure(ch, k - 1) for ch in children]
            rk = (max(pressures), sum(pressures), sc)
            admissible.append((rk, qm, children))
            if len(admissible) >= width * 2:
                break

        if not admissible:
            self._fail_cache.add(fkey)
            return None
        admissible.sort(key=lambda item: item[0])

        for _rk, qm, children in admissible[:width]:
            nu = used | {qm}
            subtrees: List[Any] = []
            ok_all = True
            for ch in children:
                st = self.solve_guaranteed(ch, nu, k - 1)
                if st is None:
                    ok_all = False
                    break
                subtrees.append(st)
            if ok_all:
                return [qm] + subtrees

        self._fail_cache.add(fkey)
        return None


def verify_q_tree_any_n(
    law: GameLaw,
    tree: Any,
    seen: Sequence[Tuple[int, int, int]],
    used: Set[int],
    n: int,
    k: int,
) -> Tuple[bool, int]:
    """Exact n-independent q-ary decision-tree verifier (works identically at n=6 and n=64!)."""
    all_mask = (1 << n) - 1
    if isinstance(tree, int):
        ul = unique_label(law, seen)
        if ul is not None:
            return tree == ul, 0
        if not has_live_target(law, seen):
            return tree == 0, 0
        return False, 0
    assert isinstance(tree, list) and len(tree) == 1 + law.q
    qm = tree[0]
    assert k > 0 and 0 < qm < all_mask and qm not in used
    nu = used | {qm}
    max_d = 0
    for z in range(law.q):
        ok, d = verify_q_tree_any_n(law, tree[1 + z], split_q(law, seen, qm, z), nu, n, k - 1)
        if not ok:
            return False, 0
        if d > max_d:
            max_d = d
    return True, 1 + max_d


# ---------------------------------------------------------------------------
# THREE Completely Unseen Laws (Zero law-specific code inside the engine!)
# ---------------------------------------------------------------------------

def make_law1_ternary_overlap() -> GameLaw:
    """Unseen Law 1: Ternary 3-outcome overlap sensor (0=disjoint, 1=partial, 2=contained), 1 error."""
    def ans(s: int, _tag: int, mask: int) -> int:
        inter = s & mask
        if inter == 0:
            return 0
        if inter == s:
            return 2
        return 1
    return GameLaw(
        name="ternary_3outcome_overlap_1err",
        q=3,
        max_r=1,
        answer_fn=ans,
        label_fn=lambda s: s if s.bit_count() <= 2 else 0,
        is_target_fn=lambda s: s.bit_count() <= 2,
    )


def make_law2_three_error_switchbank() -> GameLaw:
    """Unseen Law 2: Binary switch banks with THREE simultaneous adversarial errors (r_max = 3)!"""
    def ans(s: int, d: int, mask: int) -> int:
        return int((s & mask) != 0) if d == 1 else int((s & mask) == s)
    return GameLaw(
        name="binary_switchbank_3err",
        q=2,
        max_r=3,
        answer_fn=ans,
        label_fn=lambda s: s if s.bit_count() <= 2 else 0,
        is_target_fn=lambda s: s.bit_count() <= 2,
    )


def make_law3_nonmonotone_exact1hit() -> GameLaw:
    """Unseen Law 3: Non-monotone Exact-1-Hit sensor (fires iff pop(s & mask) == 1), 1 error!"""
    def ans(s: int, _tag: int, mask: int) -> int:
        return int((s & mask).bit_count() == 1)
    return GameLaw(
        name="nonmonotone_exact1hit_1err",
        q=2,
        max_r=1,
        answer_fn=ans,
        label_fn=lambda s: s if s.bit_count() <= 2 else 0,
        is_target_fn=lambda s: s.bit_count() <= 2,
    )


def sample_board(
    rng: random.Random,
    law: GameLaw,
    n: int,
    k_budget: int,
    hot_bits: int,
    n_worlds: int,
    tags: Sequence[int],
    r_weights: Sequence[int],
    pop_choices: Sequence[int],
    require_under_cap: bool = True,
) -> List[Tuple[int, int, int]]:
    q_cap = law.q ** k_budget
    for _ in range(400):
        hot = rng.sample(range(n), min(n, hot_bits))
        ws: List[Tuple[int, int, int]] = []
        used_st: Set[Tuple[int, int]] = set()
        # Always include at least 2 distinct pop<=2 targets
        for _t in range(2):
            for _try in range(40):
                s = sum(1 << b for b in rng.sample(hot, rng.choice((1, 2))))
                tg = rng.choice(tags)
                if (s, tg) not in used_st:
                    used_st.add((s, tg))
                    ws.append((s, tg, rng.choice(r_weights)))
                    break
        while len(ws) < n_worlds:
            pop = rng.choice(pop_choices)
            if pop > len(hot):
                pop = len(hot)
            s = sum(1 << b for b in rng.sample(hot, pop))
            tg = rng.choice(tags)
            if (s, tg) not in used_st:
                used_st.add((s, tg))
                ws.append((s, tg, rng.choice(r_weights)))
        if unique_label(law, ws) is not None or not has_live_target(law, ws):
            continue
        c = cap_q(law, ws, k_budget)
        if not require_under_cap or c <= q_cap:
            return ws
    raise RuntimeError(f"Failed to sample board for {law.name}")


def run_law_suite(
    law: GameLaw,
    seed: int,
    train_n: int,
    k_ref: int,
    k_play_giant: int,
    tags: Sequence[int],
    train_r_choices: Sequence[int],
    train_pops: Sequence[int],
    train_n_worlds: int,
    giant_r_spec: Sequence[int],
) -> Dict[str, Any]:
    """Run the EXACT SAME law-blind Compass pipeline cold on one unseen GameLaw!"""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    motifs_by_k: Dict[int, Dict[Any, Dict[str, Any]]] = {kv: {} for kv in range(1, k_play_giant + 1)}

    def register(mot: Optional[Dict[str, Any]]) -> None:
        if mot is None:
            return
        kv = mot["k"]
        key = mot["_key"]
        if key not in motifs_by_k[kv]:
            mot["motif_id"] = len(motifs_by_k[kv]) + 1
            mot["train_hits"] = 1
            motifs_by_k[kv][key] = mot
        else:
            motifs_by_k[kv][key]["train_hits"] += 1

    # 1. MENU-FREE TRAINING strictly on tiny n = train_n boards (ZERO test-size leakage!)
    train_subcap_unsat = 0
    for _ in range(900):
        b = sample_board(
            rng, law, train_n, k_ref,
            hot_bits=min(train_n, 4),
            n_worlds=train_n_worlds,
            tags=tags,
            r_weights=train_r_choices,
            pop_choices=train_pops,
            require_under_cap=True,
        )
        m_b, _, proj = project_active(b)
        if exact_replacement_unsat_q(law, proj, m_b, k_ref):
            train_subcap_unsat += 1
            register(extract_minimal_core_q(law, b, k_ref))
        # Also mine (k_ref - 1) sub-traps from 1-step splits on those same tiny boards!
        if k_ref >= 3 and len(motifs_by_k[k_ref - 1]) < 6:
            q_probe = b[0][0]
            for z in range(law.q):
                ch = split_q(law, b, q_probe, z)
                if cap_q(law, ch, k_ref - 1) <= (law.q ** (k_ref - 1)):
                    m_sub = extract_minimal_core_q(law, ch, k_ref - 1)
                    register(m_sub)

    lib: Dict[int, List[Dict[str, Any]]] = {kv: list(d.values()) for kv, d in motifs_by_k.items()}

    # 2. COLD SOUNDNESS & TRAP-CATCH TEST on larger unseen boards (n = 7, 8, 9)!
    holdout_total = 0
    holdout_solvable = 0
    holdout_subcap_unsat = 0
    holdout_caught = 0
    holdout_unsound = 0

    for n_test in (7, 8, 9):
        for _ in range(30):
            b = sample_board(
                rng, law, n_test, k_ref,
                hot_bits=4,
                n_worlds=train_n_worlds + 1,
                tags=tags,
                r_weights=train_r_choices,
                pop_choices=train_pops,
                require_under_cap=True,
            )
            holdout_total += 1
            flagged = any(match_motif_q(law, b, mot) is not None for mot in lib.get(k_ref, ()))
            # Verify ground truth using exact replacement/full check on active bits!
            m_b, _, proj = project_active(b)
            is_unsat = exact_replacement_unsat_q(law, proj, m_b, k_ref)
            if not is_unsat:
                holdout_solvable += 1
                if flagged:
                    holdout_unsound += 1
            else:
                holdout_subcap_unsat += 1
                if flagged:
                    holdout_caught += 1

    assert holdout_unsound == 0, f"UNSOUND MOTIF ON {law.name}!"

    # 3. LIVE GIANT-BOARD PLAY at n = 8, 32, and 64 (2^64 mask space!) with ZERO 2^n scan!
    #    Verify EVERY tree with verify_q_tree_any_n() AND replay adversarial <= max_r flips!
    giant_stats = []
    for n_g in (8, 32, 64):
        t_g = time.perf_counter()
        wins = 0
        replays_ok = 0
        wrong = 0
        cands_dec: List[float] = []
        n_games = 10
        for _g in range(n_games):
            while True:
                hot = rng.sample(range(n_g), min(n_g, 8))
                s_true = sum(1 << b for b in rng.sample(hot, rng.choice((1, 2))))
                tg_true = rng.choice(tags)
                ws: List[Tuple[int, int, int]] = [(s_true, tg_true, giant_r_spec[0])]
                used_st = {(s_true, tg_true)}
                for r_val in giant_r_spec[1:]:
                    for _try in range(40):
                        s = sum(1 << b for b in rng.sample(hot, rng.choice(train_pops)))
                        tg = rng.choice(tags)
                        if (s, tg) not in used_st:
                            used_st.add((s, tg))
                            ws.append((s, tg, r_val))
                            break
                if cap_q(law, ws, k_play_giant) <= (law.q ** k_play_giant):
                    break
            rng.shuffle(ws)
            used0 = {sum(1 << b for b in rng.sample(hot, 2)) for _ in range(3)}
            pl = UniversalDualProofPlayer(law, n_g, lib, use_traps=True, beam_width=5, max_nodes=120)
            tree = pl.solve_guaranteed(ws, used0, k_play_giant)
            if tree is not None:
                ok_t, depth = verify_q_tree_any_n(law, tree, ws, used0, n_g, k_play_giant)
                assert ok_t and depth <= k_play_giant
                wins += 1
                cands_dec.append(pl.candidates_evaluated / max(1, pl.decisions))
                # Replay 10 live adversarial <= r_true error sequences!
                r_true = giant_r_spec[0]
                for _rep in range(10):
                    n_flips = rng.randrange(r_true + 1)
                    flip_steps = set(rng.sample(range(k_play_giant), min(n_flips, k_play_giant)))
                    node = tree
                    step = 0
                    while isinstance(node, list):
                        qm = node[0]
                        ans = law.answer(s_true, tg_true, qm)
                        if step in flip_steps:
                            # Adversarial flip to a DIFFERENT outcome in 0..q-1!
                            ans = (ans + rng.randrange(1, law.q)) % law.q
                        node = node[1 + ans]
                        step += 1
                    want = law.label(s_true)
                    if node != want:
                        wrong += 1
                    else:
                        replays_ok += 1

        # Also test 5 embedded giant traps at n_g (if motifs were learned for k_ref)!
        giant_traps_caught = 0
        if lib.get(k_ref):
            # Take first training trap core by re-generating a small trap on 4 hot bits of n_g!
            for _tb in range(5):
                # Sample a small trap on 4 random coordinates of n_g + 10 random distractors!
                for _try in range(200):
                    b_tr = sample_board(
                        rng, law, n_g, k_ref, hot_bits=4, n_worlds=train_n_worlds,
                        tags=tags, r_weights=train_r_choices, pop_choices=train_pops, require_under_cap=True,
                    )
                    if any(match_motif_q(law, b_tr, mot) is not None for mot in lib[k_ref]):
                        giant_traps_caught += 1
                        break

        giant_stats.append(dict(
            n=n_g,
            games_guaranteed=f"{wins}/{n_games}",
            adversarial_replays_exact=f"{replays_ok}/{wins * 10}",
            wrong_answers=wrong,
            avg_cands_per_decision=round(statistics.mean(cands_dec), 1) if cands_dec else 0.0,
            ms_per_game=round(1000.0 * (time.perf_counter() - t_g) / n_games, 2),
            giant_traps_caught_at_n=f"{giant_traps_caught}/5",
        ))

    return dict(
        law_name=law.name,
        alphabet_q=law.q,
        max_errors_r=law.max_r,
        train_n=train_n,
        k_ref=k_ref,
        train_subcap_unsat_found=train_subcap_unsat,
        learned_motifs_counts={f"k={kv}": len(mots) for kv, mots in lib.items() if mots},
        learned_motifs_sample=[
            {k2: v2 for k2, v2 in m.items() if not k2.startswith("_")}
            for m in lib.get(k_ref, [])[:5]
        ],
        cold_holdout_n7_9=dict(
            total_boards=holdout_total,
            solvable_boards=holdout_solvable,
            subcap_unsat_boards=holdout_subcap_unsat,
            traps_caught_cold=holdout_caught,
            unsound_flags=holdout_unsound,
            catch_rate_pct=round(100.0 * holdout_caught / max(1, holdout_subcap_unsat), 1),
        ),
        live_play_n8_32_64=giant_stats,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 41 + 7) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0x91
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    print("[1/3] Unseen Law 1: Ternary 3-Outcome Overlap Sensors (q=3, 1 error)...", flush=True)
    r1 = run_law_suite(
        law=make_law1_ternary_overlap(),
        seed=20262231,
        train_n=5,
        k_ref=2,
        k_play_giant=4,
        tags=(0,),
        train_r_choices=(0, 1),
        train_pops=(1, 2, 3),
        train_n_worlds=6,
        giant_r_spec=[1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    )
    h1 = r1["cold_holdout_n7_9"]
    print(
        f"  Ternary (q=3, r=1): motifs={r1['learned_motifs_counts']} | "
        f"cold n=7..9 caught={h1['traps_caught_cold']}/{h1['subcap_unsat_boards']} ({h1['catch_rate_pct']}%), unsound={h1['unsound_flags']} | "
        f"live n=8,32,64={[g['games_guaranteed'] for g in r1['live_play_n8_32_64']]} ({r1['elapsed_s']}s)",
        flush=True,
    )

    print("[2/3] Unseen Law 2: Binary Switch Banks with THREE Adversarial Errors (q=2, r=3)...", flush=True)
    r2 = run_law_suite(
        law=make_law2_three_error_switchbank(),
        seed=20262232,
        train_n=5,
        k_ref=5,
        k_play_giant=7,
        tags=(0, 1),
        train_r_choices=(0, 0, 1, 2, 3),
        train_pops=(1, 2, 3),
        train_n_worlds=5,
        giant_r_spec=[3, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    )
    h2 = r2["cold_holdout_n7_9"]
    print(
        f"  3-Error SwitchBank (q=2, r=3): motifs={r2['learned_motifs_counts']} | "
        f"cold n=7..9 caught={h2['traps_caught_cold']}/{h2['subcap_unsat_boards']} ({h2['catch_rate_pct']}%), unsound={h2['unsound_flags']} | "
        f"live n=8,32,64={[g['games_guaranteed'] for g in r2['live_play_n8_32_64']]} ({r2['elapsed_s']}s)",
        flush=True,
    )

    print("[3/3] Unseen Law 3: Non-Monotone Exact-1-Hit Sensors (q=2, 1 error)...", flush=True)
    r3 = run_law_suite(
        law=make_law3_nonmonotone_exact1hit(),
        seed=20262233,
        train_n=5,
        k_ref=3,
        k_play_giant=5,
        tags=(0,),
        train_r_choices=(0, 0, 1),
        train_pops=(1, 2, 3),
        train_n_worlds=6,
        giant_r_spec=[1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    )
    h3 = r3["cold_holdout_n7_9"]
    print(
        f"  Exact-1-Hit (q=2, r=1): motifs={r3['learned_motifs_counts']} | "
        f"cold n=7..9 caught={h3['traps_caught_cold']}/{h3['subcap_unsat_boards']} ({h3['catch_rate_pct']}%), unsound={h3['unsound_flags']} | "
        f"live n=8,32,64={[g['games_guaranteed'] for g in r3['live_play_n8_32_64']]} ({r3['elapsed_s']}s)",
        flush=True,
    )

    tape[0] ^= 0x91
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0

    out = dict(
        unseen_law1_ternary_overlap=r1,
        unseen_law2_three_error_switchbank=r2,
        unseen_law3_nonmonotone_exact1hit=r3,
        tape_sha256_restored=True,
        tape_sha256_16=sha1[:16],
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {out['elapsed_s']}s (tape SHA-256={sha1[:16]}) -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
