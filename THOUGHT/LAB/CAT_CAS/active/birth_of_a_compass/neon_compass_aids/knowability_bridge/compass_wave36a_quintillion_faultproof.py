#!/usr/bin/env python3
"""Wave 36A1: Fault-Proof Compass (Killing Reader 64's 0/8,448 Single-Glitch Crisis)
and Zero-Table Algebraic Group-Inversion Compass Scaling to B_16 (1.37e18 worlds)
and B_32 (1.13e45 worlds) with Active 1-Fault Self-Correction.

FRAME: bridge
CONSTRUCTION INPUTS: Reader 64 public B_4 legal menus (exact independent.py group(4) + instrument63.design), anonymous phase-probe oracle with unknown rotation u, reflection s, and pulse polarity h in {-1, +1}, gains (1,1,2) and (2,1,2), and pure group geometry of B_d without world-table enumeration
VERIFICATION INPUTS: exact stress64.py physical() and falsify() audit on all 12 B_4 menus, exhaustive single non-anchor and anchor (k=0) quarter-turn faults, random B_d instances for d in {4, 6, 8, 12, 16, 32}, critic kill controls (NK1..NK5), and SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave36a_quintillion_faultproof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, eliminate single-fault silent forgeries and replace world-table enumeration with algebraic generator recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary phase probes with unknown rotation, reflection, pulse polarity, and single quarter-turn glitches
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
R64_DIR = CAT_CAS / "active/birth_of_a_compass/self_expanding_compass/learning_to_question_the_instrument"
R63_DIR = CAT_CAS / "active/birth_of_a_compass/self_expanding_compass/learning_to_choose_instruments"
PORTS_PY = CAT_CAS / "active/birth_of_a_compass/discovery_law/independent.py"

for p in (R64_DIR, R63_DIR):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import instrument63  # noqa: E402
import planner64  # noqa: E402

# Reader 64 learned code from school64.holo (zero torch import -> 0.05s startup!)
R64_CODE = {
    "base": [1, 1, 2],
    "edit": [2, 1, 2],
    "seeds": [[1, 0, 1], [3, 1, 4]],
    "flip": [0, 3, 2, 1],
    "rule": [6, -8],
}

OUT_JSON = HERE / "compass_wave36a_quintillion_faultproof_results.json"


# ---------------------------------------------------------------------------
# Exact zero-torch reproduction of cases64.atlas(4) + cases64.present() & stress64.falsify()
# ---------------------------------------------------------------------------

def load_b4_presentations() -> List[Tuple[int, List[int], List[Tuple[int, int, int]]]]:
    """Reproduce Reader 64's exact 12 B_4 presentations (cases64.py lines 44-76) without loading torch."""
    spec = spec_from_file_location("independent36a", PORTS_PY)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    maps = mod.group(4)
    inputs = [tuple(1 if i != j else -1 for i in range(4)) for j in range(-1, 3)]
    U = [
        sum(1 << (j * 4 + i) for j, x in enumerate(inputs) for i, z in enumerate(mod.act(m, x)) if z < 0)
        for m in maps
    ]
    assert len(set(U)) == 384
    out = []
    for i in range(12):
        seed = 64153000 + 4 * 100 + i
        rng = random.Random(seed)
        rename = rng.sample(range(16), 16)
        V = [sum(1 << j for k_i, j in enumerate(rename) if (w >> k_i) & 1) for w in U]
        rng.shuffle(V)
        deck, _ = instrument63.design(16, set(), seed + 10000)
        out.append((i, V, deck))
    return out


def stress64_physical(tree: Any, deck: Sequence[Tuple[int, int, int]], w: int, h: int,
                      where: int = -1, add: int = 0) -> Tuple[Optional[Tuple[int, int]], List[Tuple[int, Tuple[int, ...], int]]]:
    """Exact verbatim copy of Reader 64 stress64.physical() (lines 32-56), extended cleanly so
    where == 0 also tests anchor faults!"""
    top = tree
    k = 0
    sign = 0
    path = []
    anchor = 0
    while len(top) == 3:
        j, a, branch = top
        value = sum(v * ((w >> i) & 1) for i, v in zip(deck[j], a))
        if k == 0:
            anchor = 4 * (value + (add if where == 0 else 0)) + h
            top = branch["*"]
        else:
            ticks = (4 * value + (4 * add if where == k else 0) - anchor) % 16
            folded = min(ticks, 16 - ticks)
            r = (1, 3, 7, 5).index(folded)
            path.append((j, tuple(a), r))
            if not sign and r in (1, 3):
                sign = 1 if r == 1 else -1
            key = str((-r if sign < 0 else r) % 4)
            if key not in branch:
                return None, path
            top = branch[key]
        k += 1
    return (top[0], sign * top[1]), path


def stress64_falsify_fast(tree: Any, W: Sequence[int], deck: Sequence[Tuple[int, int, int]],
                          include_anchor: bool = False) -> Dict[str, int]:
    """Exact stress64.falsify() audit (forward physical fault replay + inverse Hamming-distance-1 audit)."""
    tasks = [(w, h) for w in W for h in (-1, 1)]
    people = np.array([w for w, _ in tasks], dtype=np.int64)
    polarity = np.array([h for _, h in tasks], dtype=np.int16)

    def val_vec(j: int, a: Sequence[int]) -> np.ndarray:
        return sum(g * ((people >> i) & 1) for i, g in zip(deck[j], a)).astype(np.int16)

    ref = val_vec(tree[0], tree[1])
    counts: Counter = Counter()
    for t, (w, h) in enumerate(tasks):
        ans, path = stress64_physical(tree, deck, w, h)
        assert ans == (w, h), f"nominal mismatch: got {ans}, expected {(w, h)}"
        counts["nominal"] += 1
        distance = np.zeros(len(tasks), dtype=np.int16)
        for j, a, r in path:
            distance += ((val_vec(j, a) - ref) * polarity) % 4 != r
        assert list(np.flatnonzero(distance == 0)) == [t]
        counts["certifiable"] += int(not np.any(distance == 1))
        counts["world_certifiable"] += int(not np.any((distance == 1) & (people != w)))
        for index in range(1, len(path) + 1):
            for shift in (1, 2, 3):
                out, _ = stress64_physical(tree, deck, w, h, index, shift)
                counts["perturbed"] += 1
                if out is None:
                    counts["refusal"] += 1
                else:
                    assert out != ans
                    counts["false_joint"] += 1
                    counts["wrong_world"] += int(out[0] != w)
                    counts["wrong_setting"] += int(out[1] != h)
        if include_anchor:
            for shift in (1, 2, 3):
                out, _ = stress64_physical(tree, deck, w, h, 0, shift)
                counts["anchor_perturbed"] += 1
                if out is None:
                    counts["anchor_refusal"] += 1
                elif out != ans:
                    counts["anchor_false_joint"] += 1
                    counts["anchor_wrong_world"] += int(out[0] != w)
    return dict(counts)


def catalytic_tape_run(seed: int, payload_words: Sequence[int], skip_uncompute: bool = False) -> Dict[str, Any]:
    rng = random.Random(seed)
    tape = [rng.getrandbits(32) for _ in range(256)]
    h0 = hashlib.sha256(b"".join(w.to_bytes(4, "little") for w in tape)).hexdigest()
    for i, val in enumerate(payload_words):
        tape[i % 256] ^= (val & 0xFFFFFFFF)
    if not skip_uncompute:
        for i, val in enumerate(payload_words):
            tape[i % 256] ^= (val & 0xFFFFFFFF)
    h1 = hashlib.sha256(b"".join(w.to_bytes(4, "little") for w in tape)).hexdigest()
    return {"sha_before": h0, "sha_after": h1, "restored": (h0 == h1)}


# ---------------------------------------------------------------------------
# Part 1A: Adaptive +1/+2 Contact Leaf-Certifying Wrapper on Reader 64 Trees!
# ---------------------------------------------------------------------------

def harden_tree_adaptive_leaves(
    tree6: Any,
    W: Sequence[int],
    deck: Sequence[Tuple[int, int, int]],
    extra_contacts: int,
) -> Any:
    """Given ANY solved Reader 64 6-contact tree on (W, deck), append `extra_contacts`
    (1 -> 7 total, 2 -> 8 total) adaptive legal-menu check contacts at each leaf to
    separate that leaf from ALL Hamming-distance-1 colliding source tasks (plus anchor shifts)!
    Uses ONLY public W, deck, and tree6 (ZERO hidden world/polarity)."""
    tasks = [(w, h) for w in W for h in (-1, 1)]
    people = np.array([w for w, _ in tasks], dtype=np.int64)
    polarity = np.array([h for _, h in tasks], dtype=np.int16)
    K = len(deck)
    sites = np.array(deck, dtype=np.int64)
    bits = ((people[:, None, None] >> sites[None, :, :]) & 1).astype(np.int16)
    v_base = (bits @ np.array([1, 1, 2], dtype=np.int16)) % 4
    v_edit = (bits @ np.array([2, 1, 2], dtype=np.int16)) % 4
    vals = np.concatenate([v_base, v_edit], axis=1)  # (768, 2K)
    opts = [(q, [1, 1, 2]) for q in range(K)] + [(q, [2, 1, 2]) for q in range(K)]

    q0 = tree6[0]
    ref_v = vals[:, q0:q0 + 1]
    R = ((vals - ref_v) * polarity[:, None]) % 4  # (768, 2K)

    # Precompute leaf signatures & colliding distance-1 neighbor sets for every task
    # Note: in stress64_physical(), leaves of tree6 are keyed by normalized path, and BOTH (w, +h)
    # and (w, -h) with opposite sign-locks share the exact same physical leaf if they have opposite sign!
    # So we walk the tree recursively and attach check nodes at each physical leaf for the
    # exact set of tasks reaching that leaf cleanly!
    def val_col(j: int, a: Sequence[int]) -> np.ndarray:
        return vals[:, j if list(a) == [1, 1, 2] else (K + j)]

    def transform(node: Any, used_qs: set, path_checks: List[Tuple[int, Sequence[int], int]],
                  depth: int) -> Any:
        if len(node) == 2:
            # Leaf [w_leaf, h_stored]! Find the exact clean task(s) reaching this leaf
            # Note: under stress64_physical, sign is locked by first odd r in path_checks!
            # The tasks reaching this leaf cleanly have raw r_k matching path_checks up to global sign!
            w_leaf, h_stored = node
            # Identify the two mirror tasks (w_leaf, +h_stored) and (w_leaf, -h_stored) -- actually
            # for a fixed normalized path, sign = +1 gives (w_leaf, h_stored), sign = -1 gives (w_leaf, -h_stored)
            # Wait: check which tasks actually follow this exact normalized path cleanly!
            clean_idxs = []
            for ti, (w, h) in enumerate(tasks):
                # Check if (w, h) follows path_checks cleanly
                ok = True
                sgn = 0
                for qj, ga, expected_key in path_checks:
                    rk = int(R[ti, qj if list(ga) == [1, 1, 2] else (K + qj)])
                    if not sgn and rk in (1, 3):
                        sgn = 1 if rk == 1 else -1
                    k_now = (-rk if sgn < 0 else rk) % 4
                    if k_now != expected_key:
                        ok = False
                        break
                if ok:
                    clean_idxs.append((ti, sgn))
            assert len(clean_idxs) >= 1

            # For each clean task reaching this leaf, find ALL distance-1 intruders (any task whose
            # normalized path matches on all-but-1 contact OR anchor-shifted path matches all contacts!)
            # Vectorized: compute normalized key along path_checks for all 768 tasks!
            # Even sharper: use raw r_k matching the clean task's raw r_k on >= len-1 contacts!
            intruders_by_clean = []
            for ti, sgn in clean_idxs:
                dist_raw = np.zeros(len(tasks), dtype=np.int16)
                raw_clean = []
                for qj, ga, _ in path_checks:
                    col = R[:, qj if list(ga) == [1, 1, 2] else (K + qj)]
                    rc_i = int(col[ti])
                    raw_clean.append(rc_i)
                    dist_raw += (col != rc_i)
                # Intruders are all tasks v != ti with dist_raw[v] == 1, PLUS anchor-shifted intruders
                # where (col[v] + delta) % 4 == rc_i for all contacts!
                intr_mask = (dist_raw == 1)
                for delta in (1, 2, 3):
                    ash = np.ones(len(tasks), dtype=bool)
                    for (qj, ga, _), rc_i in zip(path_checks, raw_clean):
                        col = R[:, qj if list(ga) == [1, 1, 2] else (K + qj)]
                        ash &= (((col + delta) & 3) == rc_i)
                    intr_mask |= ash
                intr_mask[ti] = False
                intruders_by_clean.append((ti, sgn, np.flatnonzero(intr_mask)))

            # Greedily choose `extra_contacts` distinct unused triples separating ALL intruders!
            avail = [c for c in range(2 * K) if (c % K) not in used_qs]
            chosen: List[int] = []
            rem_intruders = [set(arr.tolist()) for _, _, arr in intruders_by_clean]
            local_used = set(used_qs)
            for _ in range(extra_contacts):
                best_c = -1
                best_killed = -1
                for c in avail:
                    if (c % K) in local_used:
                        continue
                    rc = R[:, c]
                    killed = 0
                    for (ti, _, _), rem_s in zip(intruders_by_clean, rem_intruders):
                        rt = int(rc[ti])
                        for v in rem_s:
                            if int(rc[v]) != rt:
                                killed += 1
                    if killed > best_killed:
                        best_killed = killed
                        best_c = c
                if best_c < 0:
                    break
                chosen.append(best_c)
                local_used.add(best_c % K)
                rc = R[:, best_c]
                for idx_c, (ti, _, _) in enumerate(intruders_by_clean):
                    rt = int(rc[ti])
                    rem_intruders[idx_c] = {v for v in rem_intruders[idx_c] if int(rc[v]) == rt}

            # Build the tiny linear check chain under this leaf
            def build_chain(pos: int, active_clean: List[Tuple[int, int]]) -> Any:
                if pos == len(chosen):
                    return node
                col_c = chosen[pos]
                qj, ga = opts[col_c]
                ch_map: Dict[str, List[Tuple[int, int]]] = {}
                for ti, sgn in active_clean:
                    rk = int(R[ti, col_c])
                    sgn2 = sgn if sgn else (1 if rk == 1 else (-1 if rk == 3 else 0))
                    key = str((-rk if sgn2 < 0 else rk) % 4)
                    ch_map.setdefault(key, []).append((ti, sgn2))
                return [qj, ga, {k: build_chain(pos + 1, grp) for k, grp in ch_map.items()}]

            return build_chain(0, [(ti, sgn) for ti, sgn, _ in intruders_by_clean])

        # Internal node [q, gain, children]
        q, gain, children = node
        if depth == 0:
            return [q, gain, {"*": transform(children["*"], used_qs | {q}, [], 1)}]
        new_ch = {}
        for k_str, sub in children.items():
            new_ch[k_str] = transform(sub, used_qs | {q}, path_checks + [(q, gain, int(k_str))], depth + 1)
        return [q, gain, new_ch]

    return transform(tree6, set(), [], 0)


# ---------------------------------------------------------------------------
# Part 1B: Vectorized Fixed Legal-Menu Schedules (D2 Certify + D3 Active Self-Correct!)
# ---------------------------------------------------------------------------

def precompute_raw_table(W: Sequence[int], deck: Sequence[Tuple[int, int, int]]) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, Tuple[int, int, int]]]]:
    tasks_w = np.array([w for w in W for _ in (-1, 1)], dtype=np.int64)
    tasks_h = np.array([h for _ in W for h in (-1, 1)], dtype=np.int16)
    K = len(deck)
    sites = np.array(deck, dtype=np.int64)
    bits = ((tasks_w[:, None, None] >> sites[None, :, :]) & 1).astype(np.int16)
    v_base = (bits @ np.array([1, 1, 2], dtype=np.int16)) % 4
    v_edit = (bits @ np.array([2, 1, 2], dtype=np.int16)) % 4
    vals = np.concatenate([v_base, v_edit], axis=1)
    opts = [(q, (1, 1, 2)) for q in range(K)] + [(q, (2, 1, 2)) for q in range(K)]
    return vals, tasks_h, opts


def find_faultproof_legal_schedule(
    W: Sequence[int],
    deck: Sequence[Tuple[int, int, int]],
    min_dist: int,
    protect_anchor: bool = True,
    max_contacts: int = 20,
) -> Optional[Tuple[List[Tuple[int, Tuple[int, int, int]]], Dict[str, Any]]]:
    vals, tasks_h, opts = precompute_raw_table(W, deck)
    N_tasks, C = vals.shape
    K = len(deck)
    best_q0 = min(range(K), key=lambda q: int((np.bincount(vals[:, q], minlength=4) ** 2).sum()))
    R = ((vals - vals[:, best_q0:best_q0 + 1]) * tasks_h[:, None]) % 4

    iu, ju = np.triu_indices(N_tasks, k=1)
    dist0 = np.zeros(len(iu), dtype=np.int8)
    ds = [np.zeros(len(iu), dtype=np.int8) for _ in range(3)]
    has_odd = np.zeros(N_tasks, dtype=bool)
    used = {best_q0}
    chosen: List[int] = []
    anchor_req = (min_dist - 1) if protect_anchor else 0

    for _ in range(1, max_contacts):
        m0 = int(dist0.min())
        ms = min(int(x.min()) for x in ds) if protect_anchor else anchor_req
        if m0 >= min_dist and ms >= anchor_req and bool(np.all(has_odd)):
            break
        avail = [c for c in range(C) if (c % K) not in used]
        if not avail:
            return None
        if m0 < min_dist and (not protect_anchor or m0 <= ms):
            ix = np.flatnonzero(dist0 == m0)
            if len(ix) > 4096:
                ix = ix[::len(ix) // 4096]
            scores = (R[iu[ix]][:, avail] != R[ju[ix]][:, avail]).sum(axis=0)
        elif protect_anchor and ms < anchor_req:
            scores = np.zeros(len(avail), dtype=np.int64)
            for d_i in range(3):
                ix = np.flatnonzero(ds[d_i] == ms)
                if len(ix) > 2048:
                    ix = ix[::len(ix) // 2048]
                if len(ix):
                    scores += (R[iu[ix]][:, avail] != ((R[ju[ix]][:, avail] + (d_i + 1)) & 3)).sum(axis=0)
        else:
            missing = np.flatnonzero(~has_odd)
            scores = ((R[missing][:, avail] & 1) == 1).sum(axis=0)

        best = avail[int(np.argmax(scores))]
        chosen.append(best)
        used.add(best % K)
        rc = R[:, best]
        dist0 += (rc[iu] != rc[ju]).astype(np.int8)
        if protect_anchor:
            for d_i in range(3):
                ds[d_i] += (rc[iu] != ((rc[ju] + (d_i + 1)) & 3)).astype(np.int8)
        has_odd |= ((rc & 1) == 1)

        if int(dist0.min()) >= min_dist and (not protect_anchor or min(int(x.min()) for x in ds) >= anchor_req) and bool(np.all(has_odd)):
            schedule = [(best_q0, (1, 1, 2))] + [opts[c] for c in chosen]
            return schedule, {
                "total_contacts": len(schedule),
                "min_pair_dist": int(dist0.min()),
                "min_anchor_shift_dist": (min(int(x.min()) for x in ds) if protect_anchor else None),
            }
    return None


def build_fixed_schedule_tree(W: Sequence[int], deck: Sequence[Tuple[int, int, int]],
                              schedule: Sequence[Tuple[int, Tuple[int, int, int]]]) -> Any:
    q0, a0 = schedule[0]
    rest = schedule[1:]

    def val_of(w: int, q_idx: int, gains: Tuple[int, int, int]) -> int:
        tri = deck[q_idx]
        return sum(g * ((w >> s) & 1) for s, g in zip(tri, gains))

    leaf_check: Dict[Tuple[int, ...], Tuple[int, int]] = {}
    for w in W:
        v0 = val_of(w, q0, a0)
        for h in (-1, 1):
            anchor = 4 * v0 + h
            sign = 0
            keys: List[int] = []
            for q_idx, gains in rest:
                vk = val_of(w, q_idx, gains)
                ticks = (4 * vk - anchor) % 16
                folded = min(ticks, 16 - ticks)
                r = (1, 3, 7, 5).index(folded)
                if not sign and r in (1, 3):
                    sign = 1 if r == 1 else -1
                keys.append((-r if sign < 0 else r) % 4)
            assert sign != 0
            kt = tuple(keys)
            if kt in leaf_check:
                assert leaf_check[kt] == (w, sign * h), f"collision on {kt}"
            else:
                leaf_check[kt] = (w, sign * h)

    def make_node(depth: int, prefix_items: List[Tuple[Tuple[int, ...], Tuple[int, int]]]) -> Any:
        if depth == len(rest):
            w_val, h_store = prefix_items[0][1]
            return [w_val, h_store]
        q_idx, gains = rest[depth]
        buckets: Dict[int, List[Tuple[Tuple[int, ...], Tuple[int, int]]]] = {}
        for kt, wh in prefix_items:
            buckets.setdefault(kt[depth], []).append((kt, wh))
        return [q_idx, list(gains), {str(k): make_node(depth + 1, grp) for k, grp in sorted(buckets.items())}]

    return [q0, list(a0), {"*": make_node(0, list(leaf_check.items()))}]


def verify_fault_decoder_exhaustive(
    W: Sequence[int],
    deck: Sequence[Tuple[int, int, int]],
    schedule: Sequence[Tuple[int, Tuple[int, int, int]]],
    mode: str,
) -> Dict[str, int]:
    q0, a0 = schedule[0]
    rest = schedule[1:]
    m = len(rest)

    def val_of(w: int, q_idx: int, gains: Tuple[int, int, int]) -> int:
        tri = deck[q_idx]
        return sum(g * ((w >> s) & 1) for s, g in zip(tri, gains))

    codebook: Dict[Tuple[int, ...], Tuple[int, int]] = {}
    ball_map: Dict[Tuple[int, ...], Tuple[int, int]] = {}
    ball_collisions = 0
    for w in W:
        v0 = val_of(w, q0, a0)
        for h in (-1, 1):
            anchor = 4 * v0 + h
            cwt = tuple(
                (1, 3, 7, 5).index(min((4 * val_of(w, q_idx, gains) - anchor) % 16,
                                       16 - ((4 * val_of(w, q_idx, gains) - anchor) % 16)))
                for q_idx, gains in rest
            )
            assert cwt not in codebook
            codebook[cwt] = (w, h)
            if mode == "correct":
                if cwt in ball_map:
                    ball_collisions += 1
                ball_map[cwt] = (w, h)
                for pos in range(m):
                    for delta in (1, 2, 3):
                        alt = list(cwt)
                        alt[pos] = (alt[pos] + delta) & 3
                        altt = tuple(alt)
                        if altt in ball_map:
                            ball_collisions += 1
                        ball_map[altt] = (w, h)
                for delta in (1, 2, 3):
                    altt = tuple((x + delta) & 3 for x in cwt)
                    if altt in ball_map:
                        ball_collisions += 1
                    ball_map[altt] = (w, h)

    clean_ok = 0
    na_tot = na_ok = na_forg = 0
    an_tot = an_ok = an_forg = 0
    for w in W:
        v0 = val_of(w, q0, a0)
        v_rest = [val_of(w, q_idx, gains) for q_idx, gains in rest]
        for h in (-1, 1):
            anchor = 4 * v0 + h
            obs_c = tuple((1, 3, 7, 5).index(min((4 * vk - anchor) % 16, 16 - ((4 * vk - anchor) % 16))) for vk in v_rest)
            pred_c = codebook.get(obs_c) if mode == "detect" else ball_map.get(obs_c)
            if pred_c == (w, h):
                clean_ok += 1
            for where in range(m):
                for add in (1, 2, 3):
                    na_tot += 1
                    obst = tuple(
                        (1, 3, 7, 5).index(min((4 * vk + (4 * add if k_i == where else 0) - anchor) % 16,
                                               16 - ((4 * vk + (4 * add if k_i == where else 0) - anchor) % 16)))
                        for k_i, vk in enumerate(v_rest)
                    )
                    if mode == "detect":
                        p = codebook.get(obst)
                        if p is None:
                            na_ok += 1
                        elif p != (w, h):
                            na_forg += 1
                    else:
                        p = ball_map.get(obst)
                        if p == (w, h):
                            na_ok += 1
                        elif p is not None:
                            na_forg += 1
            for add in (1, 2, 3):
                an_tot += 1
                bad_a = 4 * (v0 + add) + h
                obst = tuple((1, 3, 7, 5).index(min((4 * vk - bad_a) % 16, 16 - ((4 * vk - bad_a) % 16))) for vk in v_rest)
                if mode == "detect":
                    p = codebook.get(obst)
                    if p is None:
                        an_ok += 1
                    elif p != (w, h):
                        an_forg += 1
                else:
                    p = ball_map.get(obst)
                    if p == (w, h):
                        an_ok += 1
                    elif p is not None:
                        an_forg += 1

    return {
        "contacts": len(schedule),
        "ball_collisions": ball_collisions,
        "clean_ok": clean_ok,
        "clean_total": len(W) * 2,
        "non_anchor_total": na_tot,
        "non_anchor_ok": na_ok,
        "non_anchor_silent_forgery": na_forg,
        "anchor_total": an_tot,
        "anchor_ok": an_ok,
        "anchor_silent_forgery": an_forg,
    }


def run_part1_b4_faultproof() -> Dict[str, Any]:
    b4_cases = load_b4_presentations()
    base6_totals: Counter = Counter()
    adap7_totals: Counter = Counter()
    adap8_totals: Counter = Counter()
    d2_stress_totals: Counter = Counter()
    d2_full_totals: Counter = Counter()
    d3_full_totals: Counter = Counter()
    d2_contacts: List[int] = []
    d3_contacts: List[int] = []
    per_case: List[Dict[str, Any]] = []

    for ci, W, deck in b4_cases:
        # 1) Baseline 6-contact Reader 64 tree + Adaptive +1 (7-contact) & +2 (8-contact) leaf-hardened trees!
        tree6, _ = planner64.build(W, deck, 6, R64_CODE, "learn", True)
        c6 = None
        c7 = None
        c8 = None
        if tree6 is not None:
            c6 = stress64_falsify_fast(tree6, W, deck, include_anchor=True)
            base6_totals.update(c6)
            tree7 = harden_tree_adaptive_leaves(tree6, W, deck, extra_contacts=1)
            c7 = stress64_falsify_fast(tree7, W, deck, include_anchor=True)
            adap7_totals.update(c7)
            tree8 = harden_tree_adaptive_leaves(tree6, W, deck, extra_contacts=2)
            c8 = stress64_falsify_fast(tree8, W, deck, include_anchor=True)
            adap8_totals.update(c8)

        # 2) Non-adaptive legal-menu Distance-2 (100% certifiable, 0 silent forgeries including anchor k=0!)
        res_d2 = find_faultproof_legal_schedule(W, deck, min_dist=2, protect_anchor=True, max_contacts=18)
        assert res_d2 is not None
        sched_d2, stats_d2 = res_d2
        d2_contacts.append(len(sched_d2))
        ex_d2 = verify_fault_decoder_exhaustive(W, deck, sched_d2, mode="detect")
        assert ex_d2["clean_ok"] == 768
        assert ex_d2["non_anchor_silent_forgery"] == 0 and ex_d2["anchor_silent_forgery"] == 0
        d2_full_totals.update(ex_d2)
        tree_d2 = build_fixed_schedule_tree(W, deck, sched_d2)
        c_d2 = stress64_falsify_fast(tree_d2, W, deck, include_anchor=True)
        assert c_d2["certifiable"] == 768 and c_d2.get("false_joint", 0) == 0 and c_d2.get("anchor_false_joint", 0) == 0
        d2_stress_totals.update(c_d2)

        # 3) Non-adaptive legal-menu Distance-3 (100% ACTIVE 1-fault self-correction including anchor k=0!)
        res_d3 = find_faultproof_legal_schedule(W, deck, min_dist=3, protect_anchor=True, max_contacts=22)
        assert res_d3 is not None
        sched_d3, stats_d3 = res_d3
        d3_contacts.append(len(sched_d3))
        ex_d3 = verify_fault_decoder_exhaustive(W, deck, sched_d3, mode="correct")
        assert ex_d3["ball_collisions"] == 0 and ex_d3["clean_ok"] == 768
        assert ex_d3["non_anchor_ok"] == ex_d3["non_anchor_total"] and ex_d3["non_anchor_silent_forgery"] == 0
        assert ex_d3["anchor_ok"] == ex_d3["anchor_total"] and ex_d3["anchor_silent_forgery"] == 0
        d3_full_totals.update(ex_d3)

        per_case.append({
            "b4_index": ci,
            "base6_solved": tree6 is not None,
            "base6_certifiable": c6["certifiable"] if c6 else None,
            "base6_false_joint": c6.get("false_joint", 0) if c6 else None,
            "adap7_certifiable": c7["certifiable"] if c7 else None,
            "adap7_false_joint": c7.get("false_joint", 0) if c7 else None,
            "adap8_certifiable": c8["certifiable"] if c8 else None,
            "adap8_false_joint": c8.get("false_joint", 0) if c8 else None,
            "fixed_d2_contacts": len(sched_d2),
            "fixed_d3_contacts": len(sched_d3),
        })

    return {
        "presentations": 12,
        "total_tasks": 12 * 768,
        "base6_r64_totals": dict(base6_totals),
        "adaptive_7contact_leaf_hardened_totals": dict(adap7_totals),
        "adaptive_8contact_leaf_hardened_totals": dict(adap8_totals),
        "fixed_d2_contacts_hist": dict(Counter(d2_contacts)),
        "fixed_d2_stress64_totals": dict(d2_stress_totals),
        "fixed_d2_exhaustive_totals": dict(d2_full_totals),
        "fixed_d3_contacts_hist": dict(Counter(d3_contacts)),
        "fixed_d3_exhaustive_totals": dict(d3_full_totals),
        "per_case": per_case,
    }


# ---------------------------------------------------------------------------
# Part 2: Zero-Table Algebraic Group-Inversion + Active 1-Fault Self-Correcting
#         Compass for Arbitrary B_d (d = 4, 6, 8, 12, 16 [1.37e18], 32 [1.13e45])
# ---------------------------------------------------------------------------

class AnonymousPhaseOracleBd:
    def __init__(self, d: int, perm: Sequence[int], signs: Sequence[int], h: int,
                 faults: Optional[Dict[int, int]] = None) -> None:
        self.d = d
        self._perm = list(perm)
        self._signs = list(signs)
        self._h = h
        self._faults = dict(faults or {})
        self._anchor_val: Optional[int] = None
        self.contacts_used = 0

    def _bit(self, idx: int) -> int:
        row, col = divmod(idx, self.d)
        if row == 0:
            return self._signs[col]
        return self._signs[col] ^ (1 if col == self._perm[row - 1] else 0)

    def query(self, sites: Tuple[int, int, int], gains: Tuple[int, int, int]) -> int:
        assert len(set(sites)) == 3
        assert gains in ((1, 1, 2), (2, 1, 2))
        k = self.contacts_used
        self.contacts_used += 1
        val = sum(g * self._bit(s) for s, g in zip(sites, gains))
        add = self._faults.get(k, 0)
        if k == 0:
            self._anchor_val = 4 * (val + add) + self._h
            return 0
        assert self._anchor_val is not None
        ticks = (4 * (val + add) - self._anchor_val) % 16
        folded = min(ticks, 16 - ticks)
        return (1, 3, 7, 5).index(folded)


def solve_bd_zero_table_clean(oracle: AnonymousPhaseOracleBd) -> Tuple[List[int], List[int], int]:
    d = oracle.d
    alpha = d

    def idx(r: int, c: int) -> int:
        return r * d + c

    oracle.query((idx(0, 0), alpha, idx(0, 1)), (2, 1, 2))

    def even_cmp(u: int, v: int) -> int:
        r = oracle.query((u, alpha, v), (2, 1, 2))
        assert r in (0, 2)
        return r >> 1

    m02 = even_cmp(idx(0, 0), idx(0, 2))
    m23 = even_cmp(idx(0, 2), idx(0, 3))
    m03 = even_cmp(idx(0, 0), idx(0, 3))
    C = m02 ^ m23 ^ m03
    m12 = even_cmp(idx(0, 1), idx(0, 2))

    s_rel = [0] * d
    s_rel[0] = 0
    s_rel[2] = m02 ^ C
    s_rel[3] = m03 ^ C
    s_rel[1] = m12 ^ s_rel[2] ^ C
    for j in range(4, d):
        s_rel[j] = even_cmp(idx(0, 0), idx(0, j)) ^ C

    def find_row1_flip() -> int:
        elig = list(range(1, d))
        i = 0
        while i + 1 < len(elig):
            c1, c2 = elig[i], elig[i + 1]
            if (even_cmp(idx(1, c1), idx(1, c2)) ^ C ^ s_rel[c1] ^ s_rel[c2]) == 1:
                return c1 if (even_cmp(idx(1, c1), idx(0, c1)) ^ C) == 1 else c2
            i += 2
        if i < len(elig):
            c_last = elig[i]
            return c_last if (even_cmp(idx(1, c_last), idx(0, c_last)) ^ C) == 1 else 0
        return 0

    perm = [-1] * d
    p0 = find_row1_flip()
    perm[0] = p0
    used_cols = {p0}
    alpha_base = s_rel[0] ^ (1 if p0 == 0 else 0)

    def bit_base(r: int, col: int) -> int:
        return s_rel[col] if r == 0 else (s_rel[col] ^ (1 if col == p0 else 0))

    t_site = next((idx(0, col) for col in range(d) if bit_base(0, col) != alpha_base), idx(1, p0))
    uv = [idx(0, c) for c in range(d) if idx(0, c) != t_site][:2]
    p_A_base = (alpha_base + 2 * (s_rel[0] ^ s_rel[1])) % 4
    p_R_base = (bit_base(*divmod(t_site, d)) + 2 * (bit_base(*divmod(uv[0], d)) ^ bit_base(*divmod(uv[1], d)))) % 4
    delta_R0 = (p_R_base - p_A_base) % 4
    y_R = oracle.query((uv[0], t_site, uv[1]), (2, 1, 2))
    assert delta_R0 in (1, 3) and y_R in (1, 3)
    q_hc = (y_R * delta_R0) % 4

    p_T_base = (s_rel[0] + s_rel[1] + 2 * s_rel[2]) % 4
    D_T0 = (p_T_base - p_A_base) % 4
    y_T = oracle.query((idx(0, 0), idx(0, 1), idx(0, 2)), (1, 1, 2))
    y_T_c0 = (q_hc * D_T0) % 4
    y_T_c1 = (q_hc * (D_T0 + 1)) % 4
    assert y_T in (y_T_c0, y_T_c1)
    c_comp = 0 if y_T == y_T_c0 else 1
    h_est = (1 if q_hc == 1 else -1) * (1 if c_comp == 0 else -1)
    h_inv = 1 if h_est == 1 else 3
    signs = [s ^ c_comp for s in s_rel]
    p_A_true = ((signs[0] ^ (1 if p0 == 0 else 0)) + 2 * (signs[0] ^ signs[1])) % 4

    for r in range(2, d):
        rem = [c for c in range(d) if c not in used_cols]
        if len(rem) == 1:
            perm[r - 1] = rem[0]
            used_cols.add(rem[0])
            continue
        found = -1
        zeros = [c for c in rem if signs[c] == 0]
        ones = [c for c in rem if signs[c] == 1]
        while len(zeros) >= 1 and len(ones) >= 1 and (len(zeros) + len(ones)) >= 3 and found < 0:
            c0, c1 = zeros.pop(), ones.pop()
            c2 = zeros.pop() if len(zeros) >= len(ones) else ones.pop()
            v_none = (signs[c0] + signs[c1] + 2 * signs[c2]) % 4
            y = oracle.query((idx(r, c0), idx(r, c1), idx(r, c2)), (1, 1, 2))
            dv = ((p_A_true + h_inv * y) % 4 - v_none) % 4
            if dv == 1:
                found = c0
            elif dv == 3:
                found = c1
            elif dv == 2:
                found = c2
        rem_left = zeros + ones
        dummy = next(iter(used_cols))
        while len(rem_left) >= 2 and found < 0:
            if len(rem_left) == 2:
                cA, cB = rem_left[0], rem_left[1]
                v_none = (signs[cA] + signs[dummy] + 2 * signs[dummy]) % 4
                y = oracle.query((idx(r, cA), idx(r, dummy), idx(0, dummy)), (1, 1, 2))
                dv = ((p_A_true + h_inv * y) % 4 - v_none) % 4
                found = cA if dv != 0 else cB
                break
            cA, cB = rem_left.pop(), rem_left.pop()
            v_none = (signs[cA] + signs[dummy] + 2 * signs[cB]) % 4
            y = oracle.query((idx(r, cA), idx(r, dummy), idx(r, cB)), (1, 1, 2))
            dv = ((p_A_true + h_inv * y) % 4 - v_none) % 4
            if dv in (1, 3):
                found = cA
            elif dv == 2:
                found = cB
        if found < 0:
            found = rem_left[0]
        perm[r - 1] = found
        used_cols.add(found)

    perm[d - 1] = next(c for c in range(d) if c not in used_cols)
    return perm, signs, h_est


def solve_bd_zero_table_self_correcting(oracle: AnonymousPhaseOracleBd) -> Dict[str, Any]:
    d = oracle.d
    alpha = d

    def idx(r: int, c: int) -> int:
        return r * d + c

    # Contact 0: physical anchor A0
    oracle.query((idx(0, 0), alpha, idx(0, 1)), (2, 1, 2))

    # Stage 0: 3 completely edge-disjoint 3-edge paths between (0,0) and (0,1) -> exact anchor shift delta_anchor!
    aux_pool = [s for s in range(d * d) if s not in (idx(0, 0), idx(0, 1), alpha)]
    path_sums: List[int] = []
    for t in range(3):
        u_t, v_t = aux_pool[2 * t], aux_pool[2 * t + 1]
        y_a = oracle.query((idx(0, 0), alpha, u_t), (2, 1, 2))
        y_b = oracle.query((u_t, alpha, v_t), (2, 1, 2))
        y_c = oracle.query((v_t, alpha, idx(0, 1)), (2, 1, 2))
        path_sums.append((-(y_a + y_b + y_c)) % 4)

    delta_anchor, delta_votes = Counter(path_sums).most_common(1)[0]
    assert delta_votes >= 2
    fault_healed = (delta_anchor != 0) or (delta_votes < 3)
    fault_hint = "anchor_k0" if delta_anchor != 0 else ("stage0_edge" if delta_votes < 3 else "none")

    def raw_q(sites: Tuple[int, int, int], gains: Tuple[int, int, int]) -> int:
        return (oracle.query(sites, gains) - delta_anchor) % 4

    def even_cmp_safe(u: int, v: int) -> Tuple[int, bool]:
        r = raw_q((u, alpha, v), (2, 1, 2))
        return ((r >> 1), False) if r in (0, 2) else (-1, True)

    # Stage 1: Fault-tolerant row-0 sign graph
    # For EVERY j in 2..d-1, (m(0, j), m(1, j)) is an EDGE-DISJOINT vote for C = s0 ^ s1!
    # At d == 4 we only have j=2, 3 (2 disjoint pairs), so add ONE extra disjoint pair w3 = idx(1, 2)
    # giving 3 completely EDGE-DISJOINT votes -> majority is 100% tie-free under ANY single fault!
    m0: Dict[int, int] = {}
    m1: Dict[int, int] = {}
    for j in range(2, d):
        b0, o0 = even_cmp_safe(idx(0, 0), idx(0, j))
        if o0:
            fault_healed = True
            fault_hint = f"row0_m0_{j}_odd"
        m0[j] = b0
        b1, o1 = even_cmp_safe(idx(0, 1), idx(0, j))
        if o1:
            fault_healed = True
            fault_hint = f"row0_m1_{j}_odd"
        m1[j] = b1

    c_votes = [m0[j] ^ m1[j] for j in range(2, d) if m0[j] >= 0 and m1[j] >= 0]
    if d == 4:
        w3 = idx(1, 2)
        bw0, ow0 = even_cmp_safe(idx(0, 0), w3)
        if ow0:
            fault_healed = True
            fault_hint = "row0_w3_0_odd"
        bw1, ow1 = even_cmp_safe(idx(0, 1), w3)
        if ow1:
            fault_healed = True
            fault_hint = "row0_w3_1_odd"
        if bw0 >= 0 and bw1 >= 0:
            c_votes.append(bw0 ^ bw1)
    C_true = Counter(c_votes).most_common(1)[0][0]

    s_rel = [0] * d
    s_rel[0] = 0
    s_rel[1] = C_true
    suspects = [j for j in range(2, d) if m0[j] < 0 or m1[j] < 0 or (m0[j] ^ m1[j]) != C_true]
    for j in range(2, d):
        if j not in suspects:
            s_rel[j] = m0[j] ^ C_true
    if suspects:
        assert len(suspects) == 1
        js = suspects[0]
        fault_healed = True
        if fault_hint == "none":
            fault_hint = f"row0_pair_{js}_even2"
        ref_c = 3 if js == 2 else 2
        m_tie, o_tie = even_cmp_safe(idx(0, ref_c), idx(0, js))
        assert not o_tie
        s_rel[js] = s_rel[ref_c] ^ m_tie ^ C_true

    # Stage 2: Fault-tolerant row-1 recovery
    def solve_row1_safe() -> int:
        nonlocal fault_healed, fault_hint
        elig = list(range(1, d))
        pos_pairs: List[Tuple[int, int]] = []
        i = 0
        while i + 1 < len(elig):
            c1, c2 = elig[i], elig[i + 1]
            b, odd = even_cmp_safe(idx(1, c1), idx(1, c2))
            if odd:
                fault_healed = True
                fault_hint = f"row1_pair_{c1}_{c2}_odd"
                b1, o1 = even_cmp_safe(idx(1, c1), idx(0, c1))
                assert not o1
                if (b1 ^ C_true) == 1:
                    return c1
                b2, o2 = even_cmp_safe(idx(1, c2), idx(0, c2))
                assert not o2
                if (b2 ^ C_true) == 1:
                    return c2
            elif (b ^ C_true ^ s_rel[c1] ^ s_rel[c2]) == 1:
                pos_pairs.append((c1, c2))
            i += 2
        rem_single = elig[i] if i < len(elig) else -1

        if fault_healed:
            if pos_pairs:
                c1, c2 = pos_pairs[0]
                b1, o1 = even_cmp_safe(idx(1, c1), idx(0, c1))
                assert not o1
                return c1 if (b1 ^ C_true) == 1 else c2
            if rem_single >= 0:
                bs, os_ = even_cmp_safe(idx(1, rem_single), idx(0, rem_single))
                assert not os_
                return rem_single if (bs ^ C_true) == 1 else 0
            return 0

        if len(pos_pairs) >= 2:
            fault_healed = True
            fault_hint = "row1_double_pos_pair"
            for c1, c2 in pos_pairs:
                for cc in (c1, c2):
                    bc, oc = even_cmp_safe(idx(1, cc), idx(0, cc))
                    if not oc and (bc ^ C_true) == 1:
                        return cc
            return 0

        if len(pos_pairs) == 1:
            c1, c2 = pos_pairs[0]
            b1, o1 = even_cmp_safe(idx(1, c1), idx(0, c1))
            b2, o2 = even_cmp_safe(idx(1, c2), idx(0, c2))
            v1 = (not o1) and ((b1 ^ C_true) == 1)
            v2 = (not o2) and ((b2 ^ C_true) == 1)
            if v1 and not v2 and not o2:
                return c1
            if v2 and not v1 and not o1:
                return c2
            if o1 or o2 or (v1 and v2):
                fault_healed = True
                fault_hint = "row1_solitary_fault"
                other = next(c for c in range(1, d) if c not in (c1, c2))
                bo, oo = even_cmp_safe(idx(1, c1), idx(1, other))
                assert not oo
                return c1 if (bo ^ C_true ^ s_rel[c1] ^ s_rel[other]) == 1 else c2
            fault_healed = True
            fault_hint = "row1_pair_vs_solitary_conflict"
            other = next(c for c in range(1, d) if c not in (c1, c2))
            bo1, oo1 = even_cmp_safe(idx(1, c1), idx(1, other))
            assert not oo1
            if (bo1 ^ C_true ^ s_rel[c1] ^ s_rel[other]) == 1:
                # Could be c1 or other; verify c1 directly (guaranteed clean!)
                bc1, oc1 = even_cmp_safe(idx(1, c1), idx(0, c1))
                assert not oc1
                if (bc1 ^ C_true) == 1:
                    return c1
                return other
            bc2, oc2 = even_cmp_safe(idx(1, c2), idx(0, c2))
            assert not oc2
            if (bc2 ^ C_true) == 1:
                return c2
            if rem_single >= 0:
                bs, os_ = even_cmp_safe(idx(1, rem_single), idx(0, rem_single))
                assert not os_
                return rem_single if (bs ^ C_true) == 1 else 0
            return 0

        if rem_single >= 0:
            bs, os_ = even_cmp_safe(idx(1, rem_single), idx(0, rem_single))
            if (not os_) and (bs ^ C_true) == 1:
                other = 1 if rem_single != 1 else 2
                bt, ot = even_cmp_safe(idx(1, rem_single), idx(1, other))
                if (not ot) and (bt ^ C_true ^ s_rel[rem_single] ^ s_rel[other]) == 1:
                    return rem_single
                fault_healed = True
                fault_hint = "row1_rem_check_fault"
                # One of bs or bt had the fault! Query a 3rd distinct edge (guaranteed clean now!)
                other2 = next(c for c in range(1, d) if c != rem_single and c != other)
                bt2, ot2 = even_cmp_safe(idx(1, rem_single), idx(1, other2))
                assert not ot2
                if (bt2 ^ C_true ^ s_rel[rem_single] ^ s_rel[other2]) == 1:
                    return rem_single
                # Otherwise bs was the false positive -> fall through (cleanly check remaining!)
                return 0
            elif os_:
                fault_healed = True
                fault_hint = "row1_rem_odd"
                other = 1 if rem_single != 1 else 2
                bt, ot = even_cmp_safe(idx(1, rem_single), idx(1, other))
                assert not ot
                if (bt ^ C_true ^ s_rel[rem_single] ^ s_rel[other]) == 1:
                    return rem_single
                return 0

        if not fault_healed:
            shifted = elig[1:] + elig[:1]
            k_i = 0
            while k_i + 1 < len(shifted):
                c1, c2 = shifted[k_i], shifted[k_i + 1]
                b, odd = even_cmp_safe(idx(1, c1), idx(1, c2))
                if odd:
                    fault_healed = True
                    fault_hint = "row1_shift_odd"
                    return 0
                if (b ^ C_true ^ s_rel[c1] ^ s_rel[c2]) == 1:
                    fault_healed = True
                    fault_hint = "row1_hidden_pair_caught"
                    b1, o1 = even_cmp_safe(idx(1, c1), idx(0, c1))
                    assert not o1
                    if (b1 ^ C_true) == 1:
                        return c1
                    b2, o2 = even_cmp_safe(idx(1, c2), idx(0, c2))
                    assert not o2
                    if (b2 ^ C_true) == 1:
                        return c2
                    return 0
                k_i += 2
            if k_i < len(shifted):
                c_end = shifted[k_i]
                be, oe = even_cmp_safe(idx(1, c_end), idx(0, c_end))
                if (not oe) and (be ^ C_true) == 1:
                    fault_healed = True
                    fault_hint = "row1_hidden_end_check"
                    other_e = next(c for c in range(1, d) if c != c_end)
                    bt_e, ot_e = even_cmp_safe(idx(1, c_end), idx(1, other_e))
                    assert not ot_e
                    if (bt_e ^ C_true ^ s_rel[c_end] ^ s_rel[other_e]) == 1:
                        return c_end
                    return 0
        return 0

    perm = [-1] * d
    p0 = solve_row1_safe()
    perm[0] = p0
    used_cols = {p0}

    # Stage 3: Fault-tolerant (h, c) lock
    alpha_base = s_rel[0] ^ (1 if p0 == 0 else 0)

    def bit_base_01(r: int, col: int) -> int:
        return s_rel[col] if r == 0 else (s_rel[col] ^ (1 if col == p0 else 0))

    t_site = next((idx(0, col) for col in range(d) if bit_base_01(0, col) != alpha_base), idx(1, p0))
    p_A_base = (alpha_base + 2 * (s_rel[0] ^ s_rel[1])) % 4
    other_r0 = [idx(0, c) for c in range(d) if idx(0, c) != t_site]
    r_triples = [(other_r0[0], t_site, other_r0[1]), (other_r0[0], t_site, other_r0[2]), (other_r0[1], t_site, other_r0[2])]

    def eval_probe_r(tri: Tuple[int, int, int]) -> Optional[int]:
        u_s, ts, v_s = tri
        p_rb = (bit_base_01(*divmod(ts, d)) + 2 * (bit_base_01(*divmod(u_s, d)) ^ bit_base_01(*divmod(v_s, d)))) % 4
        d_r0 = (p_rb - p_A_base) % 4
        y = raw_q(tri, (2, 1, 2))
        return (y * d_r0) % 4 if y in (1, 3) else None

    q1 = eval_probe_r(r_triples[0])
    if fault_healed:
        assert q1 in (1, 3)
        q_hc = q1
    else:
        q2 = eval_probe_r(r_triples[1])
        if q1 == q2 and q1 in (1, 3):
            q_hc = q1
        else:
            fault_healed = True
            fault_hint = "probe_R_fault"
            q3 = eval_probe_r(r_triples[2])
            assert q3 in (1, 3)
            q_hc = q3

    t_triples = [(idx(0, 0), idx(0, 1), idx(0, 2)), (idx(0, 0), idx(0, 1), idx(0, 3)), (idx(0, 0), idx(0, 2), idx(0, 3))]

    def eval_probe_t(tri: Tuple[int, int, int]) -> Optional[int]:
        a_s, b_s, e_s = tri
        p_tb = (bit_base_01(*divmod(a_s, d)) + bit_base_01(*divmod(b_s, d)) + 2 * bit_base_01(*divmod(e_s, d))) % 4
        d_t0 = (p_tb - p_A_base) % 4
        y = raw_q(tri, (1, 1, 2))
        if y == (q_hc * d_t0) % 4:
            return 0
        if y == (q_hc * (d_t0 + 1)) % 4:
            return 1
        return None

    c1 = eval_probe_t(t_triples[0])
    if fault_healed:
        assert c1 in (0, 1)
        c_comp = c1
    else:
        c2 = eval_probe_t(t_triples[1])
        if c1 == c2 and c1 in (0, 1):
            c_comp = c1
        else:
            fault_healed = True
            fault_hint = "probe_T_fault"
            c3 = eval_probe_t(t_triples[2])
            assert c3 in (0, 1)
            c_comp = c3

    h_est = (1 if q_hc == 1 else -1) * (1 if c_comp == 0 else -1)
    h_inv = 1 if h_est == 1 else 3
    signs = [s ^ c_comp for s in s_rel]
    p_A_true = ((signs[0] ^ (1 if p0 == 0 else 0)) + 2 * (signs[0] ^ signs[1])) % 4

    # Stage 4: Fault-tolerant 3-column quaternary matching for rows 2..d-1
    def solve_row_quaternary(r: int, rem_init: List[int], dummy_col: int) -> int:
        zeros = [c for c in rem_init if signs[c] == 0]
        ones = [c for c in rem_init if signs[c] == 1]
        found = -1
        while len(zeros) >= 1 and len(ones) >= 1 and (len(zeros) + len(ones)) >= 3 and found < 0:
            c0, c1 = zeros.pop(), ones.pop()
            c2 = zeros.pop() if len(zeros) >= len(ones) else ones.pop()
            v_none = (signs[c0] + signs[c1] + 2 * signs[c2]) % 4
            y = raw_q((idx(r, c0), idx(r, c1), idx(r, c2)), (1, 1, 2))
            dv = ((p_A_true + h_inv * y) % 4 - v_none) % 4
            if dv == 1:
                found = c0
            elif dv == 3:
                found = c1
            elif dv == 2:
                found = c2
        rem_left = zeros + ones
        while len(rem_left) >= 2 and found < 0:
            if len(rem_left) == 2:
                cA, cB = rem_left[0], rem_left[1]
                v_none = (signs[cA] + signs[dummy_col] + 2 * signs[dummy_col]) % 4
                y = raw_q((idx(r, cA), idx(r, dummy_col), idx(0, dummy_col)), (1, 1, 2))
                dv = ((p_A_true + h_inv * y) % 4 - v_none) % 4
                found = cA if dv == (1 if signs[cA] == 0 else 3) else cB
                break
            cA, cB = rem_left.pop(), rem_left.pop()
            v_none = (signs[cA] + signs[dummy_col] + 2 * signs[cB]) % 4
            y = raw_q((idx(r, cA), idx(r, dummy_col), idx(r, cB)), (1, 1, 2))
            dv = ((p_A_true + h_inv * y) % 4 - v_none) % 4
            if dv == (1 if signs[cA] == 0 else 3):
                found = cA
            elif dv == 2:
                found = cB
        return found if found >= 0 else (rem_left[0] if rem_left else -1)

    for r in range(2, d):
        rem = [c for c in range(d) if c not in used_cols]
        dummy = next(iter(used_cols))
        if len(rem) == 1:
            cand = rem[0]
        else:
            cand = solve_row_quaternary(r, rem, dummy)
            if cand < 0:
                fault_healed = True
                fault_hint = f"row{r}_empty_fault"
                cand = solve_row_quaternary(r, rem, dummy)
                assert cand >= 0
            elif not fault_healed:
                alt_known = next((c for c in used_cols if c != dummy), dummy)
                v_none = (2 * signs[alt_known] + signs[cand] + 2 * signs[alt_known]) % 4
                y = raw_q((idx(r, alt_known), idx(r, cand), idx(0, alt_known)), (2, 1, 2))
                dv = ((p_A_true + h_inv * y) % 4 - v_none) % 4
                if dv != (1 if signs[cand] == 0 else 3):
                    fault_healed = True
                    fault_hint = f"row{r}_fault"
                    other_known = next((c for c in range(d) if c != cand and c != alt_known), alt_known)
                    v_chk = (2 * signs[cand] + signs[other_known] + 2 * signs[cand]) % 4
                    y_chk = raw_q((idx(r, cand), idx(0, other_known), idx(0, cand)), (2, 1, 2))
                    if (((p_A_true + h_inv * y_chk) % 4 - v_chk) % 4) != 2:
                        cand = solve_row_quaternary(r, rem, dummy)
        perm[r - 1] = cand
        used_cols.add(cand)

    perm[d - 1] = next(c for c in range(d) if c not in used_cols)
    return {
        "perm": perm,
        "signs": signs,
        "h": h_est,
        "contacts": oracle.contacts_used,
        "delta_anchor_detected": delta_anchor,
        "fault_healed": fault_healed,
        "fault_hint": fault_hint,
    }


def run_part2_quintillion_scaling() -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    dims = [4, 6, 8, 12, 16, 32]
    scaling_rows = []
    qemu_b16_vectors = []
    rng = random.Random(36012026)

    for d in dims:
        n_worlds_log10 = math.log10(2.0) + d * math.log10(2.0) + math.lgamma(d + 1) / math.log(10.0)
        info_lb = 1 + math.ceil((d + 1 + math.lgamma(d + 1) / math.log(2.0)) / 2.0)

        n_clean = 24 if d <= 16 else 10
        clean_ok = 0
        clean_contacts = []
        t0 = time.perf_counter()
        for _ in range(n_clean):
            perm = list(range(d))
            rng.shuffle(perm)
            signs = [rng.randint(0, 1) for _ in range(d)]
            h = rng.choice((-1, 1))
            orc = AnonymousPhaseOracleBd(d, perm, signs, h)
            p_est, s_est, h_est = solve_bd_zero_table_clean(orc)
            if p_est == perm and s_est == signs and h_est == h:
                clean_ok += 1
            clean_contacts.append(orc.contacts_used)
        clean_ms = (time.perf_counter() - t0) * 1000.0 / n_clean

        sc_clean_ok = sc_anchor_ok = sc_anchor_total = sc_nonanchor_ok = sc_nonanchor_total = 0
        sc_contacts_clean = []
        sc_contacts_fault = []
        t1 = time.perf_counter()
        n_sc = 12 if d <= 16 else 6
        for ti in range(n_sc):
            perm = list(range(d))
            rng.shuffle(perm)
            signs = [rng.randint(0, 1) for _ in range(d)]
            h = rng.choice((-1, 1))

            orc0 = AnonymousPhaseOracleBd(d, perm, signs, h)
            res0 = solve_bd_zero_table_self_correcting(orc0)
            if res0["perm"] == perm and res0["signs"] == signs and res0["h"] == h:
                sc_clean_ok += 1
            sc_contacts_clean.append(res0["contacts"])
            base_len = res0["contacts"]

            for add in (1, 2, 3):
                sc_anchor_total += 1
                orc_a = AnonymousPhaseOracleBd(d, perm, signs, h, faults={0: add})
                res_a = solve_bd_zero_table_self_correcting(orc_a)
                if res_a["perm"] == perm and res_a["signs"] == signs and res_a["h"] == h:
                    sc_anchor_ok += 1
                sc_contacts_fault.append(res_a["contacts"])

            sample_ks = sorted(set([1, 2, min(10, base_len - 1), base_len // 3, base_len // 2,
                                    (2 * base_len) // 3, base_len - 2, base_len - 1]))
            for k_bad in sample_ks:
                add = rng.choice((1, 2, 3))
                sc_nonanchor_total += 1
                orc_f = AnonymousPhaseOracleBd(d, perm, signs, h, faults={k_bad: add})
                res_f = solve_bd_zero_table_self_correcting(orc_f)
                if res_f["perm"] == perm and res_f["signs"] == signs and res_f["h"] == h:
                    sc_nonanchor_ok += 1
                sc_contacts_fault.append(res_f["contacts"])

            if d == 16 and len(qemu_b16_vectors) < 16:
                if len(qemu_b16_vectors) % 4 == 0:
                    f_idx, f_add = -1, 0
                elif len(qemu_b16_vectors) % 4 == 1:
                    f_idx, f_add = 0, (1 + (ti % 3))
                elif len(qemu_b16_vectors) % 4 == 2:
                    f_idx, f_add = 1 + (ti % 8), 2
                else:
                    f_idx, f_add = min(base_len - 2, 25 + ti * 3), 1 + (ti % 3)
                qemu_b16_vectors.append({"d": 16, "perm": perm, "signs": signs, "h": h, "fault_idx": f_idx, "fault_add": f_add})
                if len(qemu_b16_vectors) < 16 and ti < 4:
                    qemu_b16_vectors.append({"d": 16, "perm": perm, "signs": signs, "h": -h, "fault_idx": 0, "fault_add": 2})

        sc_ms = (time.perf_counter() - t1) * 1000.0 / max(1, (n_sc + sc_anchor_total + sc_nonanchor_total))
        assert clean_ok == n_clean
        assert sc_clean_ok == n_sc
        assert sc_anchor_ok == sc_anchor_total
        assert sc_nonanchor_ok == sc_nonanchor_total

        scaling_rows.append({
            "d": d,
            "world_count_exact_str": str(2 * (1 << d) * math.factorial(d)),
            "log10_worlds": round(n_worlds_log10, 2),
            "info_lower_bound_contacts": info_lb,
            "clean_ok": f"{clean_ok}/{n_clean}",
            "clean_contacts_avg": round(sum(clean_contacts) / len(clean_contacts), 2),
            "clean_contacts_max": max(clean_contacts),
            "clean_ratio_to_lb": round((sum(clean_contacts) / len(clean_contacts)) / info_lb, 2),
            "clean_ms_per_solve": round(clean_ms, 3),
            "sc_clean_ok": f"{sc_clean_ok}/{n_sc}",
            "sc_anchor_k0_ok": f"{sc_anchor_ok}/{sc_anchor_total}",
            "sc_non_anchor_ok": f"{sc_nonanchor_ok}/{sc_nonanchor_total}",
            "sc_contacts_clean_avg": round(sum(sc_contacts_clean) / len(sc_contacts_clean), 2),
            "sc_contacts_fault_max": max(sc_contacts_fault),
            "sc_ms_per_solve": round(sc_ms, 3),
            "ram_state_bytes": d * 8 + 64,
        })

    for vec in qemu_b16_vectors:
        faults = {} if vec["fault_idx"] < 0 else {vec["fault_idx"]: vec["fault_add"]}
        orc = AnonymousPhaseOracleBd(16, vec["perm"], vec["signs"], vec["h"], faults=faults)
        res = solve_bd_zero_table_self_correcting(orc)
        assert res["perm"] == vec["perm"] and res["signs"] == vec["signs"] and res["h"] == vec["h"]
        vec["expected_contacts"] = res["contacts"]
        vec["expected_delta_anchor"] = res["delta_anchor_detected"]

    return {"scaling": scaling_rows}, qemu_b16_vectors


def run_part3_kill_controls() -> Dict[str, Any]:
    W_b4 = load_b4_presentations()[0][1]
    mask16 = (1 << 16) - 1
    rng = random.Random(360199)
    sample_triples = [tuple(rng.sample(range(16), 3)) for _ in range(32)]
    nk1_collisions = 0
    for w in W_b4:
        w_comp = w ^ mask16
        v0_a = sum(g * ((w >> s) & 1) for s, g in zip(sample_triples[0], (1, 1, 2)))
        v0_b = sum(g * ((w_comp >> s) & 1) for s, g in zip(sample_triples[0], (1, 1, 2)))
        t_a = [((sum(g * ((w >> s) & 1) for s, g in zip(tri, (1, 1, 2))) - v0_a) * 1) % 4 for tri in sample_triples[1:]]
        t_b = [((sum(g * ((w_comp >> s) & 1) for s, g in zip(tri, (1, 1, 2))) - v0_b) * (-1)) % 4 for tri in sample_triples[1:]]
        if t_a == t_b:
            nk1_collisions += 1

    nk2_unprotected_fail = 0
    nk2_protected_ok = 0
    for _ in range(20):
        perm = list(range(16))
        rng.shuffle(perm)
        signs = [rng.randint(0, 1) for _ in range(16)]
        h = rng.choice((-1, 1))
        orc_bad = AnonymousPhaseOracleBd(16, perm, signs, h, faults={0: 2})
        try:
            p_e, s_e, h_e = solve_bd_zero_table_clean(orc_bad)
            if not (p_e == perm and s_e == signs and h_e == h):
                nk2_unprotected_fail += 1
        except (AssertionError, IndexError, StopIteration, ValueError):
            nk2_unprotected_fail += 1
        orc_good = AnonymousPhaseOracleBd(16, perm, signs, h, faults={0: 2})
        res_g = solve_bd_zero_table_self_correcting(orc_good)
        if res_g["perm"] == perm and res_g["signs"] == signs and res_g["h"] == h:
            nk2_protected_ok += 1

    nk3_sparse_menu = {}
    for d in (4, 6, 8, 12):
        n_sites = d * d
        m_menu = 4 * n_sites
        n_tri = math.comb(n_sites, 3)
        req_triples = {(0, d, j) for j in range(2, d)}
        hits = 0
        trials = 40
        for _ in range(trials):
            seen = set()
            while len(seen) < m_menu:
                seen.add(tuple(sorted(rng.sample(range(n_sites), 3))))
            if all(tuple(sorted(rt)) in seen for rt in req_triples):
                hits += 1
        nk3_sparse_menu[f"d={d}"] = {
            "sites": n_sites,
            "menu_size": m_menu,
            "total_triples": n_tri,
            "single_triple_prob": round(m_menu / n_tri, 6),
            "all_req_present_rate": f"{hits}/{trials}",
        }

    nk4_ok = nk4_refused = nk4_corrupted = 0
    for _ in range(40):
        perm = list(range(8))
        rng.shuffle(perm)
        signs = [rng.randint(0, 1) for _ in range(8)]
        h = rng.choice((-1, 1))
        k1, k2 = sorted(rng.sample(range(0, 28), 2))
        orc2 = AnonymousPhaseOracleBd(8, perm, signs, h, faults={k1: rng.choice((1, 2, 3)), k2: rng.choice((1, 2, 3))})
        try:
            res2 = solve_bd_zero_table_self_correcting(orc2)
            if res2["perm"] == perm and res2["signs"] == signs and res2["h"] == h:
                nk4_ok += 1
            else:
                nk4_corrupted += 1
        except (AssertionError, IndexError, StopIteration, ValueError):
            nk4_refused += 1

    payload = [0x36A10000 + i * 17 for i in range(64)]
    nk5_normal = catalytic_tape_run(3601, payload, skip_uncompute=False)
    nk5_kill = catalytic_tape_run(3601, payload, skip_uncompute=True)
    assert nk5_normal["restored"] is True and nk5_kill["restored"] is False

    return {
        "NK1_const_gain4_alias_b4": f"{nk1_collisions}/384",
        "NK2_anchor_add2_b16_unprotected_fail": f"{nk2_unprotected_fail}/20",
        "NK2_anchor_add2_b16_protected_ok": f"{nk2_protected_ok}/20",
        "NK3_sparse_random_4d2_menu_honest_limit": nk3_sparse_menu,
        "NK4_2fault_overload_b8_honest": {
            "total": 40,
            "recovered": nk4_ok,
            "refused_fail_closed": nk4_refused,
            "silent_corrupted": nk4_corrupted,
        },
        "NK5_catalytic_tape": {
            "normal_restored": nk5_normal["restored"],
            "skip_uncompute_restored": nk5_kill["restored"],
            "sha_before": nk5_normal["sha_before"],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    part1 = run_part1_b4_faultproof()
    t1 = time.perf_counter()
    part2, qemu_b16_vectors = run_part2_quintillion_scaling()
    t2 = time.perf_counter()
    part3 = run_part3_kill_controls()
    t3 = time.perf_counter()

    summary = {
        "wave": "36A1",
        "delegate_receipt": "a36c7785ea973c23c47cf02956974e4a",
        "wall_seconds": {
            "part1_b4_faultproof": round(t1 - t0, 3),
            "part2_quintillion_bd": round(t2 - t1, 3),
            "part3_kill_controls": round(t3 - t2, 3),
            "total": round(t3 - t0, 3),
        },
        "part1_b4_legal_menu_faultproof": part1,
        "part2_quintillion_zero_table": part2,
        "part3_kill_controls": part3,
        "qemu_vectors": {"b16_self_correcting_cases": qemu_b16_vectors},
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")

    print("=== WAVE 36A1 COMPLETE ===")
    print(f"Wall time: {summary['wall_seconds']['total']}s")
    b6 = part1["base6_r64_totals"]
    a7 = part1["adaptive_7contact_leaf_hardened_totals"]
    a8 = part1["adaptive_8contact_leaf_hardened_totals"]
    print(f"Part 1A R64 Base 6-contact: cert={b6.get('certifiable',0)}/{b6.get('nominal',0)}, false_joint={b6.get('false_joint',0)}/{b6.get('perturbed',0)}, anchor_false={b6.get('anchor_false_joint',0)}/{b6.get('anchor_perturbed',0)}")
    print(f"Part 1A Adaptive +1 (7-contact): cert={a7.get('certifiable',0)}/{a7.get('nominal',0)}, false_joint={a7.get('false_joint',0)}/{a7.get('perturbed',0)}, anchor_false={a7.get('anchor_false_joint',0)}/{a7.get('anchor_perturbed',0)}")
    print(f"Part 1A Adaptive +2 (8-contact): cert={a8.get('certifiable',0)}/{a8.get('nominal',0)}, false_joint={a8.get('false_joint',0)}/{a8.get('perturbed',0)}, anchor_false={a8.get('anchor_false_joint',0)}/{a8.get('anchor_perturbed',0)}")
    d2s = part1["fixed_d2_stress64_totals"]
    d3e = part1["fixed_d3_exhaustive_totals"]
    print(f"Part 1B Fixed Legal D2 (certify): contacts={part1['fixed_d2_contacts_hist']}, cert={d2s['certifiable']}/9216, false_joint={d2s.get('false_joint',0)}, anchor_false={d2s.get('anchor_false_joint',0)}")
    print(f"Part 1B Fixed Legal D3 (1-fault SELF-CORRECT): contacts={part1['fixed_d3_contacts_hist']}, non_anchor={d3e['non_anchor_ok']}/{d3e['non_anchor_total']}, anchor={d3e['anchor_ok']}/{d3e['anchor_total']}, forgeries={d3e['non_anchor_silent_forgery']+d3e['anchor_silent_forgery']}")
    for row in part2["scaling"]:
        print(f"Part 2 B_{row['d']:2d} (10^{row['log10_worlds']:5.2f} worlds, LB={row['info_lower_bound_contacts']:2d}): "
              f"clean={row['clean_ok']} avg={row['clean_contacts_avg']} ({row['clean_ratio_to_lb']}x LB), "
              f"SC clean={row['sc_clean_ok']} anchor={row['sc_anchor_k0_ok']} non_anchor={row['sc_non_anchor_ok']} "
              f"avg_c={row['sc_contacts_clean_avg']} max_f={row['sc_contacts_fault_max']} ({row['sc_ms_per_solve']}ms)")
    print(f"Part 3 Kill Controls: NK1={part3['NK1_const_gain4_alias_b4']}, "
          f"NK2_unprot_fail={part3['NK2_anchor_add2_b16_unprotected_fail']}, "
          f"NK2_prot_ok={part3['NK2_anchor_add2_b16_protected_ok']}, "
          f"NK4_2fault={part3['NK4_2fault_overload_b8_honest']}, "
          f"NK5_restore={part3['NK5_catalytic_tape']['normal_restored']}/{part3['NK5_catalytic_tape']['skip_uncompute_restored']}")


if __name__ == "__main__":
    main()
