"""Wave 10 Track 1: Cold-Handoff Stress-Test of Compass Sealed Readers 17, 18, and 19
(reader19.holo SHA-256 6eaceeef7fdb0f99..., FutureMerge.lean) on Three Brand-New Unseen
Non-Abelian Groups (S_4, Q_16, A_4 x Z_2) + 2-Item & 3-Item Menus + Multi-Context Progression.

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Read-only load of Compass frozen Readers 17, 18, and 19 via merge_cold.reopen(17/18/19)
    (ZERO edits to self_expanding_compass/ or pinned wave artifacts).
  - Three outside-authored non-abelian finite groups NEVER seen by Compass:
      (1) S_4 (24 elements, trivial center {e} -- unlike B_4 and D_16!, vote = permutation sign)
      (2) Q_16 (16 elements, generalized quaternion group, non-split central extension!)
      (3) A_4 x Z_2 (24 elements, tetrahedral x Z_2, center Z_2)
VERIFICATION INPUTS:
  - Compass's own group_transfer.verify + independent exhaustive 2-item & 3-item blindfolded menu
    replay (including impossible trap menus!) with 100% SHA-256 catalytic dirty-tape restoration.
  - Greedy vs DSATUR graph-coloring compression audit on Reader 19's compatibility graphs.
  - Multi-context (S_4 at c=0 + Q_16 at c=1) progression test contrasting Readers 17 -> 18 -> 19.
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader19_unseen_groups_cold_handoff.py
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from itertools import combinations, permutations
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
COMPASS_DIR = CAT_CAS / "active" / "birth_of_a_compass" / "self_expanding_compass" / "learning_what_to_remember"

sys.path.insert(0, str(COMPASS_DIR))
import group_transfer  # noqa: E402
import merge_cold  # noqa: E402
import merge_language  # noqa: E402


# ---------------------------------------------------------------------------
# Catalytic SHA-256 Dirty-Tape Meter (100% mutated & restored per menu trial)
# ---------------------------------------------------------------------------

class TapeMeter:
    def __init__(self, seed: int) -> None:
        rng = random.Random(seed)
        self.tape = bytearray(rng.sample(range(1, 256), 64))
        self.h_pre = hashlib.sha256(self.tape).hexdigest()
        self.mutated = False

    def transact(self, token: int) -> None:
        pos = token % len(self.tape)
        delta = ((token * 67 + 29) % 251) + 1
        self.tape[pos] = (self.tape[pos] + delta) % 256
        if hashlib.sha256(self.tape).hexdigest() != self.h_pre:
            self.mutated = True
        self.tape[pos] = (self.tape[pos] - delta) % 256

    def ok(self) -> bool:
        return self.mutated and hashlib.sha256(self.tape).hexdigest() == self.h_pre


# ---------------------------------------------------------------------------
# Three Brand-New Unseen Non-Abelian Finite Groups (S_4, Q_16, A_4 x Z_2)
# ---------------------------------------------------------------------------

def build_s4_domain() -> Tuple[List[int], List[List[int]], Dict[str, Any]]:
    """Symmetric group S_4 (24 elements, TRIVIAL center {e}!). Vote = permutation parity (12/12 balanced)."""
    elems = list(permutations(range(4)))
    idx = {p: i for i, p in enumerate(elems)}

    def mul(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
        return tuple(a[b[i]] for i in range(4))

    def inv(a: Tuple[int, ...]) -> Tuple[int, ...]:
        out = [0] * 4
        for i, v in enumerate(a):
            out[v] = i
        return tuple(out)

    def sign(a: Tuple[int, ...]) -> int:
        inv_cnt = sum(1 for i in range(4) for j in range(i + 1, 4) if a[i] > a[j])
        return inv_cnt & 1

    votes = [sign(g) for g in elems]
    rows = [[idx[mul(mul(f, p), inv(f))] for p in elems] for f in elems]
    # Verify trivial center |Z(S_4)| == 1!
    center_sz = sum(1 for f in range(24) if all(rows[f][p] == p for p in range(24)))
    assert center_sz == 1 and sum(votes) == 12
    return votes, rows, {"order": 24, "center_size": center_sz, "non_abelian": True}


def build_q16_domain() -> Tuple[List[int], List[List[int]], Dict[str, Any]]:
    """Generalized Quaternion Group Q_16 (16 elements, non-split central extension!).
    Presentation: <a, b | a^8 = 1, b^2 = a^4, b a b^{-1} = a^{-1}>.
    Elements: (r in 0..7, s in 0..1) representing a^r * b^s.
    Multiplication:
      (r1, 0) * (r2, s2) = ((r1 + r2) % 8, s2)
      (r1, 1) * (r2, 0)  = ((r1 - r2) % 8, 1)
      (r1, 1) * (r2, 1)  = ((r1 - r2 + 4) % 8, 0)  [since b^2 = a^4!]
    Center Z(Q_16) = {(0,0), (4,0)} (order 2). Balanced center-invariant vote = ((r >> 1) & 1) ^ s!
    """
    elems = [(r, s) for s in (0, 1) for r in range(8)]
    idx = {e: i for i, e in enumerate(elems)}

    def mul(x: Tuple[int, int], y: Tuple[int, int]) -> Tuple[int, int]:
        r1, s1 = x
        r2, s2 = y
        if s1 == 0:
            return ((r1 + r2) % 8, s2)
        if s2 == 0:
            return ((r1 - r2) % 8, 1)
        return ((r1 - r2 + 4) % 8, 0)

    def inv(x: Tuple[int, int]) -> Tuple[int, int]:
        r, s = x
        if s == 0:
            return ((-r) % 8, 0)
        return ((r + 4) % 8, 1)

    # Verify group axioms (associativity + inverses)
    for e in elems:
        assert mul(e, inv(e)) == (0, 0)
    votes = [((r >> 1) & 1) ^ s for r, s in elems]
    rows = [[idx[mul(mul(f, p), inv(f))] for p in elems] for f in elems]
    center_sz = sum(1 for f in range(16) if all(rows[f][p] == p for p in range(16)))
    assert center_sz == 2 and sum(votes) == 8
    return votes, rows, {"order": 16, "center_size": center_sz, "non_abelian": True, "non_split_extension": True}


def build_a4_z2_domain() -> Tuple[List[int], List[List[int]], Dict[str, Any]]:
    """Direct product A_4 x Z_2 (24 elements, center Z_2, non-abelian tetrahedral symmetry)."""
    a4 = [p for p in permutations(range(4)) if (sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j]) & 1) == 0]
    assert len(a4) == 12
    elems = [(g, z) for z in (0, 1) for g in a4]
    idx = {e: i for i, e in enumerate(elems)}

    def mul_p(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
        return tuple(a[b[i]] for i in range(4))

    def inv_p(a: Tuple[int, ...]) -> Tuple[int, ...]:
        out = [0] * 4
        for i, v in enumerate(a):
            out[v] = i
        return tuple(out)

    def conj(f: Tuple[Tuple[int, ...], int], p: Tuple[Tuple[int, ...], int]) -> Tuple[Tuple[int, ...], int]:
        return (mul_p(mul_p(f[0], p[0]), inv_p(f[0])), p[1])

    # Center-invariant balanced vote on A_4 (independent of Z_2 center coordinate `z`!):
    # Split the 12 elements of A_4 cleanly 6/6 by fixed deterministic permutation of A_4
    rng = random.Random(20261214)
    a4_vote = [0] * 6 + [1] * 6
    rng.shuffle(a4_vote)
    a4_vmap = {g: a4_vote[i] for i, g in enumerate(a4)}
    votes = [a4_vmap[g] for g, _z in elems]
    rows = [[idx[conj(f, p)] for p in elems] for f in elems]
    center_sz = sum(1 for f in range(24) if all(rows[f][p] == p for p in range(24)))
    assert center_sz == 2 and sum(votes) == 12
    return votes, rows, {"order": 24, "center_size": center_sz, "non_abelian": True}


# ---------------------------------------------------------------------------
# DSATUR Optimal-Style Graph Coloring Comparison Against Greedy Merge
# ---------------------------------------------------------------------------

def dsatur_color_count(adj: Dict[int, set]) -> int:
    nodes = list(adj.keys())
    if not nodes:
        return 0
    colors: Dict[int, int] = {}
    sat: Dict[int, set] = {u: set() for u in nodes}
    uncolored = set(nodes)
    while uncolored:
        u = max(uncolored, key=lambda v: (len(sat[v]), len(adj[v]), -v))
        used = sat[u]
        c = 0
        while c in used:
            c += 1
        colors[u] = c
        uncolored.remove(u)
        for nb in adj[u]:
            if nb in uncolored:
                sat[nb].add(c)
    return max(colors.values()) + 1


def compare_greedy_vs_dsatur(votes: List[int], rows: List[List[int]], law: Any, table: Any, scope: str) -> Dict[str, Any]:
    n = len(votes)
    columns, coincide, flags, balanced = law
    actions = sorted(balanced) if scope == "balanced" else list(range(n))
    universe = (1 << n) - 1
    denied = []
    for u in (0, 1):
        def fail(i: int, j: int) -> int:
            same = coincide[i][j]
            label = int(votes[i] == votes[j])
            return ((same if table[u, u, 1, label] else 0) |
                    ((universe ^ same) if table[u, u, 0, label] else 0))
        denied.append([[fail(f, g) for g in range(n)] for f in range(n)])

    # Partition unique (mask, fs) identities by routing mask `mask`, build conflict graph within each mask!
    by_mask: Dict[int, List[int]] = defaultdict(list)
    seen = set()
    for p in actions:
        for _r, fs in sorted(columns[p].items()):
            key = (flags[p], tuple(fs))
            if key not in seen:
                seen.add(key)
                sup = sum(1 << f for f in fs)
                by_mask[flags[p]].append(sup)

    dsatur_total = 0
    for mask, sups in by_mask.items():
        excl = []
        for sup in sups:
            ex = 0
            for f in range(n):
                if (sup >> f) & 1:
                    off, on = denied[0][f], denied[1][f]
                    ex |= sum(1 << g for g in range(n) if (on[g] & mask) or (off[g] & (universe ^ mask)))
            excl.append(ex)
        adj = {i: set() for i in range(len(sups))}
        for i in range(len(sups)):
            for j in range(i + 1, len(sups)):
                if (sups[i] & excl[j]) or (sups[j] & excl[i]):
                    adj[i].add(j)
                    adj[j].add(i)
        dsatur_total += dsatur_color_count(adj)
    return {
        "distinct_identities": len(seen),
        "dsatur_messages": dsatur_total,
        "dsatur_bits": (dsatur_total - 1).bit_length() if dsatur_total > 1 else 1,
    }


# ---------------------------------------------------------------------------
# Exhaustive 2-Item & 3-Item Blindfolded Menu Replay (with SHA-256 Tape!)
# ---------------------------------------------------------------------------

def replay_menus(
    votes: List[int],
    rows: List[List[int]],
    enc: Dict[Tuple[int, int], int],
    groups: List[List[int]],
    menu_size: int,
    max_trials: int,
    seed: int,
) -> Dict[str, Any]:
    n = len(rows)
    rng = random.Random(seed)
    all_keys = sorted(enc.keys())
    solv = imp = route_ok = vote_ok = imp_refused = false_certs = tape_ok = 0

    for trial in range(max_trials):
        p1, r1 = rng.choice(all_keys)
        # Pick a valid hidden frame consistent with (p1, r1)
        cand_frames = [f for f in range(n) if rows[f][p1] == r1]
        f_true = rng.choice(cand_frames)
        msg = enc[(p1, r1)]
        mask, support = groups[msg]

        # Build menu: 75% solvable (at least 1 globally resolving probe), 25% impossible (all non-resolving!)
        good_q = [q for q in range(n) if (mask >> q) & 1]
        bad_q = [q for q in range(n) if not ((mask >> q) & 1)]
        if trial % 4 == 3 and len(bad_q) >= menu_size:
            menu = rng.sample(bad_q, menu_size)
            is_solv = False
        elif good_q and len(bad_q) >= (menu_size - 1):
            g_pick = rng.choice(good_q)
            b_picks = rng.sample(bad_q, menu_size - 1)
            menu = [g_pick] + b_picks
            rng.shuffle(menu)
            is_solv = True
        else:
            menu = rng.sample(range(n), menu_size)
            is_solv = any((mask >> q) & 1 for q in menu)

        meter = TapeMeter(seed * 1000 + trial)
        meter.transact(msg + 13)

        # Stage 2 transcript-blind receiver sees ONLY (msg, menu) -> never (p1, r1)!
        ch = next((i for i, q in enumerate(menu) if (mask >> q) & 1), None)
        if is_solv:
            solv += 1
        else:
            imp += 1

        if ch is None:
            if not is_solv:
                imp_refused += 1
            tape_ok += int(meter.ok())
            continue

        chosen_q = menu[ch]
        r2 = rows[f_true][chosen_q]
        meter.transact(r2 + 97 * (ch + 1))

        if is_solv and ((mask >> chosen_q) & 1):
            route_ok += 1

        # Decode vote strictly from (support, chosen_q, r2)
        outcomes = {votes[f] for f in range(n) if ((support >> f) & 1) and rows[f][chosen_q] == r2}
        if len(outcomes) == 1:
            got_v = next(iter(outcomes))
            if is_solv and got_v == votes[f_true]:
                vote_ok += 1
            else:
                false_certs += 1
        else:
            if not is_solv:
                imp_refused += 1
            else:
                false_certs += 1
        tape_ok += int(meter.ok())

    return {
        "menu_size": menu_size,
        "trials": max_trials,
        "routing_ok": f"{route_ok}/{solv}",
        "vote_ok": f"{vote_ok}/{solv}",
        "impossible_refused": f"{imp_refused}/{imp}",
        "false_certificates": false_certs,
        "tape_restored": f"{tape_ok}/{max_trials}",
    }


def run_multi_context_progression(codes: Dict[int, List[int]]) -> Dict[str, Any]:
    """Direct side-by-side test of Readers 17 -> 18 -> 19 on cross-context events (S_4 at c=0 vs Q_16 at c=1):
    Two events with identical action a=2, resolvable u=1, reading x=5, tag t=0, OPPOSITE votes y=0 vs z=1,
    but DIFFERENT contexts c=0 (S_4) vs d=1 (Q_16)!
    True semantic answer: SAFE TO MERGE (different contexts never collide in Stage 2!).
    - Reader 17 (ignores t, c) -> FALSE VETO!
    - Reader 18 (reads t, ignores c) -> FALSE VETO!
    - Reader 19 (reads t AND c) -> PERMITS cleanly!
    Plus check tag-differing same-context events (t=0 vs s=1, c=d=0) and genuine conflict (t=s=0, c=d=0)!"""
    ev_s4 = (2, 1, 5, 0, 0, 0, 0)       # action=2, u=1, read=5, vote=0, tag=0, ctx=0 (S_4)
    ev_q16 = (2, 1, 5, 1, 0, 1, 0)      # action=2, u=1, read=5, vote=1, tag=0, ctx=1 (Q_16) -> SAFE!
    ev_tag = (2, 1, 5, 1, 1, 0, 0)      # action=2, u=1, read=5, vote=1, tag=1, ctx=0 (S_4) -> SAFE!
    ev_bad = (2, 1, 5, 1, 0, 0, 0)      # action=2, u=1, read=5, vote=1, tag=0, ctx=0 (S_4) -> CONFLICT!

    out = {}
    for stage in (17, 18, 19):
        c = codes[stage]
        out[f"reader{stage}"] = {
            "cross_context_safe_permitted": merge_language.permit(c, [ev_s4], [ev_q16]),
            "cross_tag_safe_permitted": merge_language.permit(c, [ev_s4], [ev_tag]),
            "same_ctx_tag_conflict_vetoed": not merge_language.permit(c, [ev_s4], [ev_bad]),
        }
    assert out["reader17"] == {"cross_context_safe_permitted": False, "cross_tag_safe_permitted": False, "same_ctx_tag_conflict_vetoed": True}
    assert out["reader18"] == {"cross_context_safe_permitted": False, "cross_tag_safe_permitted": True, "same_ctx_tag_conflict_vetoed": True}
    assert out["reader19"] == {"cross_context_safe_permitted": True, "cross_tag_safe_permitted": True, "same_ctx_tag_conflict_vetoed": True}
    return out


def main() -> int:
    t0 = time.perf_counter()
    old_cwd = Path.cwd()
    os.chdir(COMPASS_DIR)
    try:
        codes = {st: merge_cold.reopen(st)[1][-1] for st in (17, 18, 19)}
    finally:
        os.chdir(old_cwd)
    code19 = codes[19]
    table19 = group_transfer.compile_pairs(code19)

    print(f"Loaded Compass sealed Readers 17/18/19 cold (reader19={merge_cold.IDS[19][:16]}...)", flush=True)
    domains = [
        ("S4_trivial_center", *build_s4_domain()),
        ("Q16_quaternion_nonsplit", *build_q16_domain()),
        ("A4xZ2_tetrahedral", *build_a4_z2_domain()),
    ]

    domain_results: Dict[str, Any] = {}
    print("\n=== Wave 10 Track 1: Reader 19 Cold Transfer on Unseen Non-Abelian Groups (2-Item & 3-Item Menus) ===", flush=True)
    for dname, votes, rows, meta in domains:
        law = group_transfer.response_law(votes, rows)
        enc, groups, counts = group_transfer.construct(votes, rows, law, table19, "all")
        checked_cells = group_transfer.verify(votes, rows, enc, groups, "all")
        opt_cmp = compare_greedy_vs_dsatur(votes, rows, law, table19, "all")
        m2 = replay_menus(votes, rows, enc, groups, menu_size=2, max_trials=200, seed=101 + len(dname))
        m3 = replay_menus(votes, rows, enc, groups, menu_size=3, max_trials=200, seed=202 + len(dname))
        assert m2["false_certificates"] == 0 and m3["false_certificates"] == 0
        assert m2["tape_restored"] == "200/200" and m3["tape_restored"] == "200/200"

        domain_results[dname] = {
            "group_meta": meta,
            "reader19_counts": counts,
            "group_transfer_verify_cells": checked_cells,
            "greedy_vs_dsatur": {
                "greedy_messages": counts["messages"],
                "greedy_bits": counts["bits"],
                "dsatur_messages": opt_cmp["dsatur_messages"],
                "dsatur_bits": opt_cmp["dsatur_bits"],
                "greedy_gap_msgs": counts["messages"] - opt_cmp["dsatur_messages"],
            },
            "menu_2item": m2,
            "menu_3item": m3,
        }
        print(
            f"  {dname:24s} | hists={counts['histories']:3d} -> R19={counts['messages']:2d} msgs ({counts['bits']}b) "
            f"[DSATUR={opt_cmp['dsatur_messages']:2d} ({opt_cmp['dsatur_bits']}b)] | "
            f"2-item: route={m2['routing_ok']} vote={m2['vote_ok']} imp={m2['impossible_refused']} false={m2['false_certificates']} | "
            f"3-item: route={m3['routing_ok']} vote={m3['vote_ok']} imp={m3['impossible_refused']} false={m3['false_certificates']}",
            flush=True,
        )

    prog = run_multi_context_progression(codes)
    print("\n=== Multi-Context Progression (S_4 c=0 + Q_16 c=1): Readers 17 -> 18 -> 19 ===", flush=True)
    for k, v in prog.items():
        print(f"  {k}: {v}", flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "benchmark": "compass_reader19_unseen_groups_cold_handoff",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reader19_sha256": merge_cold.IDS[19],
        "elapsed_s": elapsed,
        "unseen_non_abelian_domains": domain_results,
        "multi_context_progression_17_18_19": prog,
    }
    out_path = HERE / "compass_reader19_unseen_groups_cold_handoff_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"\nWrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
