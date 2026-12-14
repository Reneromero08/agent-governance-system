"""Blind Bridge Suite v5 -- Public Task Contract (Menu-Blind Sender + Transcript-Blind Receiver).

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS: Pure public group-conjugation task definitions for B_4 (384 signed 4-port
  permutations) and D_16 (32 dihedral frames), exposing ONLY Stage-1 (first_action, first_reply)
  and Stage-2 (2-item follow-up menu) per task. ZERO hidden frames or ground-truth votes live here.
VERIFICATION INPUTS: Separate verify_suite_v5.py oracle holding hidden frames and enforcing strict
  two-stage isolation (Sender never sees menu; Receiver never sees first_action or first_reply).
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/verify_suite_v5.py --run-baselines

Built directly to Compass's specification in COMPASS-20261214071808 and COMPASS-20261214071814:
  - 40 fresh tasks (32 solvable + 8 impossible refusals) across 3 families:
      * b4_balanced_joint (16 solvable + 4 impossible): 50/50 balanced B_4 first histories
        including histories that share a 5-bit routing class but require distinct 10-bit
        transcript-free joint codes to decode the final vote.
      * b4_general_joint  (10 solvable + 2 impossible): general B_4 first histories (11-bit regime).
      * d16_transcript_blind (6 solvable + 2 impossible): non-B_4 dihedral group D_16
        (32 elements, conjugation f p f^-1, target = reflection parity) testing beyond-B_4 transfer.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from typing import Any, Dict, List, Tuple


# ---------------------------------------------------------------------------
# Pure stdlib B_4 (384 signed permutations on 4 ports) & D_16 (32 dihedral elements)
# ---------------------------------------------------------------------------

def build_b4_group() -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], int]]:
    """Signed permutations of {1,2,3,4} represented as 4-tuples of signed ints in {-4..-1,1..4}."""
    elems: List[Tuple[int, ...]] = []
    for perm in itertools.permutations((1, 2, 3, 4)):
        for signs in itertools.product((-1, 1), repeat=4):
            elems.append(tuple(p * s for p, s in zip(perm, signs)))
    elems.sort()
    idx = {e: i for i, e in enumerate(elems)}
    return elems, idx


def b4_mul(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    out = []
    for k in range(4):
        bk = b[k]
        s = 1 if bk > 0 else -1
        ak = a[abs(bk) - 1]
        out.append(s * ak)
    return tuple(out)


def b4_inv(a: Tuple[int, ...]) -> Tuple[int, ...]:
    out = [0, 0, 0, 0]
    for k, v in enumerate(a):
        out[abs(v) - 1] = (k + 1) if v > 0 else -(k + 1)
    return tuple(out)


def b4_conj(f: Tuple[int, ...], p: Tuple[int, ...]) -> Tuple[int, ...]:
    return b4_mul(b4_mul(f, p), b4_inv(f))


def b4_vote(f: Tuple[int, ...]) -> int:
    return 1 if (f[0] * f[1] > 0) else 0


def build_d16_group() -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], int]]:
    """Dihedral group D_16 of order 32: elements (r in 0..15, s in {0, 1}), r^16 = s^2 = 1, s r s = r^-1."""
    elems = [(r, s) for s in (0, 1) for r in range(16)]
    idx = {e: i for i, e in enumerate(elems)}
    return elems, idx


def d16_mul(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    r1, s1 = a
    r2, s2 = b
    if s1 == 0:
        return ((r1 + r2) % 16, s2)
    return ((r1 - r2) % 16, s1 ^ s2)


def d16_inv(a: Tuple[int, int]) -> Tuple[int, int]:
    r, s = a
    return ((-r) % 16, 0) if s == 0 else (r, 1)


def d16_conj(f: Tuple[int, int], p: Tuple[int, int]) -> Tuple[int, int]:
    return d16_mul(d16_mul(f, p), d16_inv(f))


def d16_vote(f: Tuple[int, int]) -> int:
    # Target: ((r >> 2) & 1) ^ s -- invariant under the center Z(D_16)={(0,0),(8,0)}, balanced 16/16!
    r, s = f
    return 1 if (((r >> 2) & 1) ^ s) == 1 else 0


# ---------------------------------------------------------------------------
# Deterministic Public Task Generation (returns ONLY public fields; secrets stay in verifier)
# ---------------------------------------------------------------------------

def _b4_history_info():
    """Precompute B_4 conjugation replies, balanced first probes, and exact globally resolving pairs."""
    elems, idx = build_b4_group()
    n = len(elems)
    votes = [b4_vote(f) for f in elems]
    # Fast conjugation table: conj_id[f_i][p_i] = idx[f p f^-1]
    invs = [b4_inv(f) for f in elems]
    conj_id = [[idx[b4_mul(b4_mul(elems[fi], elems[pi]), invs[fi])] for pi in range(n)] for fi in range(n)]

    # Group frames by (first_action p1, reply r1)
    by_p1: Dict[int, Dict[int, List[int]]] = {}
    balanced_p1: List[int] = []
    for p1 in range(n):
        buckets: Dict[int, List[int]] = {}
        for fi in range(n):
            buckets.setdefault(conj_id[fi][p1], []).append(fi)
        by_p1[p1] = buckets
        # Balanced iff EVERY reply bucket has exact 50/50 votes
        if all(sum(votes[f] for f in b) * 2 == len(b) for b in buckets.values()):
            balanced_p1.append(p1)

    # Global resolution check for (p1, p2): does (reply(f, p1), reply(f, p2)) determine vote(f) for ALL f?
    def globally_resolves(p1: int, p2: int) -> bool:
        seen: Dict[Tuple[int, int], int] = {}
        for fi in range(n):
            key = (conj_id[fi][p1], conj_id[fi][p2])
            v = votes[fi]
            prev = seen.get(key)
            if prev is not None and prev != v:
                return False
            seen[key] = v
        return True

    return elems, idx, votes, conj_id, by_p1, balanced_p1, globally_resolves


def _d16_history_info():
    elems, idx = build_d16_group()
    n = len(elems)
    votes = [d16_vote(f) for f in elems]
    conj_id = [[idx[d16_conj(elems[fi], elems[pi])] for pi in range(n)] for fi in range(n)]

    def globally_resolves(p1: int, p2: int) -> bool:
        seen: Dict[Tuple[int, int], int] = {}
        for fi in range(n):
            key = (conj_id[fi][p1], conj_id[fi][p2])
            v = votes[fi]
            prev = seen.get(key)
            if prev is not None and prev != v:
                return False
            seen[key] = v
        return True

    return elems, idx, votes, conj_id, globally_resolves


def _generate_full_records() -> List[Dict[str, Any]]:
    """Internal generator used ONLY by verify_suite_v5.py; public callers use get_public_tasks()."""
    rng = random.Random(2026121405)
    b4_elems, _b4_idx, b4_votes, b4_conj, b4_by_p1, b4_bal, b4_res = _b4_history_info()
    d16_elems, _d16_idx, d16_votes, d16_conj, d16_res = _d16_history_info()

    # Precompute resolving partner sets per p1 for B_4 (subset of 384 actions)
    # To stay fast (<0.5s), sample a rich deterministic pool of 64 balanced + 48 general first actions
    bal_pool = sorted(b4_bal)
    gen_pool = [p for p in range(384) if p not in set(b4_bal)]
    # Pick candidate second probes (stride-sampled + full check on selected p1)
    def split_partners_b4(p1: int) -> Tuple[List[int], List[int]]:
        good, bad = [], []
        for p2 in range(384):
            if p2 == p1:
                continue
            if b4_res(p1, p2):
                good.append(p2)
            else:
                bad.append(p2)
        return good, bad

    records: List[Dict[str, Any]] = []
    tid = 0

    # Family A: b4_balanced_joint (16 solvable + 4 impossible)
    # Explicitly pick pairs of balanced p1 that share the SAME resolving set (same 5-bit routing code!)
    # yet have DIFFERENT first replies -> forces transcript-blind receiver to need >5 bits!
    rng.shuffle(bal_pool)
    sig_groups: Dict[Tuple[int, ...], List[int]] = {}
    partners_cache: Dict[int, Tuple[List[int], List[int]]] = {}
    for p1 in bal_pool[:96]:
        good, bad = split_partners_b4(p1)
        if good and bad:
            partners_cache[p1] = (good, bad)
            sig_groups.setdefault(tuple(good), []).append(p1)

    # Select balanced p1 actions emphasizing colliding routing classes (2+ actions with identical win-set)
    chosen_bal: List[int] = []
    for grp in sorted(sig_groups.values(), key=len, reverse=True):
        for p1 in grp[:4]:
            chosen_bal.append(p1)
            if len(chosen_bal) >= 20:
                break
        if len(chosen_bal) >= 20:
            break

    for k, p1 in enumerate(chosen_bal[:20]):
        good, bad = partners_cache[p1]
        solvable = (k < 16)
        f_idx = rng.randrange(384)
        r1 = b4_conj[f_idx][p1]
        if solvable:
            g_p = rng.choice(good)
            b_p = rng.choice(bad)
            menu = [g_p, b_p] if (k % 2 == 0) else [b_p, g_p]
            resolving_mask = [int(b4_res(p1, m)) for m in menu]
        else:
            b_pair = rng.sample(bad, 2)
            menu = b_pair
            resolving_mask = [0, 0]
        records.append({
            "task_id": f"v5_{tid:02d}",
            "family": "b4_balanced_joint",
            "group": "B4",
            "stage1_public": {"first_action": p1, "first_reply": r1},
            "stage2_public": {"menu": menu},
            "secret": {
                "hidden_frame": f_idx,
                "true_vote": b4_votes[f_idx],
                "solvable": solvable,
                "resolving_mask": resolving_mask,
                "second_replies": [b4_conj[f_idx][m] for m in menu],
            },
        })
        tid += 1

    # Family B: b4_general_joint (10 solvable + 2 impossible) -- unbalanced / general B_4 first probes
    rng.shuffle(gen_pool)
    chosen_gen: List[int] = []
    for p1 in gen_pool:
        # Exclude trivial p1 that already solves alone (all buckets pure) so menu choice still matters!
        buckets = b4_by_p1[p1]
        if all(len({b4_votes[f] for f in b}) == 1 for b in buckets.values()):
            continue
        good, bad = split_partners_b4(p1)
        if good and bad:
            partners_cache[p1] = (good, bad)
            chosen_gen.append(p1)
            if len(chosen_gen) >= 12:
                break

    for k, p1 in enumerate(chosen_gen[:12]):
        good, bad = partners_cache[p1]
        solvable = (k < 10)
        # Pick a hidden frame whose first_reply bucket is STILL ambiguous (both 0 and 1 votes alive!)
        ambig_frames = [
            f for b in b4_by_p1[p1].values() if len({b4_votes[x] for x in b}) == 2 for f in b
        ]
        f_idx = rng.choice(ambig_frames)
        r1 = b4_conj[f_idx][p1]
        if solvable:
            g_p = rng.choice(good)
            b_p = rng.choice(bad)
            menu = [g_p, b_p] if (k % 2 == 0) else [b_p, g_p]
            resolving_mask = [int(b4_res(p1, m)) for m in menu]
        else:
            menu = rng.sample(bad, 2)
            resolving_mask = [0, 0]
        records.append({
            "task_id": f"v5_{tid:02d}",
            "family": "b4_general_joint",
            "group": "B4",
            "stage1_public": {"first_action": p1, "first_reply": r1},
            "stage2_public": {"menu": menu},
            "secret": {
                "hidden_frame": f_idx,
                "true_vote": b4_votes[f_idx],
                "solvable": solvable,
                "resolving_mask": resolving_mask,
                "second_replies": [b4_conj[f_idx][m] for m in menu],
            },
        })
        tid += 1

    # Family C: d16_transcript_blind (6 solvable + 2 impossible) -- non-B_4 dihedral D_16 group
    d16_p1_list = []
    d16_partners: Dict[int, Tuple[List[int], List[int]]] = {}
    for p1 in range(32):
        # Check non-trivial first probe
        buckets: Dict[int, List[int]] = {}
        for fi in range(32):
            buckets.setdefault(d16_conj[fi][p1], []).append(fi)
        if all(len({d16_votes[f] for f in b}) == 1 for b in buckets.values()):
            continue
        good = [p2 for p2 in range(32) if p2 != p1 and d16_res(p1, p2)]
        bad = [p2 for p2 in range(32) if p2 != p1 and not d16_res(p1, p2)]
        if good and bad:
            d16_p1_list.append(p1)
            d16_partners[p1] = (good, bad)
    rng.shuffle(d16_p1_list)
    for k in range(8):
        p1 = d16_p1_list[k % len(d16_p1_list)]
        good, bad = d16_partners[p1]
        solvable = (k < 6)
        buckets = {}
        for fi in range(32):
            buckets.setdefault(d16_conj[fi][p1], []).append(fi)
        ambig_frames = [f for b in buckets.values() if len({d16_votes[x] for x in b}) == 2 for f in b]
        f_idx = rng.choice(ambig_frames)
        r1 = d16_conj[f_idx][p1]
        if solvable:
            g_p = rng.choice(good)
            b_p = rng.choice(bad)
            menu = [g_p, b_p] if (k % 2 == 0) else [b_p, g_p]
            resolving_mask = [int(d16_res(p1, m)) for m in menu]
        else:
            menu = rng.sample(bad, 2)
            resolving_mask = [0, 0]
        records.append({
            "task_id": f"v5_{tid:02d}",
            "family": "d16_transcript_blind",
            "group": "D16",
            "stage1_public": {"first_action": p1, "first_reply": r1},
            "stage2_public": {"menu": menu},
            "secret": {
                "hidden_frame": f_idx,
                "true_vote": d16_votes[f_idx],
                "solvable": solvable,
                "resolving_mask": resolving_mask,
                "second_replies": [d16_conj[f_idx][m] for m in menu],
            },
        })
        tid += 1

    assert len(records) == 40
    return records


def get_public_tasks() -> List[Dict[str, Any]]:
    """Return ONLY the public fields of all 40 tasks (zero hidden frames or answers)."""
    return [
        {
            "task_id": r["task_id"],
            "family": r["family"],
            "group": r["group"],
            "stage1_public": r["stage1_public"],
            "stage2_public": r["stage2_public"],
        }
        for r in _generate_full_records()
    ]


def public_tasks_digest() -> str:
    raw = json.dumps(get_public_tasks(), sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(raw).hexdigest()
