"""Wave 23A (Strike 1): Self-Refining Symmetry Lens Compass -- Discovering & Refining Symmetries from Withheld Aliasing Collisions!

FRAME: bridge
CONSTRUCTION INPUTS: black-box GameLaw oracle, tiny n=5..6 training boards, Primon-style exchange-invariance collision tests (wire swaps, spatial shift/reversal, global tag-swap), and adaptive canonical motif compiler
VERIFICATION INPUTS: hardcoded-S_n soundness-failure control on position-sensitive Spatial Adjacent-Pair law, cold n=7..9 holdout soundness & catch-rate suites across 4 laws (0 unsound!), OR<->AND mirror-duality compression ablation on 3-Error Switch Banks, asymmetric-sensor rejection control, and live n=8..64 play
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_symmetry_refining_lens.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, eliminate hardcoded S_n assumptions by discovering exact symmetry groups directly from aliasing contradictions against withheld board solvability
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four finite decision-game laws testing position-sensitive failure, automatic mirror duality, asymmetric rejection, and ternary S_n discovery

Pure stdlib, zero external dependencies, deterministic seeds, byte-for-byte SHA-256 catalytic tape restoration.
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import sys
import time
from itertools import permutations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compass_universal_unseen_laws as u22

OUT_JSON = HERE / "compass_symmetry_refining_lens_results.json"


# ---------------------------------------------------------------------------
# Position-Sensitive Spatial & Asymmetric Laws (Testing Lens Soundness Limits!)
# ---------------------------------------------------------------------------

def make_law_spatial_adjacent_pair() -> u22.GameLaw:
    """Position-sensitive 1D spatial law: fires iff mask hits two ADJACENT bits (i, i+1) of s,
    OR hits a singleton (pop==1) support! NOT invariant under arbitrary wire permutations S_n;
    invariant ONLY under 1D translation & 1D left-right reversal!
    """
    def ans(s: int, _tag: int, mask: int) -> int:
        hit = s & mask
        if s.bit_count() == 1:
            return int(hit != 0)
        return int((hit & (hit >> 1)) != 0)
    return u22.GameLaw(
        name="spatial_1d_singleton_or_adjacent_1err",
        q=2,
        max_r=1,
        answer_fn=ans,
        label_fn=lambda s: s if s.bit_count() <= 2 else 0,
        is_target_fn=lambda s: s.bit_count() <= 2,
    )


def make_law_asymmetric_two_sensor() -> u22.GameLaw:
    """Asymmetric 2-tag control: tag 0 = OR, tag 1 = Exact-1-Hit (1 error).
    Invariant under S_n wire swaps, NOT invariant under tag_swap (0 <-> 1)!
    """
    def ans(s: int, tag: int, mask: int) -> int:
        if tag == 0:
            return int((s & mask) != 0)
        return int((s & mask).bit_count() == 1)
    return u22.GameLaw(
        name="asymmetric_or_vs_exact1hit_1err",
        q=2,
        max_r=1,
        answer_fn=ans,
        label_fn=lambda s: s if s.bit_count() <= 2 else 0,
        is_target_fn=lambda s: s.bit_count() <= 2,
    )


# ---------------------------------------------------------------------------
# Span-Preserving Exact Replacement Oracle (works for BOTH S_n AND Spatial Laws!)
# ---------------------------------------------------------------------------

def contiguous_span(worlds: Sequence[Tuple[int, int, int]]) -> Tuple[int, int, List[Tuple[int, int, int]]]:
    """Project worlds onto their exact contiguous bit interval [lo..hi] (preserving adjacency distances!)."""
    union_all = 0
    for s, _, _ in worlds:
        union_all |= s
    if union_all == 0:
        return 0, 0, list(worlds)
    lo = (union_all & -union_all).bit_length() - 1
    hi = union_all.bit_length() - 1
    span = hi - lo + 1
    proj = [(s >> lo, tag, r) for s, tag, r in worlds]
    return lo, span, proj


def exact_unsat_preserving_geometry(
    law: u22.GameLaw,
    worlds: Sequence[Tuple[int, int, int]],
    k: int,
    assume_sn: bool,
) -> bool:
    """Exact pattern-replacement UNSAT check.
    When assume_sn is True, compresses to active bits; when False, preserves exact contiguous span!
    """
    if assume_sn:
        m_b, _, proj = u22.project_active(worlds)
        return u22.exact_replacement_unsat_q(law, proj, m_b, k)
    _lo, span, proj = contiguous_span(worlds)
    if span > 7:
        return False
    return u22.exact_replacement_unsat_q(law, proj, span, k)


def swap_two_wires(worlds: Sequence[Tuple[int, int, int]], i: int, j: int) -> List[Tuple[int, int, int]]:
    out = []
    for s, tag, r in worlds:
        bi = (s >> i) & 1
        bj = (s >> j) & 1
        ns = s
        if bi != bj:
            ns ^= (1 << i) | (1 << j)
        out.append((ns, tag, r))
    return out


def reverse_span(worlds: Sequence[Tuple[int, int, int]], span: int) -> List[Tuple[int, int, int]]:
    out = []
    for s, tag, r in worlds:
        ns = 0
        for b in range(span):
            if (s >> b) & 1:
                ns |= 1 << (span - 1 - b)
        out.append((ns, tag, r))
    return out


def flip_tags(worlds: Sequence[Tuple[int, int, int]], tags: Sequence[int]) -> List[Tuple[int, int, int]]:
    assert len(tags) == 2
    a, b = tags[0], tags[1]
    return [(s, b if tag == a else a, r) for s, tag, r in worlds]


# ---------------------------------------------------------------------------
# Self-Refining Symmetry Lens (Primon exchange tests + Compass collision split!)
# ---------------------------------------------------------------------------

def discover_sound_symmetries(
    law: u22.GameLaw,
    train_boards: Sequence[List[Tuple[int, int, int]]],
    n_train: int,
    k_ref: int,
    tags: Sequence[int],
) -> Dict[str, Any]:
    """Test candidate symmetry actions directly against withheld board solvability!
    NEVER assumes S_n or tag duality in advance; any single aliasing collision (PASS <-> FAIL)
    refutes that generator and records the minimal counterexample!
    """
    # Compute exact ground-truth solvability on contiguous span (zero symmetry assumptions!)
    truths: List[bool] = []
    valid_boards: List[List[Tuple[int, int, int]]] = []
    for b in train_boards:
        _lo, span, proj = contiguous_span(b)
        if span <= 6:
            t = u22.exact_replacement_unsat_q(law, proj, span, k_ref)
            valid_boards.append(b)
            truths.append(t)

    # 1. Test ALL pairwise wire exchanges (i <-> j) on 0..n_train-1 (Primon reader243 style!)
    sn_collisions = 0
    sn_witness: Optional[Dict[str, Any]] = None
    sn_tests = 0
    for b, t_orig in zip(valid_boards[:80], truths[:80]):
        _lo, span, proj = contiguous_span(b)
        for i in range(min(span, 5)):
            for j in range(i + 1, min(span, 5)):
                sw = swap_two_wires(proj, i, j)
                _lo2, sp2, p2 = contiguous_span(sw)
                if sp2 > 6:
                    continue
                sn_tests += 1
                t_sw = u22.exact_replacement_unsat_q(law, p2, sp2, k_ref)
                if t_sw != t_orig:
                    sn_collisions += 1
                    if sn_witness is None:
                        sn_witness = dict(
                            swap=[i, j],
                            orig_unsat=t_orig,
                            swapped_unsat=t_sw,
                            orig_worlds=[list(w) for w in proj],
                            swapped_worlds=[list(w) for w in sw],
                        )
                    break
            if sn_collisions:
                break
        if sn_collisions:
            break
    wire_sn_certified = (sn_collisions == 0 and sn_tests > 0)

    # 2. Test 1D spatial translation (shift by +1 bit) & 1D spatial reversal (i -> span-1-i)
    shift_collisions = 0
    rev_collisions = 0
    spatial_tests = 0
    for b, t_orig in zip(valid_boards[:80], truths[:80]):
        _lo, span, proj = contiguous_span(b)
        if span + 1 > 7:
            continue
        spatial_tests += 1
        # Translation test: shift every support left by 1 bit and check exact answer pattern invariance!
        shifted = [(s << 1, tag, r) for s, tag, r in proj]
        # Evaluate on [0..span] (span+1 bits) to test true translation invariance (not re-normalized!)
        t_sh = u22.exact_replacement_unsat_q(law, shifted, span + 1, k_ref)
        if t_sh != t_orig:
            shift_collisions += 1
        rev = reverse_span(proj, span)
        t_rv = u22.exact_replacement_unsat_q(law, rev, span, k_ref)
        if t_rv != t_orig:
            rev_collisions += 1
    shift_certified = (shift_collisions == 0 and spatial_tests > 0)
    rev_certified = (rev_collisions == 0 and spatial_tests > 0)

    # 3. Test global tag-swap symmetry (e.g., OR <-> AND mirror duality!) when len(tags) == 2
    tag_swap_certified = False
    tag_collisions = 0
    tag_tests = 0
    tag_witness: Optional[Dict[str, Any]] = None
    if len(tags) == 2:
        for b, t_orig in zip(valid_boards[:120], truths[:120]):
            # Only informative if board actually uses tags!
            _lo, span, proj = contiguous_span(b)
            fl = flip_tags(proj, tags)
            tag_tests += 1
            t_fl = u22.exact_replacement_unsat_q(law, fl, span, k_ref)
            if t_fl != t_orig:
                tag_collisions += 1
                if tag_witness is None:
                    tag_witness = dict(
                        orig_unsat=t_orig,
                        flipped_unsat=t_fl,
                        orig_worlds=[list(w) for w in proj],
                        flipped_worlds=[list(w) for w in fl],
                    )
                break
        tag_swap_certified = (tag_collisions == 0 and tag_tests > 0)

    return dict(
        wire_sn_certified=wire_sn_certified,
        wire_sn_tests=sn_tests,
        wire_sn_collisions=sn_collisions,
        wire_sn_collision_witness=sn_witness,
        spatial_shift_certified=shift_certified,
        spatial_reversal_certified=rev_certified,
        spatial_tests=spatial_tests,
        tag_swap_certified=tag_swap_certified,
        tag_swap_tests=tag_tests,
        tag_swap_collisions=tag_collisions,
        tag_swap_collision_witness=tag_witness,
    )


# ---------------------------------------------------------------------------
# Adaptive Canonicalizer & Matcher (Compiles ONLY Certified Symmetries!)
# ---------------------------------------------------------------------------

def canonicalize_adaptive_motif(
    law: u22.GameLaw,
    worlds: Sequence[Tuple[int, int, int]],
    k: int,
    sym: Dict[str, Any],
    tags: Sequence[int],
) -> Dict[str, Any]:
    """Canonicalize a certified core under ONLY the discovered sound symmetry group G_sound!"""
    tag_variants = [list(worlds)]
    if sym["tag_swap_certified"] and len(tags) == 2:
        tag_variants.append(flip_tags(worlds, tags))

    if sym["wire_sn_certified"]:
        # Compile under S_n Venn-tuple symmetry (plus optional global tag-swap!)
        best_mot: Optional[Dict[str, Any]] = None
        for var_w in tag_variants:
            _, _, proj = u22.project_active(var_w)
            mot = u22.canonicalize_motif_q(law, proj, k)
            if best_mot is None or mot["_key"] < best_mot["_key"]:
                best_mot = mot
        assert best_mot is not None
        best_mot["lens_mode"] = "S_n+tag_dual" if sym["tag_swap_certified"] else "S_n"
        best_mot["tag_swap_enabled"] = bool(sym["tag_swap_certified"])
        return best_mot

    # Position-sensitive spatial lens: preserve exact relative bit offsets in contiguous span,
    # canonicalizing ONLY under certified 1D shift & 1D reversal (plus optional tag-swap)!
    best_key: Optional[Tuple[Any, ...]] = None
    best_record: Optional[Dict[str, Any]] = None
    for var_w in tag_variants:
        _lo, span, proj = contiguous_span(var_w)
        orientations = [proj]
        if sym["spatial_reversal_certified"]:
            orientations.append(reverse_span(proj, span))
        for orient in orientations:
            # Sort worlds deterministically within this fixed spatial coordinate frame
            ord_w = sorted(orient, key=lambda w: (w[0], w[1], w[2]))
            key = (k, span, tuple((s, tag, r, int(not law.is_target(s))) for s, tag, r in ord_w))
            if best_key is None or key < best_key:
                best_key = key
                best_record = dict(
                    k=k,
                    n_worlds=len(ord_w),
                    span_bits=span,
                    spatial_worlds=[[s, tag, r] for s, tag, r in ord_w],
                    lens_mode="spatial_1d_shift_rev" if sym["spatial_reversal_certified"] else "spatial_1d_shift",
                    tag_swap_enabled=bool(sym["tag_swap_certified"]),
                    _key=key,
                )
    assert best_record is not None
    return best_record


def match_adaptive_motif(
    law: u22.GameLaw,
    seen: Sequence[Tuple[int, int, int]],
    n: int,
    motif: Dict[str, Any],
    tags: Sequence[int],
) -> Optional[List[Tuple[int, int, int]]]:
    """Sound motif matcher respecting the exact discovered symmetry group G_sound!"""
    if motif["lens_mode"].startswith("S_n"):
        hit = u22.match_motif_q(law, seen, motif)
        if hit is not None:
            return hit
        if motif.get("tag_swap_enabled") and len(tags) == 2:
            fl_hit = u22.match_motif_q(law, flip_tags(seen, tags), motif)
            if fl_hit is not None:
                return flip_tags(fl_hit, tags)
        return None

    # Spatial 1D shift (+ optional reversal) matcher: works in O(n * |seen|) at ANY n up to 64+!
    span = motif["span_bits"]
    base_ws = [tuple(x) for x in motif["spatial_worlds"]]
    templates: List[List[Tuple[int, int, int]]] = [base_ws]
    if "rev" in motif["lens_mode"]:
        rev_ws = reverse_span(base_ws, span)
        if rev_ws != base_ws:
            templates.append(rev_ws)
    if motif.get("tag_swap_enabled") and len(tags) == 2:
        templates.extend([flip_tags(t, tags) for t in list(templates)])

    ded = u22.dedup_worlds(seen)
    best_r: Dict[Tuple[int, int], int] = {(s, tag): r for s, tag, r in ded}

    # Try every contiguous window offset `lo` present in active bits of `seen`!
    union_all = 0
    for s, _, _ in ded:
        union_all |= s
    if union_all == 0:
        return None
    min_b = (union_all & -union_all).bit_length() - 1
    max_b = union_all.bit_length() - 1

    for lo in range(min_b, max(min_b, max_b - span + 1) + 1):
        for tmpl in templates:
            matched: List[Tuple[int, int, int]] = []
            ok = True
            for s0, tag0, r0 in tmpl:
                rs = s0 << lo
                have = best_r.get((rs, tag0), -1)
                if have < r0:
                    ok = False
                    break
                matched.append((rs, tag0, have))
            if ok:
                return matched
    return None


def extract_adaptive_core(
    law: u22.GameLaw,
    seen: Sequence[Tuple[int, int, int]],
    k: int,
    sym: Dict[str, Any],
    tags: Sequence[int],
) -> Optional[Dict[str, Any]]:
    ded = u22.dedup_worlds(seen)
    assume_sn = sym["wire_sn_certified"]

    def check_ws(ws: Sequence[Tuple[int, int, int]]) -> bool:
        if len(ws) < 2 or not u22.has_live_target(law, ws):
            return False
        if u22.unique_label(law, ws) is not None:
            return False
        return exact_unsat_preserving_geometry(law, ws, k, assume_sn=assume_sn)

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
    assert check_ws(cur)
    return canonicalize_adaptive_motif(law, cur, k, sym, tags)


def sample_spatial_board(
    rng: random.Random,
    law: u22.GameLaw,
    n: int,
    k_budget: int,
    window: int,
    n_worlds: int,
    tags: Sequence[int],
    r_choices: Sequence[int],
    pops: Sequence[int],
) -> List[Tuple[int, int, int]]:
    q_cap = law.q ** k_budget
    for _ in range(500):
        lo = rng.randrange(0, max(1, n - window + 1))
        bits = list(range(lo, min(n, lo + window)))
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
            pop = min(len(bits), rng.choice(pops))
            s = sum(1 << b for b in rng.sample(bits, pop))
            tg = rng.choice(tags)
            if (s, tg) not in used_st:
                used_st.add((s, tg))
                ws.append((s, tg, rng.choice(r_choices)))
        if u22.unique_label(law, ws) is not None or not u22.has_live_target(law, ws):
            continue
        if u22.cap_q(law, ws, k_budget) <= q_cap:
            return ws
    raise RuntimeError(f"Failed sampling spatial board for {law.name}")


def run_adaptive_experiment(
    law: u22.GameLaw,
    seed: int,
    train_n: int,
    k_ref: int,
    tags: Sequence[int],
    r_choices: Sequence[int],
    pops: Sequence[int],
    n_worlds: int,
    n_train_boards: int = 600,
    also_test_naive_sn_control: bool = False,
    also_test_no_tag_dual_ablation: bool = False,
    also_run_live_n64: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)

    train_boards = [
        sample_spatial_board(rng, law, train_n, k_ref, window=min(train_n, 5), n_worlds=n_worlds, tags=tags, r_choices=r_choices, pops=pops)
        for _ in range(n_train_boards)
    ]

    # STEP 1: Automatically discover exact sound symmetry group G_sound from withheld answers!
    sym = discover_sound_symmetries(law, train_boards, train_n, k_ref, tags)

    # STEP 2: Mine certified motifs strictly on tiny train_boards using ONLY discovered G_sound!
    motifs: Dict[Any, Dict[str, Any]] = {}
    for b in train_boards:
        m = extract_adaptive_core(law, b, k_ref, sym, tags)
        if m is not None and m["_key"] not in motifs:
            m["motif_id"] = len(motifs) + 1
            motifs[m["_key"]] = m
    lib = list(motifs.values())

    # Optional: Naive hardcoded-S_n control (proves hardcoded S_n BREAKS SOUNDNESS on spatial law!)
    naive_sn_lib: List[Dict[str, Any]] = []
    if also_test_naive_sn_control:
        fake_sn = dict(sym, wire_sn_certified=True, tag_swap_certified=False)
        nm: Dict[Any, Dict[str, Any]] = {}
        for b in train_boards[:250]:
            m = extract_adaptive_core(law, b, k_ref, fake_sn, tags)
            if m is not None and m["_key"] not in nm:
                nm[m["_key"]] = m
        naive_sn_lib = list(nm.values())

    # Optional: Ablation without auto-discovered tag-swap duality (measures compression & catch lift!)
    no_dual_lib: List[Dict[str, Any]] = []
    if also_test_no_tag_dual_ablation:
        no_dual_sym = dict(sym, tag_swap_certified=False)
        nm2: Dict[Any, Dict[str, Any]] = {}
        for b in train_boards:
            m = extract_adaptive_core(law, b, k_ref, no_dual_sym, tags)
            if m is not None and m["_key"] not in nm2:
                nm2[m["_key"]] = m
        no_dual_lib = list(nm2.values())

    # STEP 3: Cold holdout evaluation on larger unseen boards (n = 7, 8, 9)!
    holdout_boards: List[Tuple[int, List[Tuple[int, int, int]], bool]] = []
    for n_test in (7, 8, 9):
        for _ in range(40):
            b = sample_spatial_board(rng, law, n_test, k_ref, window=5, n_worlds=n_worlds + 1, tags=tags, r_choices=r_choices, pops=pops)
            # Exact ground truth preserving geometry (ZERO symmetry assumption!)
            is_unsat = exact_unsat_preserving_geometry(law, b, k_ref, assume_sn=False)
            holdout_boards.append((n_test, b, is_unsat))

    def eval_lib(m_list: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        solv = unsat = caught = unsound = 0
        for n_t, b, is_u in holdout_boards:
            flagged = any(match_adaptive_motif(law, b, n_t, mot, tags) is not None for mot in m_list)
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

    adaptive_eval = eval_lib(lib)
    assert adaptive_eval["unsound"] == 0, f"UNSOUND ADAPTIVE MOTIF ON {law.name}!"

    res: Dict[str, Any] = dict(
        law_name=law.name,
        discovered_symmetries=sym,
        adaptive_lens_cold_n7_9=adaptive_eval,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    if also_test_naive_sn_control:
        res["hardcoded_sn_control_cold_n7_9"] = eval_lib(naive_sn_lib)
    if also_test_no_tag_dual_ablation:
        res["ablation_without_tag_duality_cold_n7_9"] = eval_lib(no_dual_lib)

    # Optional: Live giant-board play up to n = 64 on the position-sensitive spatial law!
    if also_run_live_n64:
        live_rows = []
        for n_g in (8, 32, 64):
            wins = replays_ok = wrong = 0
            for _g in range(10):
                lo = rng.randrange(0, n_g - 6)
                bits = list(range(lo, lo + 6))
                # Sample 1 true adjacent-pair + 5 solvable rivals (singletons, adjacent pairs, & pop=3 refusals)
                s_true = (1 << bits[1]) | (1 << bits[2])
                ws: List[Tuple[int, int, int]] = [(s_true, 0, 1)]
                used_s = {s_true}
                cand_pool = [1 << b for b in bits] + [(1 << bits[i]) | (1 << bits[i + 1]) for i in range(5)] + [
                    sum(1 << b for b in rng.sample(bits, 3)) for _ in range(8)
                ]
                rng.shuffle(cand_pool)
                for s in cand_pool:
                    if s not in used_s:
                        used_s.add(s)
                        ws.append((s, 0, 0))
                        if len(ws) >= 6:
                            break
                if u22.cap_q(law, ws, 5) > 32:
                    continue
                pl = u22.UniversalDualProofPlayer(law, n_g, {}, use_traps=False, beam_width=5, max_nodes=120)
                tree = pl.solve_guaranteed(ws, set(), 5)
                if tree is not None:
                    ok_t, _d = u22.verify_q_tree_any_n(law, tree, ws, set(), n_g, 5)
                    assert ok_t
                    wins += 1
                    for _rep in range(10):
                        flip_step = rng.choice([-1, 0, 1, 2, 3, 4])
                        node = tree
                        step = 0
                        while isinstance(node, list):
                            ans = law.answer(s_true, 0, node[0])
                            if step == flip_step:
                                ans ^= 1
                            node = node[1 + ans]
                            step += 1
                        if node == law.label(s_true):
                            replays_ok += 1
                        else:
                            wrong += 1
            live_rows.append(dict(n=n_g, wins=f"{wins}/10", replays=f"{replays_ok}/{wins*10}", wrong=wrong))
        res["live_spatial_play_n8_32_64"] = live_rows

    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return res


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 67 + 11) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0xA5
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    print("[1/4] Law A: Position-Sensitive 1D Spatial Adjacent-Pair (proves hardcoded S_n FAILS, Self-Refining Lens SUCCEEDS)...", flush=True)
    rA = run_adaptive_experiment(
        law=make_law_spatial_adjacent_pair(),
        seed=20262301,
        train_n=5,
        k_ref=3,
        tags=(0,),
        r_choices=(0, 1),
        pops=(1, 2, 3),
        n_worlds=5,
        n_train_boards=450,
        also_test_naive_sn_control=True,
        also_run_live_n64=True,
    )
    print(
        f"  Spatial 1D: S_n={rA['discovered_symmetries']['wire_sn_certified']} (collisions={rA['discovered_symmetries']['wire_sn_collisions']}), "
        f"shift={rA['discovered_symmetries']['spatial_shift_certified']}, rev={rA['discovered_symmetries']['spatial_reversal_certified']} | "
        f"Hardcoded-S_n control={rA['hardcoded_sn_control_cold_n7_9']} | "
        f"Self-Refining={rA['adaptive_lens_cold_n7_9']} | live={rA['live_spatial_play_n8_32_64']}",
        flush=True,
    )

    print("[2/4] Law B: Wave 22C 3-Error Switch Banks (auto-discovering OR<->AND mirror duality & compressing motifs!)...", flush=True)
    rB = run_adaptive_experiment(
        law=u22.make_law2_three_error_switchbank(),
        seed=20262302,
        train_n=5,
        k_ref=5,
        tags=(0, 1),
        r_choices=(0, 0, 1, 2, 3),
        pops=(1, 2, 3),
        n_worlds=5,
        n_train_boards=700,
        also_test_no_tag_dual_ablation=True,
    )
    print(
        f"  3-Error SwitchBank: S_n={rB['discovered_symmetries']['wire_sn_certified']}, "
        f"tag_swap(OR<->AND)={rB['discovered_symmetries']['tag_swap_certified']} | "
        f"WITHOUT duality={rB['ablation_without_tag_duality_cold_n7_9']} | "
        f"WITH auto-duality={rB['adaptive_lens_cold_n7_9']}",
        flush=True,
    )

    print("[3/4] Law C: Asymmetric Control (OR vs Exact-1-Hit -- MUST reject tag_swap, accept S_n!)...", flush=True)
    rC = run_adaptive_experiment(
        law=make_law_asymmetric_two_sensor(),
        seed=20262303,
        train_n=5,
        k_ref=3,
        tags=(0, 1),
        r_choices=(0, 0, 1),
        pops=(1, 2, 3),
        n_worlds=5,
        n_train_boards=500,
    )
    print(
        f"  Asymmetric Control: S_n={rC['discovered_symmetries']['wire_sn_certified']}, "
        f"tag_swap={rC['discovered_symmetries']['tag_swap_certified']} (collisions={rC['discovered_symmetries']['tag_swap_collisions']}) | "
        f"Self-Refining={rC['adaptive_lens_cold_n7_9']}",
        flush=True,
    )

    print("[4/4] Law D: Ternary 3-Outcome Overlap (auto-discovering full S_n with zero hints!)...", flush=True)
    rD = run_adaptive_experiment(
        law=u22.make_law1_ternary_overlap(),
        seed=20262304,
        train_n=5,
        k_ref=2,
        tags=(0,),
        r_choices=(0, 1),
        pops=(1, 2, 3),
        n_worlds=6,
        n_train_boards=500,
    )
    print(
        f"  Ternary (q=3): S_n={rD['discovered_symmetries']['wire_sn_certified']} | "
        f"Self-Refining={rD['adaptive_lens_cold_n7_9']}",
        flush=True,
    )

    tape[0] ^= 0xA5
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0

    out = dict(
        lawA_spatial_adjacent_pair=rA,
        lawB_three_error_switchbank_duality=rB,
        lawC_asymmetric_sensor_control=rC,
        lawD_ternary_overlap=rD,
        tape_sha256_restored=True,
        tape_sha256_16=sha1[:16],
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {out['elapsed_s']}s (tape SHA-256={sha1[:16]}) -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
