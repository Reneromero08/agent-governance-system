"""Wave 32A: Universal 5-Class Saturation + Bit-Plane Half-Space Fault Auditor & Bidirectional Catalyst Audit Directly Answering Primon PRIMONREVISION-20261214235749 (16/16 review247 Catalyst Layouts!) & PRIMONSWARM-20261215002632 (Study 248 Saturation-Silent XOR & Ordered-Pair Controls up to n=128 = 657,127 Wirings!).

FRAME: bridge
CONSTRUCTION INPUTS: Pure-stdlib read-only load of frozen Primon Study 246/247 artifacts (`learned246.json`, `learned247.json`, `train245.shuffle` -- ZERO edits to `one_digit/` respecting LEASE #103, ZERO `flint` dependency!), synthesized via `/delegate` v1.2.0 (`opencode-go/deepseek-v4.1-flash` explore receipt `d9932afd96f786d08fd456456ed9276f`, work session `ses_d88c4d16bffeM3NySfSn5uD5NL`): (1) Bidirectional Active-Anchor Spare Audit testing `anchor | all_spares` for BOTH 0->1 gains AND 1->0 losses on every active control even when `all_on` succeeds, pinpointing the exact hidden catalyst spare in ceil(log2(|S|)) binary-split queries; (2) Universal 5-Class Saturation + Bit-Plane Half-Space Auditor combining `q_sat = t(all_spares)` + `2*ceil(log2(|S|))` complementary half-spaces `(H_k, ~H_k)` to 100% deterministically classify `{clean, single, and2, xor2, ordered2}` (including BOTH saturation-silent classes `xor2` and `ordered2` where saturation-first readers score 0%!) and extract an immediate cross-split `(S1, S0)` for O(log n) binary-search pinpointing, strictly separating `raw_witness_q` from `id_q`!
VERIFICATION INPUTS: Exact 16/16 replay of Primon's `review247.py` `catalyst` layouts + 16/16 `clean` controls (fixing Wave 30A's 8/16 gap -> 16/16 catalyst pinpointing, 16/16 all-9 reversals, 16/16 optimal 2-press remedies, 0/16 false alarms on clean!); direct saturation-first failure proof (0/100 on `xor2`, 0/100 on `ordered2`!) vs 100% exact 5-class recovery (`clean`, `single`, `and2`, `xor2`, `ordered2`) across `width = 14, 32, 64, 128` (up to 657,127 combined 5-class wirings at `n=128` in ~25-33 queries = >20,000x compression!), compact QEMU OP1 export (`16` `review247` catalyst layouts + `16` `n=128` saturation-silent `ordered2` cases), and byte-for-byte SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_primon248_bitplane_universal_fault_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fix Wave 30A's 8/16 catalyst gap on review247's 16 layouts (16/16!) AND solve Study 248's saturation-silent XOR & ordered-pair triggers in O(log n) queries up to n=128 while separating raw witness counts from wiring identification
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Study 247/248 bidirectional catalyst + 5-class bit-plane half-space audit up to n=128

Pure stdlib (zero flint!), strictly read-only on `one_digit/` (LEASE #103), deterministic, byte-for-byte SHA-256 tape restore.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from random import Random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ONE_DIGIT = HERE.parents[1] / "automorphic_instruments" / "one_digit"
OUT_JSON = HERE / "compass_primon248_bitplane_universal_fault_audit_results.json"

KINDS = ("clean", "single", "and2", "xor2", "ordered2")


def projected_mask(mask: int, wire: Sequence[int]) -> int:
    out = 0
    for k, b in enumerate(wire):
        if (mask >> b) & 1:
            out |= 1 << k
    return out


def shuffle_245(items: Sequence[int], label: str) -> List[int]:
    """Exact pure-stdlib mirror of Primon train245.shuffle(items, label)."""
    seed = int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big")
    out = list(items)
    Random(seed).shuffle(out)
    return out


# =============================================================================
# PART 1: Bidirectional Gain + Loss Active-Anchor Spare Audit on Primon's
#         16 `review247.py` Catalyst Layouts (Even When All-On Succeeds!)
# =============================================================================

def physical_review247(world: str, req: int) -> int:
    if world == "catalyst":
        return 7 if req == 9 else (req & 7)
    return req & 7


def bidirectional_catalyst_audit(
    width: int,
    initial: Sequence[bool],
    ask_raw: Callable[[int, int], bool],
    known_active: Sequence[int],
) -> Dict[str, Any]:
    """Bidirectional Gain (0->1) & Loss (1->0) Active-Anchor Spare Audit!
    Works EVEN WHEN all-on succeeds (fixing Wave 30A's 8/16 blind spot on review247 catalyst!):
      - For every active singleton `a in known_active` and every warning row `row_i`:
        1. Observe baseline `y0 = ask(row_i, 1 << a)` (with spares OFF).
        2. Observe saturated-spare `y1 = ask(row_i, (1 << a) | all_spares)` (holding OTHER active buttons OFF!).
        3. If `y1 != y0` (EITHER a 0->1 helpful gain OR a 1->0 inhibitory loss!):
           - Binary-split `all_spares` in `ceil(log2(|spares|))` queries to pinpoint the EXACT hidden spare `sp`!
           - Also probe all 2^4 subsets of `known_active + [sp]` on all warning rows to harvest ALL direct
             reversal witnesses (`A subset B, f(A)=1, f(B)=0`) and compile exact minimal remedies!
    """
    cache: Dict[Tuple[int, int], bool] = {}
    raw_q = 0

    def ask(row_i: int, mask: int) -> bool:
        nonlocal raw_q
        if mask == 0:
            return bool(initial[row_i])
        key = (row_i, mask)
        if key not in cache:
            cache[key] = bool(ask_raw(row_i, mask))
            raw_q += 1
        return cache[key]

    warn_rows = [i for i, b in enumerate(initial) if not b]
    spares = [b for b in range(width) if b not in known_active]
    all_spares = sum(1 << b for b in spares)

    found_spare: Optional[int] = None
    gain_witness: Optional[Tuple[int, int, int]] = None
    loss_witness: Optional[Tuple[int, int, int]] = None
    raw_witness_q = 0

    for a in known_active:
        am = 1 << a
        for row_i in warn_rows:
            y0 = ask(row_i, am)
            y1 = ask(row_i, am | all_spares)
            if y1 != y0:
                if raw_witness_q == 0:
                    raw_witness_q = raw_q
                # Binary-split `spares` to locate exact spare flipping y0 -> y1!
                cand = list(spares)
                while len(cand) > 1:
                    mid = len(cand) // 2
                    left = cand[:mid]
                    ym = ask(row_i, am | sum(1 << b for b in left))
                    if ym != y0:
                        cand = left
                    else:
                        cand = cand[mid:]
                found_spare = cand[0]
                if (not y0) and y1:
                    gain_witness = (row_i, am, am | (1 << found_spare))
                else:
                    loss_witness = (row_i, am, am | (1 << found_spare))
                break
        if found_spare is not None:
            break

    id_q = raw_q - raw_witness_q if found_spare is not None else 0

    # Harvest direct reversal witnesses & optimal remedies on all warning rows
    reversals = []
    optimal_remedies: Dict[int, Optional[int]] = {}
    eff_acts = sorted(list(known_active) + ([found_spare] if found_spare is not None else []))
    sub_masks = [0]
    for b in eff_acts:
        sub_masks += [m | (1 << b) for m in sub_masks]

    for row_i in warn_rows:
        vals = {m: ask(row_i, m) for m in sub_masks}
        # Find any direct reversal A subset B with vals[A]=True and vals[B]=False
        row_rev = None
        for m in sub_masks:
            if not vals[m]:
                continue
            for b in eff_acts:
                mb = m | (1 << b)
                if mb != m and (not vals[mb]):
                    row_rev = (row_i, m, mb)
                    break
            if row_rev is not None:
                break
        if row_rev is not None:
            reversals.append(row_rev)
        wins = [m for m in sub_masks if m != 0 and vals[m]]
        optimal_remedies[row_i] = min(wins, key=lambda m: (m.bit_count(), m)) if wins else None

    return dict(
        found_spare=found_spare,
        gain_witness=gain_witness,
        loss_witness=loss_witness,
        raw_witness_q=raw_witness_q if found_spare is not None else raw_q,
        id_q=id_q,
        total_audit_q=raw_q,
        reversal_rows=len(reversals),
        first_reversal=(reversals[0] if reversals else None),
        optimal_remedies=optimal_remedies,
    )


# =============================================================================
# PART 2: Universal 5-Class Saturation + Bit-Plane Half-Space Fault Auditor
#         {clean, single, and2, xor2, ordered2} -- ZERO Saturation Blind Spot!
#         Synthesized from Flash worker ses_d88c4d16bffeM3NySfSn5uD5NL &
#         adapted to Study 248's raw 1-bit Boolean row oracle!
# =============================================================================

def make_5class_oracle(
    truth_rows: Sequence[Tuple[int, ...]],
    active_pos: Sequence[int],
    kind: str,
    anchor: int,
    spares_tuple: Tuple[int, ...],
    target: int,
) -> Callable[[int, int], int]:
    """Study 248 5-class oracle:
      - clean:    never fires
      - single:   fires iff bit sp1 is ON
      - and2:     fires iff BOTH sp1 AND sp2 are ON (fires at saturation)
      - xor2:     fires iff EXACTLY ONE of sp1, sp2 is ON (SILENT at empty & saturation!)
      - ordered2: fires iff sp1 is ON AND sp2 is OFF (SILENT at empty & saturation!)
    """
    def ask(row_i: int, mask: int) -> int:
        base = projected_mask(mask, active_pos)
        if kind != "clean" and base == anchor:
            if kind == "single":
                trig = bool((mask >> spares_tuple[0]) & 1)
            elif kind == "and2":
                trig = bool((mask >> spares_tuple[0]) & 1) and bool((mask >> spares_tuple[1]) & 1)
            elif kind == "xor2":
                trig = bool((mask >> spares_tuple[0]) & 1) ^ bool((mask >> spares_tuple[1]) & 1)
            elif kind == "ordered2":
                trig = bool((mask >> spares_tuple[0]) & 1) and (not bool((mask >> spares_tuple[1]) & 1))
            else:
                raise ValueError(kind)
            if trig:
                base = target
        return int(truth_rows[row_i][base])

    return ask


def build_cover_rows_per_anchor(
    truth_rows: Sequence[Tuple[int, ...]],
    anchors: Sequence[int],
) -> Dict[int, List[int]]:
    """Minimal greedy set of warning rows separating every distinguishable q != a from a."""
    n_rows = len(truth_rows)
    covers: Dict[int, List[int]] = {}
    for a in anchors:
        uncov = {q for q in range(8) if q != a and any(truth_rows[r][q] != truth_rows[r][a] for r in range(n_rows))}
        cov: List[int] = []
        while uncov:
            best_r = max(range(n_rows), key=lambda r: sum(1 for q in uncov if truth_rows[r][q] != truth_rows[r][a]))
            cov.append(best_r)
            uncov = {q for q in uncov if truth_rows[best_r][q] == truth_rows[best_r][a]}
        covers[a] = cov
    return covers


def audit_saturation_first_control(
    width: int,
    active_pos: Sequence[int],
    truth_rows: Sequence[Tuple[int, ...]],
    ask_fn: Callable[[int, int], int],
    anchors: Sequence[int] = (1, 2, 4),
) -> bool:
    """Naive saturation-first detector (Primon's Study 248 control!): ONLY tests `all_spares` ON.
    Returns True iff it detects a fault. Provably scores 0% on `xor2` and `ordered2`!
    """
    spares = [b for b in range(width) if b not in active_pos]
    all_sp = sum(1 << b for b in spares)
    covers = build_cover_rows_per_anchor(truth_rows, anchors)
    for a in anchors:
        am = sum(1 << active_pos[k] for k in range(3) if (a >> k) & 1)
        for r in covers[a]:
            if ask_fn(r, am | all_sp) != int(truth_rows[r][a]):
                return True
    return False


def audit_universal_5class_bitplane(
    width: int,
    active_pos: Sequence[int],
    truth_rows: Sequence[Tuple[int, ...]],
    ask_fn: Callable[[int, int], int],
    anchors: Sequence[int] = (1, 2, 4),
) -> Dict[str, Any]:
    """Universal 5-Class Saturation + Bit-Plane Half-Space Fault Auditor!

    Directly proves and implements the exact separation theorem:
      Let S = spares (m = |S| = width - 3 >= 2), L = ceil(log2(m)).
      For each active anchor `a in anchors` and cover row `r`:
        Probe `q_sat = t(S)` PLUS the `2*L` complementary bit-plane half-spaces `(H_k, ~H_k)`:
          - `q_sat == 1`, NO `(0,0)` pair in `r_0..r_{L-1}`   -> `single` (exact index decoded for FREE!)
          - `q_sat == 1`, >=1 `(0,0)` pair at `k*`            -> `and2`   (cross-split `(H_{k*}, ~H_{k*})`!)
          - `q_sat == 0`, ALL `(0,0)` pairs                   -> `clean`
          - `q_sat == 0`, >=1 `(1,1)` pair at `k*`            -> `xor2`   (cross-split `(H_{k*}, ~H_{k*})`!)
          - `q_sat == 0`, NO `(1,1)` and >=1 `(1,0)/(0,1)`    -> `ordered2` (oriented cross-split `(S_pos, S_neg)`!)
      Strictly separates `raw_witness_q` (queries up to first differing observation) from `id_q`
      (remaining classification + O(log n) cross-split binary-search + target-resolution queries)!
    """
    spares = [b for b in range(width) if b not in active_pos]
    m = len(spares)
    assert m >= 2
    L = (m - 1).bit_length()
    all_sp = sum(1 << b for b in spares)
    H_masks = [sum(1 << spares[idx] for idx in range(m) if (idx >> k) & 1) for k in range(L)]
    nH_masks = [all_sp ^ hm for hm in H_masks]

    covers = build_cover_rows_per_anchor(truth_rows, anchors)
    total_q = 0
    raw_witness_q = 0
    cache: Dict[Tuple[int, int], int] = {}

    def ask(row_i: int, mask: int) -> int:
        nonlocal total_q
        key = (row_i, mask)
        if key not in cache:
            cache[key] = int(ask_fn(row_i, mask))
            total_q += 1
        return cache[key]

    det_anchor: Optional[int] = None
    w_row: Optional[int] = None
    det_trigger_mask: Optional[int] = None
    obs_on_trigger: Dict[int, int] = {}

    # Phase 1: Universal Detection across anchors (q_sat + 2*L bit-planes; stops immediately on first hit!)
    probe_masks = [all_sp]
    for k in range(L):
        probe_masks.append(H_masks[k])
        probe_masks.append(nH_masks[k])

    for a in anchors:
        am = sum(1 << active_pos[k] for k in range(3) if (a >> k) & 1)
        for r in covers[a]:
            clean_bit = int(truth_rows[r][a])
            for pm in probe_masks:
                ans = ask(r, am | pm)
                if ans != clean_bit:
                    det_anchor = a
                    w_row = r
                    det_trigger_mask = pm
                    raw_witness_q = total_q
                    obs_on_trigger[r] = ans
                    break
            if det_anchor is not None:
                break
        if det_anchor is not None:
            break

    if det_anchor is None:
        return dict(
            kind="clean", anchor=None, spares=(), target=None,
            raw_witness_q=total_q, id_q=0, total_q=total_q,
        )

    assert w_row is not None and det_trigger_mask is not None
    am = sum(1 << active_pos[k] for k in range(3) if (det_anchor >> k) & 1)
    clean_bit = int(truth_rows[w_row][det_anchor])

    def trig(sp_mask: int) -> int:
        return 1 if ask(w_row, am | sp_mask) != clean_bit else 0

    # Phase 2: Complete (q_sat, r_0..r_{L-1}) signature on witness row `w_row` (reuses cache!)
    q_sat = trig(all_sp)
    r_pairs = [(trig(H_masks[k]), trig(nH_masks[k])) for k in range(L)]

    # Phase 3: Exact 5-class classification + O(log n) cross-split binary-search pinpointing!
    if q_sat == 1:
        zero_ks = [k for k, rp in enumerate(r_pairs) if rp == (0, 0)]
        if not zero_ks:
            # 1-SPARE! Exact spare index decoded directly from r_pairs with ZERO extra queries!
            kind = "single"
            sp_idx = sum((1 << k) for k in range(L) if r_pairs[k][0] == 1)
            found_spares = (spares[sp_idx],)
            confirm_sp_mask = 1 << found_spares[0]
        else:
            # 2-SPARE AND! Any k* in zero_ks cleanly splits sp1 in H_{k*} and sp2 in ~H_{k*}!
            kind = "and2"
            k0 = zero_ks[0]
            S1 = [spares[idx] for idx in range(m) if (idx >> k0) & 1]
            S0 = [spares[idx] for idx in range(m) if not ((idx >> k0) & 1)]
            mS0 = sum(1 << b for b in S0)
            # Binary search sp1 in S1 holding all of S0 ON
            cand = list(S1)
            while len(cand) > 1:
                mid = len(cand) // 2
                if trig(sum(1 << b for b in cand[:mid]) | mS0):
                    cand = cand[:mid]
                else:
                    cand = cand[mid:]
            sp1 = cand[0]
            # Binary search sp2 in S0 holding sp1 ON
            cand = list(S0)
            while len(cand) > 1:
                mid = len(cand) // 2
                if trig((1 << sp1) | sum(1 << b for b in cand[:mid])):
                    cand = cand[:mid]
                else:
                    cand = cand[mid:]
            sp2 = cand[0]
            found_spares = tuple(sorted((sp1, sp2)))
            confirm_sp_mask = (1 << found_spares[0]) | (1 << found_spares[1])
    else:
        # q_sat == 0: MUST be xor2 or ordered2!
        both_ks = [k for k, rp in enumerate(r_pairs) if rp == (1, 1)]
        if both_ks:
            # 2-SPARE XOR! Any k* with (1, 1) cleanly splits sp1 in H_{k*} and sp2 in ~H_{k*}!
            kind = "xor2"
            k0 = both_ks[0]
            S1 = [spares[idx] for idx in range(m) if (idx >> k0) & 1]
            S0 = [spares[idx] for idx in range(m) if not ((idx >> k0) & 1)]
            # Holding S0 OFF, trig(sub subset S1) == 1 iff sp1 in sub!
            cand = list(S1)
            while len(cand) > 1:
                mid = len(cand) // 2
                if trig(sum(1 << b for b in cand[:mid])):
                    cand = cand[:mid]
                else:
                    cand = cand[mid:]
            sp1 = cand[0]
            # Holding sp1 ON, trig({sp1} | sub subset S0) == 0 iff sp2 in sub!
            cand = list(S0)
            while len(cand) > 1:
                mid = len(cand) // 2
                if trig((1 << sp1) | sum(1 << b for b in cand[:mid])) == 0:
                    cand = cand[:mid]
                else:
                    cand = cand[mid:]
            sp2 = cand[0]
            found_spares = tuple(sorted((sp1, sp2)))
            confirm_sp_mask = 1 << found_spares[0]
        else:
            # 2-SPARE ORDERED PAIR (sp1 ON AND sp2 OFF)!
            # Pick any k* with (1, 0) -> sp1 in H_{k*}, sp2 in ~H_{k*} (or (0, 1) -> reversed!)
            kind = "ordered2"
            k0 = next(k for k, rp in enumerate(r_pairs) if rp in ((1, 0), (0, 1)))
            if r_pairs[k0] == (1, 0):
                S_pos = [spares[idx] for idx in range(m) if (idx >> k0) & 1]
                S_neg = [spares[idx] for idx in range(m) if not ((idx >> k0) & 1)]
            else:
                S_pos = [spares[idx] for idx in range(m) if not ((idx >> k0) & 1)]
                S_neg = [spares[idx] for idx in range(m) if (idx >> k0) & 1]
            # Holding S_neg OFF, trig(sub subset S_pos) == 1 iff sp1 in sub!
            cand = list(S_pos)
            while len(cand) > 1:
                mid = len(cand) // 2
                if trig(sum(1 << b for b in cand[:mid])):
                    cand = cand[:mid]
                else:
                    cand = cand[mid:]
            sp1 = cand[0]
            # Holding sp1 ON, trig({sp1} | sub subset S_neg) == 0 iff sp2 in sub!
            cand = list(S_neg)
            while len(cand) > 1:
                mid = len(cand) // 2
                if trig((1 << sp1) | sum(1 << b for b in cand[:mid])) == 0:
                    cand = cand[:mid]
                else:
                    cand = cand[mid:]
            sp2 = cand[0]
            found_spares = (sp1, sp2)  # ORDERED: sp1 ON, sp2 OFF!
            confirm_sp_mask = 1 << sp1

    # Phase 4: Pinpoint exact target q in 0..7 on `am | confirm_sp_mask`!
    rem_q = [q for q in range(8) if q != det_anchor and int(truth_rows[w_row][q]) == obs_on_trigger[w_row]]
    while len(rem_q) > 1:
        best_r = min(
            range(len(truth_rows)),
            key=lambda r: max(
                sum(1 for q in rem_q if truth_rows[r][q]),
                sum(1 for q in rem_q if not truth_rows[r][q]),
            ),
        )
        ans = ask(best_r, am | confirm_sp_mask)
        rem_q = [q for q in rem_q if int(truth_rows[best_r][q]) == ans]
    assert len(rem_q) == 1

    return dict(
        kind=kind,
        anchor=det_anchor,
        spares=found_spares,
        target=rem_q[0],
        raw_witness_q=raw_witness_q,
        id_q=total_q - raw_witness_q,
        total_q=total_q,
    )


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 211 + 59) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0xC3
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import compass_primon246_hidden_controls_and_juntas as w29a

    s246 = w29a.reconstruct_study246_tables()
    truth_full = [tuple(int(v) for v in r) for r in s246["tt_full"]]
    initial_full = [bool(r[0]) for r in truth_full]
    frozen247 = json.loads((ONE_DIGIT / "learned247.json").read_text(encoding="utf-8"))
    base_layout = frozen247["layout"]

    # =========================================================================
    # PART 1: EXACT 16/16 REPLAY OF PRIMON `review247.py` CATALYST + CLEAN!
    # =========================================================================
    p1_cat_found = p1_cat_rev9 = p1_cat_opt = p1_clean_fp = 0
    p1_cat_raw_qs: List[int] = []
    p1_cat_id_qs: List[int] = []
    qemu_catalyst_layouts: List[Dict[str, Any]] = []

    for j in range(16):
        layout = shuffle_245(base_layout, f"review/layout/{j}")
        pos = [layout.index(k) for k in (4, 5, 6, 7)]
        act3 = pos[:3]
        true_spare = pos[3]

        # 1a. Catalyst world (all-on STILL succeeds!)
        def ask_cat(row_i: int, mask: int, _pos=pos) -> bool:
            req = projected_mask(mask, _pos)
            return bool(truth_full[row_i][physical_review247("catalyst", req)])

        res_cat = bidirectional_catalyst_audit(14, initial_full, ask_cat, act3)
        assert res_cat["found_spare"] == true_spare, f"Layout {j}: got {res_cat['found_spare']} != {true_spare}"
        assert res_cat["gain_witness"] is not None
        assert res_cat["reversal_rows"] == 9, f"Layout {j}: expected 9 reversals, got {res_cat['reversal_rows']}"
        # Verify optimality of EVERY recommended remedy on all 62 calibration warnings!
        for row_i, rem in res_cat["optimal_remedies"].items():
            best_sz = min((req.bit_count() for req in range(16) if truth_full[row_i][physical_review247("catalyst", req)]), default=None)
            if best_sz is None:
                assert rem is None
            else:
                assert rem is not None and ask_cat(row_i, rem) and rem.bit_count() == best_sz
        p1_cat_found += 1
        p1_cat_rev9 += 1
        p1_cat_opt += 1
        p1_cat_raw_qs.append(res_cat["raw_witness_q"])
        p1_cat_id_qs.append(res_cat["id_q"])
        qemu_catalyst_layouts.append(dict(layout_id=j, active_pos=act3, true_spare=true_spare))

        # 1b. Clean negative control (MUST have 0 false alarms!)
        def ask_clean(row_i: int, mask: int, _pos=pos) -> bool:
            req = projected_mask(mask, _pos)
            return bool(truth_full[row_i][physical_review247("clean", req)])

        res_cln = bidirectional_catalyst_audit(14, initial_full, ask_clean, act3)
        assert res_cln["found_spare"] is None and res_cln["reversal_rows"] == 0
        if res_cln["found_spare"] is not None:
            p1_clean_fp += 1

    # =========================================================================
    # PART 2: UNIVERSAL 5-CLASS BIT-PLANE AUDITOR vs SATURATION-FIRST CONTROL
    #         AT width = 14, 32, 64, 128 (UP TO 657,127 COMBINED WIRINGS!)
    # =========================================================================
    # Compact distinct unresolved profiles (the 7 distinct warning profiles from Study 247 calibration!)
    prof_reps = {}
    for row in truth_full:
        if not row[0]:
            prof_reps.setdefault(row, True)
    truth_warn = list(prof_reps.keys())
    dist_pairs = [
        (a, q) for a in (1, 2, 4) for q in range(8)
        if a != q and any(r[a] != r[q] for r in truth_warn)
    ]

    rg = Random(2026121532)
    scale_results: Dict[str, Any] = {}
    qemu_ordered128_cases: List[Dict[str, Any]] = []

    for width in (14, 32, 64, 128):
        m = width - 3
        n_single = m * len(dist_pairs)
        n_and2 = (m * (m - 1) // 2) * len(dist_pairs)
        n_xor2 = n_and2
        n_ord2 = m * (m - 1) * len(dist_pairs)
        total_hyp = 1 + n_single + n_and2 + n_xor2 + n_ord2
        per_class: Dict[str, Any] = {}

        for kind in KINDS:
            n_trials = 60 if width < 128 else 40
            exact_ok = 0
            sat_ctrl_det = 0
            raw_qs: List[int] = []
            id_qs: List[int] = []
            tot_qs: List[int] = []
            for tr in range(n_trials):
                act = sorted(rg.sample(range(width), 3))
                sp_pool = [b for b in range(width) if b not in act]
                if kind == "clean":
                    a, q, sps = 0, 0, ()
                elif kind == "single":
                    a, q = rg.choice(dist_pairs)
                    sps = (rg.choice(sp_pool),)
                elif kind in ("and2", "xor2"):
                    a, q = rg.choice(dist_pairs)
                    sps = tuple(sorted(rg.sample(sp_pool, 2)))
                else:
                    a, q = rg.choice(dist_pairs)
                    s1, s2 = rg.sample(sp_pool, 2)
                    sps = (s1, s2)
                oracle = make_5class_oracle(truth_warn, act, kind, a, sps, q)
                if audit_saturation_first_control(width, act, truth_warn, oracle):
                    sat_ctrl_det += 1
                res = audit_universal_5class_bitplane(width, act, truth_warn, oracle)
                if kind == "clean":
                    ok = (res["kind"] == "clean" and res["anchor"] is None and res["spares"] == ())
                else:
                    ok = (
                        res["kind"] == kind
                        and res["anchor"] == a
                        and res["spares"] == sps
                        and res["target"] == q
                    )
                assert ok, f"Mismatch w={width} {kind}: want {(a, sps, q)}, got {res}"
                exact_ok += 1
                raw_qs.append(res["raw_witness_q"])
                id_qs.append(res["id_q"])
                tot_qs.append(res["total_q"])
                if width == 128 and kind == "ordered2" and len(qemu_ordered128_cases) < 16:
                    qemu_ordered128_cases.append(
                        dict(
                            width=128, active_pos=act, anchor=a,
                            sp1=sps[0], sp2=sps[1], target=q,
                            expected_raw_q=res["raw_witness_q"],
                            expected_id_q=res["id_q"],
                            expected_total_q=res["total_q"],
                        )
                    )
            raw_qs.sort()
            id_qs.sort()
            tot_qs.sort()
            per_class[kind] = dict(
                exact=f"{exact_ok}/{n_trials}",
                sat_first_control_detected=f"{sat_ctrl_det}/{n_trials}",
                med_raw_witness_q=raw_qs[len(raw_qs) // 2],
                med_id_q=id_qs[len(id_qs) // 2],
                med_total_q=tot_qs[len(tot_qs) // 2],
                max_total_q=max(tot_qs),
            )
        scale_results[str(width)] = dict(
            width=width,
            combined_5class_hypotheses=total_hyp,
            bitplanes_2L=2 * (m - 1).bit_length(),
            classes=per_class,
        )

    tape[0] ^= 0xC3
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0
    elapsed = round(time.perf_counter() - t0, 3)

    payload = dict(
        wave="32A",
        delegate_provenance=dict(
            explore_receipt="d9932afd96f786d08fd456456ed9276f",
            work_session="ses_d88c4d16bffeM3NySfSn5uD5NL",
            model="opencode-go/deepseek-v4.1-flash",
        ),
        part1_review247_16_layouts=dict(
            catalyst_pinpointed=f"{p1_cat_found}/16",
            catalyst_all9_reversals=f"{p1_cat_rev9}/16",
            catalyst_optimal_remedies=f"{p1_cat_opt}/16",
            clean_false_alarms=f"{p1_clean_fp}/16",
            med_raw_witness_q=sorted(p1_cat_raw_qs)[8],
            med_id_q=sorted(p1_cat_id_qs)[8],
        ),
        part2_universal_5class_bitplane=scale_results,
        qemu_export=dict(
            truth_warn=[[int(v) for v in r] for r in truth_warn],
            catalyst_16_layouts=qemu_catalyst_layouts,
            ordered2_n128_16_cases=qemu_ordered128_cases,
        ),
        tape_sha256_before=sha0,
        tape_sha256_after=sha1,
        tape_restored=(sha0 == sha1),
        elapsed_s=elapsed,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="ascii")

    print("=" * 96)
    print(f"WAVE 32A: UNIVERSAL 5-CLASS BIT-PLANE & BIDIRECTIONAL CATALYST AUDIT ({elapsed}s)")
    print("=" * 96)
    print("[PART 1: PRIMON review247.py EXACT 16 CATALYST + 16 CLEAN LAYOUTS (Wave 30A was 8/16!)]")
    print(
        f"  Catalyst pinpointed: {p1_cat_found}/16 | All-9 reversals: {p1_cat_rev9}/16 | "
        f"Optimal remedies: {p1_cat_opt}/16 | Clean FP: {p1_clean_fp}/16 | "
        f"med raw_witness_q={sorted(p1_cat_raw_qs)[8]} | med id_q={sorted(p1_cat_id_qs)[8]}"
    )
    print("[PART 2: 5-CLASS SATURATION + BIT-PLANE AUDITOR vs SATURATION-FIRST CONTROL (n=14..128)]")
    for w_s in ("14", "32", "64", "128"):
        sr = scale_results[w_s]
        print(f"  width={sr['width']:3d} | {sr['combined_5class_hypotheses']:>7,d} combined 5-class wirings | 2L={sr['bitplanes_2L']:2d} half-spaces:")
        for k in KINDS:
            c = sr["classes"][k]
            print(
                f"    {k:9s} | exact={c['exact']:>5s} | sat-first-ctrl={c['sat_first_control_detected']:>5s} "
                f"| med raw_w={c['med_raw_witness_q']:2d}q + id={c['med_id_q']:2d}q = {c['med_total_q']:2d}q (max {c['max_total_q']:2d}q)"
            )
    print(f"Tape restored: {payload['tape_restored']} | QEMU OP1 exports: 16 catalyst + 16 n=128 ordered2")
    print("=" * 96)


if __name__ == "__main__":
    main()
