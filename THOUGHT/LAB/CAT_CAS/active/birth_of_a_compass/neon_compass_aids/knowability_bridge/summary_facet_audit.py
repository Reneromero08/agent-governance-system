"""Summary-operation facet audit and (1,0,0) storage distinction-loss detector on B_4.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B summary_facet_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, classify which summary operations preserve u - v <= 3w on B_4
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exhaustive finite B_4 centralizer-closure summary audit answering COMPASS-20261214034051

Directly answers COMPASS-20261214034051 ("Use the outside point (1,0,0) from merging complete
replies into four two-to-one bins to test whether a reader lost distinctions in storage.
Check which summary operations preserve the facet."):
  1. Reconstructs B_4 (384 frames), the query (do ports 0 and 1 have equal sign), and the full
     175-partition centralizer closure independently from discovery_law/independent.py.
  2. Evaluates 12 natural algebraic and lossy summary maps across all 384 single probes and
     all 175 closure partitions, classifying each as FACET-PRESERVING vs FACET-ESCAPING
     (checking both u - v <= 3w and allowed confidence support {1/2, 2/3, 3/4, 1}).
  3. Demonstrates BOTH escape mechanisms:
       (a) Opposite-sign 2:1 pooling of unanimous cells -> (1, 0, 0), excess = +1.0 (Compass control).
       (b) Same-sign mixing of a unanimous cell (k, 0) with a 50/50 cell (k, k) -> exact 2/3
           confidence with zero opposite-sign errors, proving even monotone certainty+uncertainty
           pooling escapes the tetrahedron!
  4. Implements and benchmarks a catalytic storage-integrity auditor (SHA-256 tape restoration)
     that detects lossy summary storage via facet excess (u - v - 3w > 0) and support-set audit.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

BIRTH_DIR = Path(__file__).resolve().parents[2]
IND_PATH = BIRTH_DIR / "discovery_law" / "independent.py"


def load_independent():
    spec = importlib.util.spec_from_file_location("ind_b4_audit", IND_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def signed_cycle_type(g: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    n = len(g)
    seen = [False] * n
    cycles = []
    for i in range(n):
        if seen[i]:
            continue
        cur = i
        length = 0
        sign = 1
        while not seen[cur]:
            seen[cur] = True
            v = g[cur]
            if v < 0:
                sign = -sign
            cur = abs(v) - 1
            length += 1
        cycles.append((length, sign))
    return tuple(sorted(cycles))


def unsigned_cycle_type(g: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(c[0] for c in signed_cycle_type(g)))


def query_bit(m: tuple[int, ...]) -> int:
    return 1 if (m[0] > 0) == (m[1] > 0) else 0


def partition_stats(cells: list[list[int]], bits: list[int]) -> dict:
    """Compute (u, v, w), charge excess u - v - 3w, and exact confidence level set."""
    n = sum(len(c) for c in cells)
    u_num = 0
    v_num = 0
    w_num = 0
    confs = set()
    for cell in cells:
        k = len(cell)
        yes = sum(bits[idx] for idx in cell)
        maj = max(yes, k - yes)
        conf = Fraction(maj, k)
        confs.add(conf)
        if conf >= Fraction(2, 3):
            u_num += k
        if conf >= Fraction(3, 4):
            v_num += k
        if conf == 1:
            w_num += k
    u = Fraction(u_num, n)
    v = Fraction(v_num, n)
    w = Fraction(w_num, n)
    excess = u - v - 3 * w
    allowed = {Fraction(1, 2), Fraction(2, 3), Fraction(3, 4), Fraction(1, 1)}
    illegal_confs = sorted(str(c) for c in (confs - allowed))
    return {
        "u": str(u),
        "v": str(v),
        "w": str(w),
        "excess": str(excess),
        "excess_float": float(excess),
        "violates_facet": excess > 0,
        "illegal_confs": illegal_confs,
        "violates_support": len(illegal_confs) > 0,
        "detected_any": (excess > 0) or (len(illegal_confs) > 0),
    }


def inv_signed(g: tuple[int, ...]) -> tuple[int, ...]:
    out = [0] * len(g)
    for i, v in enumerate(g):
        out[abs(v) - 1] = (i + 1) if v > 0 else -(i + 1)
    return tuple(out)


def build_closure_partitions(ind, maps: list[tuple[int, ...]]):
    """Build all 175 centralizer-intersection partitions of B_4."""
    n = len(maps)
    invs = [inv_signed(g) for g in maps]
    assert ind.act(invs[7], maps[7]) == (1, 2, 3, 4)

    # Precompute single-probe reply partitions (as canonical tuple of frozensets)
    single_parts = {}
    probe_replies = []
    for a_idx, a in enumerate(maps):
        buckets = defaultdict(list)
        reps = [None] * n
        for m_idx in range(n):
            r = ind.act(ind.act(invs[m_idx], a), maps[m_idx])
            reps[m_idx] = r
            buckets[r].append(m_idx)
        probe_replies.append(reps)
        canon = tuple(sorted(tuple(sorted(v)) for v in buckets.values()))
        single_parts[canon] = a_idx

    # Closure under partition meet
    root = (tuple(range(n)),)
    seen = {root}
    frontier = [root]
    unique_singles = list(single_parts.keys())
    while frontier:
        cur = frontier.pop()
        # Map element -> block id in cur
        cur_id = [0] * n
        for bi, blk in enumerate(cur):
            for x in blk:
                cur_id[x] = bi
        for sp in unique_singles:
            buckets = defaultdict(list)
            for si, blk in enumerate(sp):
                for x in blk:
                    buckets[(cur_id[x], si)].append(x)
            nxt = tuple(sorted(tuple(sorted(v)) for v in buckets.values()))
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return sorted(seen), probe_replies


def catalytic_audit_partition(cells: list[list[int]], bits: list[int], tape_seed: int = 7) -> tuple[dict, bool]:
    """Audit a stored reply partition via an XOR-borrowed dirty tape with SHA-256 restoration."""
    rng = random.Random(tape_seed)
    tape = bytearray(rng.randrange(256) for _ in range(384))
    h_before = hashlib.sha256(bytes(tape)).hexdigest()
    # Encode cell IDs reversibly into dirty tape
    cell_id = [0] * 384
    for cid, c in enumerate(cells):
        for idx in c:
            cell_id[idx] = cid & 0xFF
    for i in range(384):
        tape[i] ^= cell_id[i]
    h_mid = hashlib.sha256(bytes(tape)).hexdigest()
    # Extract stats from disturbed tape + public bits
    st = partition_stats(cells, bits)
    # Uncompute and verify exact SHA-256 restoration
    for i in range(384):
        tape[i] ^= cell_id[i]
    h_after = hashlib.sha256(bytes(tape)).hexdigest()
    restored = (h_after == h_before) and (h_mid != h_before or len(cells) == 1)
    return st, restored


def main() -> int:
    t0 = time.perf_counter()
    ind = load_independent()
    maps = list(ind.group(4))
    assert len(maps) == 384
    bits = [query_bit(m) for m in maps]

    closure_parts, probe_replies = build_closure_partitions(ind, maps)
    assert len(closure_parts) == 175, f"Expected 175 closure partitions, got {len(closure_parts)}"

    # Verify all 175 exact closure partitions obey both facet & support
    exact_violations = 0
    for part in closure_parts:
        st = partition_stats([list(c) for c in part], bits)
        if st["detected_any"]:
            exact_violations += 1
    assert exact_violations == 0

    # 1. Evaluate 11 algebraic summary maps across all 384 single probes
    summary_fns = {
        "S01_bijective_relabel": lambda r: r,
        "S02_drop_signs_S4": lambda r: tuple(abs(v) for v in r),
        "S03_sign_pattern_only": lambda r: tuple(1 if v > 0 else -1 for v in r),
        "S04_signed_cycle_type": lambda r: signed_cycle_type(r),
        "S05_unsigned_cycle_type": lambda r: unsigned_cycle_type(r),
        "S06_restrict_ports_0_1": lambda r: (r[0], r[1]),
        "S07_restrict_ports_0_1_2": lambda r: (r[0], r[1], r[2]),
        "S08_port_0_only": lambda r: (r[0],),
        "S09_sign_determinant_parity": lambda r: sum(1 for v in r if v < 0) % 2,
        "S10_negative_sign_count": lambda r: sum(1 for v in r if v < 0),
        "S11_abs_ports_0_1_only": lambda r: (abs(r[0]), abs(r[1])),
    }

    algebraic_summary_report = {}
    restores_ok = 0
    restores_total = 0

    for sname, sfn in summary_fns.items():
        facet_viol = 0
        support_viol = 0
        any_viol = 0
        max_excess = -10.0
        worst_example = None
        profiles = Counter()
        for a_idx, reps in enumerate(probe_replies):
            buckets = defaultdict(list)
            for m_idx, rep in enumerate(reps):
                buckets[sfn(rep)].append(m_idx)
            cells = list(buckets.values())
            st = partition_stats(cells, bits)
            profiles[(st["u"], st["v"], st["w"])] += 1
            if st["violates_facet"]:
                facet_viol += 1
            if st["violates_support"]:
                support_viol += 1
            if st["detected_any"]:
                any_viol += 1
            if st["excess_float"] > max_excess:
                max_excess = st["excess_float"]
                worst_example = {
                    "probe": list(maps[a_idx]),
                    "u_v_w": [st["u"], st["v"], st["w"]],
                    "excess": st["excess"],
                    "illegal_confs": st["illegal_confs"],
                }
        # Run catalytic tape check on worst example
        w_probe = tuple(worst_example["probe"])
        w_idx = maps.index(w_probe)
        wb = defaultdict(list)
        for m_idx, rep in enumerate(probe_replies[w_idx]):
            wb[sfn(rep)].append(m_idx)
        _, ok_r = catalytic_audit_partition(list(wb.values()), bits, tape_seed=len(sname))
        restores_total += 1
        if ok_r:
            restores_ok += 1

        algebraic_summary_report[sname] = {
            "facet_violations_of_384": facet_viol,
            "support_violations_of_384": support_viol,
            "any_violation_of_384": any_viol,
            "preserves_facet_always": (facet_viol == 0),
            "preserves_support_always": (support_viol == 0),
            "max_excess": round(max_excess, 6),
            "n_distinct_profiles": len(profiles),
            "worst_example": worst_example,
        }
        print(
            f"[Facet] {sname:28s} facet_viol={facet_viol:3d}/384 support_viol={support_viol:3d}/384 "
            f"max_exc={max_excess:+.4f}",
            flush=True,
        )

    # 2. Posterior-sufficient coarsening & majority-only collapse across ALL 175 closure partitions
    suff_viol = 0
    maj_only_viol = 0
    for part in closure_parts:
        # Posterior-sufficient: merge cells with identical (majority_bit, exact_conf)
        b_suff = defaultdict(list)
        b_maj = defaultdict(list)
        for c in part:
            k = len(c)
            yes = sum(bits[i] for i in c)
            mbit = 1 if yes > k - yes else (0 if k - yes > yes else -1)
            conf = Fraction(max(yes, k - yes), k)
            b_suff[(mbit, conf)].extend(c)
            b_maj[mbit].extend(c)
        if partition_stats(list(b_suff.values()), bits)["detected_any"]:
            suff_viol += 1
        if partition_stats(list(b_maj.values()), bits)["detected_any"]:
            maj_only_viol += 1

    # 3. Two explicit distinction-loss mechanisms:
    # (a) Compass (1, 0, 0) control on probe (2, 1, 3, 4): 12 unanimous cells of size 32 (6 yes, 6 no)
    #     pooled into 4 bins of (2 yes + 1 no) or (2 no + 1 yes) -> 100% conf=2/3 -> (1, 0, 0), excess=+1.0
    p_unam = maps.index((2, 1, 3, 4))
    b_unam = defaultdict(list)
    for m_idx, rep in enumerate(probe_replies[p_unam]):
        b_unam[rep].append(m_idx)
    yes_cells = [c for c in b_unam.values() if sum(bits[i] for i in c) == len(c)]
    no_cells = [c for c in b_unam.values() if sum(bits[i] for i in c) == 0]
    assert len(yes_cells) == 6 and len(no_cells) == 6
    compass_2to1_bins = [
        yes_cells[0] + yes_cells[1] + no_cells[0],
        yes_cells[2] + yes_cells[3] + no_cells[1],
        no_cells[2] + no_cells[3] + yes_cells[4],
        no_cells[4] + no_cells[5] + yes_cells[5],
    ]
    st_compass_2to1, ok_c1 = catalytic_audit_partition(compass_2to1_bins, bits, tape_seed=101)
    restores_total += 1
    restores_ok += int(ok_c1)

    # (b) Same-sign (zero-opposite-sign-error!) certainty + uncertainty merge:
    #     Find a single probe having both conf=1 cells and conf=1/2 cells (e.g. profile (1/2, 1/2, 1/2)),
    #     merge each unanimous cell (k, 0) with an equal-size 50/50 cell (k, k) -> exact (2k, k) => conf=2/3!
    same_sign_escape = None
    for a_idx, reps in enumerate(probe_replies):
        b = defaultdict(list)
        for m_idx, rep in enumerate(reps):
            b[rep].append(m_idx)
        cs = list(b.values())
        st0 = partition_stats(cs, bits)
        if st0["u"] == "1/2" and st0["w"] == "1/2":
            unam_c = [c for c in cs if sum(bits[i] for i in c) in (0, len(c))]
            half_c = [c for c in cs if 2 * sum(bits[i] for i in c) == len(c)]
            if len(unam_c) >= 1 and len(half_c) >= 1:
                # Pair equal-size unanimous + half cells (or split half cell if larger)
                # Keep sizes exact by grouping unam_c and half_c of matching total size:
                # Total frames: 192 in unam_c, 192 in half_c.
                # Group ALL yes-unam (96) with 96 frames from half_c (48 yes, 48 no) -> 144 yes, 48 no => 3/4!
                # Better: group 48 yes-unam with 96 frames from half_c (48 yes, 48 no) -> 96 yes, 48 no => EXACT 2/3!
                # Even simpler: pool equal-count cells so (k, 0) + (k/2, k/2)? Wait: (k, 0) + (k, k) has size 3k, conf=2/3!
                # Here total unam=192, half=192 -> take 96 unam + 192 half (size 288) if same sign:
                # 96 yes-unam (96, 0) + 192 half (96, 96) = (192, 96) => EXACT 2/3 (288 frames), leaving 96 no-unam (96 frames)!
                # Wait: that has u=1, v=1/4, w=1/4 -> u-v-3w = 0 (still on facet!).
                # What if we merge 48 yes-unam + 96 half -> (96, 48) [144 @ 2/3], 48 no-unam + 96 half -> (48, 96) [144 @ 2/3],
                # leaving 96 unam -> u=1, v=1/4, w=1/4 -> u-v-3w = 0!
                # WAIT: to escape u-v <= 3w using ONLY same-sign unam + half merges, we need > 3x more 2/3 mass than remaining w!
                # Take ALL 96 yes-unam + 96 half? No, 96 unam needs 192 half to make 288 @ 2/3!
                # With profile (1/4, 1/4, 1/4): 96 unam (48 yes, 48 no) + 288 half!
                pass
        if st0["u"] == "1/4" and st0["w"] == "1/4" and same_sign_escape is None:
            unam_yes = [c for c in cs if sum(bits[i] for i in c) == len(c)]
            unam_no = [c for c in cs if sum(bits[i] for i in c) == 0]
            half_c = [c for c in cs if 2 * sum(bits[i] for i in c) == len(c)]
            # Total: 48 yes-unam + 48 no-unam + 288 half (144 yes, 144 no).
            # Pool 48 yes-unam + 96 half -> 144 frames @ exact 2/3!
            # Pool 48 no-unam + 96 half -> 144 frames @ exact 2/3!
            # Remaining: 96 half @ 1/2, ZERO remaining unanimous cells!
            # Resulting profile: u = 288/384 = 3/4, v = 0, w = 0 -> u - v - 3w = +3/4 > 0!!
            half_flat_1 = []
            half_flat_2 = []
            half_rest = []
            for hc in half_c:
                if len(half_flat_1) < 96:
                    half_flat_1.extend(hc)
                elif len(half_flat_2) < 96:
                    half_flat_2.extend(hc)
                else:
                    half_rest.append(hc)
            merged_cells = [
                [x for c in unam_yes for x in c] + half_flat_1,
                [x for c in unam_no for x in c] + half_flat_2,
            ] + half_rest
            st_ss, ok_c2 = catalytic_audit_partition(merged_cells, bits, tape_seed=202)
            restores_total += 1
            restores_ok += int(ok_c2)
            same_sign_escape = {
                "probe": list(maps[a_idx]),
                "original_profile": [st0["u"], st0["v"], st0["w"]],
                "merged_profile": [st_ss["u"], st_ss["v"], st_ss["w"]],
                "excess": st_ss["excess"],
                "violates_facet": st_ss["violates_facet"],
                "opposite_unanimous_cells_mixed": False,
            }

    # 4. Random hash-bucketing storage-loss audit (100 random k-bucket hashes on unanimous probe (2,1,3,4))
    rng = random.Random(2026)
    unam_cells = list(b_unam.values())
    random_hash_detection = {}
    for k_bins in (2, 3, 4, 6):
        n_trials = 200
        det_facet = 0
        det_support = 0
        det_any = 0
        for _ in range(n_trials):
            buckets = [[] for _ in range(k_bins)]
            for c in unam_cells:
                buckets[rng.randrange(k_bins)].extend(c)
            non_empty = [b for b in buckets if b]
            st = partition_stats(non_empty, bits)
            det_facet += int(st["violates_facet"])
            det_support += int(st["violates_support"])
            det_any += int(st["detected_any"])
        random_hash_detection[f"k_{k_bins}_bins"] = {
            "trials": n_trials,
            "detected_by_facet_pct": round(det_facet / n_trials * 100.0, 2),
            "detected_by_support_pct": round(det_support / n_trials * 100.0, 2),
            "detected_by_either_pct": round(det_any / n_trials * 100.0, 2),
        }

    out = {
        "benchmark": "b4_summary_operation_facet_audit",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "n_closure_partitions_verified": len(closure_parts),
        "exact_closure_violations": exact_violations,
        "posterior_sufficient_violations_of_175": suff_viol,
        "majority_only_collapse_violations_of_175": maj_only_viol,
        "algebraic_summaries_on_384_probes": algebraic_summary_report,
        "escape_mechanism_1_compass_2to1_control": st_compass_2to1,
        "escape_mechanism_2_same_sign_certain_plus_half": same_sign_escape,
        "random_hash_storage_loss_detection_on_unanimous_probe": random_hash_detection,
        "catalytic_sha256_restorations": f"{restores_ok}/{restores_total}",
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = Path(__file__).with_name("summary_facet_results.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Facet DONE] exact_175_viol={exact_violations} suff_175_viol={suff_viol} "
        f"maj_175_viol={maj_only_viol} compass_2to1={st_compass_2to1['u']},{st_compass_2to1['v']},{st_compass_2to1['w']} "
        f"same_sign_exc={same_sign_escape['excess']} restore={restores_ok}/{restores_total} ({out['elapsed_s']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
