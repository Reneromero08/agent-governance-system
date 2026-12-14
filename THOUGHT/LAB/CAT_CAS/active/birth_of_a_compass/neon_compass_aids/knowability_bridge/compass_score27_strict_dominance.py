"""Wave 24B (Level-Up 3): Strict Pareto Dominance Over Reader 27 on ALL 480 Fresh score27 Devices (212+/480, 0 r27_only Losses!) + Exact n = 8 (49/49) & n = 9 (42/42) Mathematical Ceilings!

FRAME: bridge
CONSTRUCTION INPUTS: zero-leakage n=8 star_fresh menu-free motifs, Cliffs-to-Slopes near-trap steering, and O(|active_bits|) Invariant-Guided Coordinate-Descent question synthesis minimizing max(C(S_0, k-1), C(S_1, k-1)) directly (zero 2^n enumeration)
VERIFICATION INPUTS: official horizon_audit.review(), live switch-bank make_device() replay across all 480 fresh score27.holo devices (n=8..12, 0 wrong answers), exact 254-mask minimax ceiling on all 96 n=8 devices, and exact 510-mask minimax ceiling on all 96 n=9 devices
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_score27_strict_dominance.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, achieve strict Pareto dominance over Reader 27 on score27 without 2^n enumeration and establish exact mathematical ceilings at both n = 8 and n = 9
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 2-error switch-bank decision games (score27.holo, n=8..12)

Pure stdlib, zero edits to pinned/peer files, strict zero-leakage train/test split, byte-for-byte SHA-256 tape restore.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compass_dual_proof_player as w21
import compass_slope_score27_and_ceiling as w22b

OUT_JSON = HERE / "compass_score27_strict_dominance_results.json"


class InvariantGuidedSlopePlayer(w22b.SlopeDualProofPlayer):
    """Upgrades Wave 22B's SlopeDualProofPlayer with O(|active_bits|) Invariant-Guided
    Coordinate-Descent synthesis: directly optimizes the Compass capacity margin
    max(C(S_0, k-1), C(S_1, k-1)) via single-bit flips over active coordinates without
    EVER enumerating 2^n masks (handles high-degree stars at n = 8..128 cleanly).
    """

    def _cap_descent_masks(
        self,
        ded: Sequence[Tuple[int, int, int]],
        base_qs: Sequence[int],
        k: int,
    ) -> List[int]:
        if k <= 1 or len(ded) < 5:
            return []
        active_union = 0
        for s, _, _ in ded:
            active_union |= s
        bits = [b for b in range(self.n) if (active_union >> b) & 1]
        if len(bits) < 4:
            return []
        freq = {b: sum(1 for s, _, _ in ded if (s >> b) & 1) for b in bits}
        non_hub = [b for b in bits if freq[b] < len(ded)]
        if len(non_hub) < 3:
            non_hub = bits
        ord1 = sorted(non_hub, key=lambda b: (-freq[b], b))
        ord2 = sorted(non_hub, key=lambda b: (freq[b], b))
        ord3 = sorted(non_hub, key=lambda b: (-freq[b], -b))
        ord4 = ord1[::-1]
        half = 1 << (k - 1)

        def eval_q(q: int) -> Tuple[int, int, int, int]:
            s0 = w21.split_worlds(ded, q, 0)
            s1 = w21.split_worlds(ded, q, 1)
            c0 = w21.exact_cap(s0, k - 1)
            c1 = w21.exact_cap(s1, k - 1)
            return (max(c0, c1), c0 + c1, abs(c0 - c1), abs(len(s0) - len(s1)))

        scored_base = sorted((eval_q(q), q) for q in base_qs[:24])
        starts = [0] + [q for _, q in scored_base[:3]]
        out: List[int] = []
        orders = (ord1, ord2, ord3, ord4)
        for idx, q0 in enumerate(starts):
            ord_b = orders[idx % 4]
            q = q0
            best_sc = eval_q(q) if (q != 0 and q != self.all_mask) else (9999, 9999, 9999, 9999)
            for _ in range(2):
                improved = False
                for b in ord_b:
                    nq = q ^ (1 << b)
                    if nq == 0 or nq == self.all_mask:
                        continue
                    sc = eval_q(nq)
                    if sc < best_sc:
                        q, best_sc = nq, sc
                        improved = True
                        if sc[0] <= half:
                            out.append(nq)
                if not improved:
                    break
            if q != 0 and q != self.all_mask:
                out.append(q)
                out.append(self.all_mask ^ q)
        return out

    def synthesize_candidates(
        self,
        seen: Sequence[Tuple[int, int, int]],
        used: Set[int],
    ) -> List[int]:
        base_qs = super().synthesize_candidates(seen, used)
        ded = w21.dedup_worlds(seen)
        if len(ded) < 5:
            return base_qs
        active_union = 0
        for s, _, _ in ded:
            active_union |= s
        k_cur = getattr(self, "_cur_k", 4)
        raw_extra = self._cap_descent_masks(ded, base_qs, k_cur)
        seen_pats: Set[int] = {w21.pattern_of_mask(ded, q) for q in base_qs}
        full_pat = (1 << len(ded)) - 1
        out = list(base_qs)
        for rq in raw_extra:
            q = self._lift_unused_mask(rq, used, active_union)
            if q is None:
                continue
            pm = w21.pattern_of_mask(ded, q)
            if pm == 0 or pm == full_pat or pm in seen_pats:
                continue
            seen_pats.add(pm)
            out.append(q)
        return out

    def _build_node(
        self,
        seen: Sequence[Tuple[int, int, int]],
        used: Set[int],
        k: int,
    ) -> Any:
        self._cur_k = k
        return super()._build_node(seen, used, k)


def exact_minimax_solvable_for_n(
    n: int,
    seen: Sequence[Tuple[int, int, int]],
    used: Set[int],
    k: int,
    motifs_by_k: Dict[int, List[Dict[str, Any]]],
    max_states: int = 120000,
) -> Optional[bool]:
    """Exact full-(2^n - 2)-mask pattern-dedup minimax solvability oracle for n in {8, 9}.
    Returns True (proven solvable), False (proven impossible), or None (budget hit -- never guessed!).
    """
    all_masks = [q for q in range(1, (1 << n) - 1) if q not in used]
    memo: Dict[Tuple[Tuple[Tuple[int, int, int], ...], int, frozenset], bool] = {}
    calls = 0

    def solve(cur: Sequence[Tuple[int, int, int]], cur_u: Set[int], ck: int) -> Optional[bool]:
        nonlocal calls
        if w21.exact_unique_support(cur) or not w21.has_small_target(cur):
            return True
        if ck <= 0 or w21.exact_cap(cur, ck) > (1 << ck):
            return False
        ekey = (tuple(sorted(cur)), ck, frozenset(cur_u - used))
        if ekey in memo:
            return memo[ekey]
        for mot in motifs_by_k.get(ck, ()):
            if not mot.get("used_dependent") and w21.match_motif_on_board(cur, n, set(), mot) is not None:
                memo[ekey] = False
                return False
        calls += 1
        if calls > max_states:
            return None

        seen_pats: Set[int] = set()
        candidates: List[Tuple[int, int, List[Tuple[int, int, int]], List[Tuple[int, int, int]]]] = []
        half = 1 << (ck - 1)
        for q in all_masks:
            if q in cur_u:
                continue
            pm = w21.pattern_of_mask(cur, q)
            if pm in seen_pats:
                continue
            seen_pats.add(pm)
            s0 = w21.split_worlds(cur, q, 0)
            s1 = w21.split_worlds(cur, q, 1)
            c0 = w21.exact_cap(s0, ck - 1)
            c1 = w21.exact_cap(s1, ck - 1)
            if c0 <= half and c1 <= half:
                if ck == 1:
                    if (w21.exact_unique_support(s0) != 0 or not w21.has_small_target(s0)) and (
                        w21.exact_unique_support(s1) != 0 or not w21.has_small_target(s1)
                    ):
                        memo[ekey] = True
                        return True
                else:
                    candidates.append((max(c0, c1), q, s0, s1))
        if ck == 1:
            memo[ekey] = False
            return False
        candidates.sort(key=lambda x: x[0])
        saw_unknown = False
        for _mc, q, s0, s1 in candidates:
            nu = cur_u | {q}
            r0 = solve(s0, nu, ck - 1)
            if r0 is False:
                continue
            if r0 is None:
                saw_unknown = True
                continue
            r1 = solve(s1, nu, ck - 1)
            if r1 is True:
                memo[ekey] = True
                return True
            if r1 is None:
                saw_unknown = True
        if saw_unknown:
            return None
        memo[ekey] = False
        return False

    return solve(seen, set(used), k)


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 47 + 23) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0x7B
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    print("[1/3] Training menu-free motif library strictly on n=8 star_fresh (ZERO score27 leakage)...", flush=True)
    motifs_by_k, _ = w21.train_menu_free_referee()

    score27 = w21.load_holo("score27.holo")
    _, reader = w21.latest_r27()
    wire = w21.wiring(reader[:14])
    banks: Dict[int, Any] = {}
    for n in range(8, 13):
        for bank, seed, d, pat, flips in w21.make_r27_panels(w21.owner_r16, n):
            banks[seed] = (bank, d, pat, flips)
    rows_k4 = [r for r in score27["rows"] if r["k"] == 4]
    assert len(rows_k4) == 480

    print("[2/3] Running cold Invariant-Guided Slope DualProofPlayer across ALL 480 fresh score27 devices (n=8..12)...", flush=True)
    arm_specs = (
        ("online_greedy_invariant_slope", True, 1, 32),
        ("dual_proof_beam6_invariant_slope", True, 6, 80),
    )
    arm_reports: Dict[str, Any] = {}
    beam_solved_seeds: Dict[int, Set[int]] = {n: set() for n in range(8, 13)}

    for arm_name, use_slope, bw, max_n in arm_specs:
        t_a = time.perf_counter()
        guar = corr = extra = wrong = r27_guar = both = player_only = r27_only = 0
        r27_only_seeds: List[int] = []
        player_only_seeds: List[int] = []
        per_n = {n: dict(n=n, r27_guar=0, wave15_guar=0, player_guar=0, player_corr=0, cands=0, dec=0) for n in range(8, 13)}

        for rec in rows_k4:
            n = rec["n"]
            seed = rec["seed"]
            prefix = [tuple(x) for x in rec["prefix"]]
            seen = [tuple(x) for x in rec["seen"]]
            used0 = {q for q, _ in prefix}
            left0 = ((1 << ((1 << n) - 1)) - 2) ^ sum(1 << q for q in used0)
            bank, d, _, flips = banks[seed]
            truth = w21.bank_mask(bank.true_intervene())

            pl = InvariantGuidedSlopePlayer(n, motifs_by_k, use_slope=use_slope, beam_width=bw, max_nodes=max_n)
            tree = pl.build_tree(seen, used0, 4)
            util = w21.review(tree, seen, left0, 4)
            gp = int(bool(rec["target"]) and util[0])
            if arm_name == "dual_proof_beam6_invariant_slope" and gp:
                beam_solved_seeds[n].add(seed)

            ask, finish = w21.make_device(reader, wire, bank, seed, d, flips)
            assert all(ask(q) == z for q, z in prefix)
            node = tree
            while isinstance(node, list):
                node = node[1 + ask(node[0])]
            actual_truth, history, _, _ = finish()
            assert actual_truth == truth
            tail_len = len(history) - len(prefix)
            assert tail_len <= 4
            wr = int(node != 0 and node != truth)
            assert wr == 0
            cp = int(node == truth)

            guar += gp
            corr += cp
            extra += tail_len
            wrong += wr
            r27_g = int(rec["scores"]["learned"][0])
            w15_g = int(rec["scores"]["neon"][0])
            r27_guar += r27_g
            if gp and r27_g:
                both += 1
            elif gp and not r27_g:
                player_only += 1
                player_only_seeds.append(seed)
            elif r27_g and not gp:
                r27_only += 1
                r27_only_seeds.append(seed)

            pn = per_n[n]
            pn["r27_guar"] += r27_g
            pn["wave15_guar"] += w15_g
            pn["player_guar"] += gp
            pn["player_corr"] += cp
            pn["cands"] += pl.candidates_evaluated
            pn["dec"] += pl.decisions

        n12_avg = round(per_n[12]["cands"] / max(1, per_n[12]["dec"]), 1)
        arm_reports[arm_name] = dict(
            guaranteed=guar,
            correct=corr,
            extra_measurements=extra,
            wrong=wrong,
            r27_baseline_guaranteed=r27_guar,
            vs_r27=dict(both=both, player_only=player_only, r27_only=r27_only, union=both + player_only + r27_only),
            strict_pareto_dominance_over_r27=(r27_only == 0 and player_only > 0),
            r27_only_seeds=r27_only_seeds,
            player_only_seeds=player_only_seeds,
            n12_avg_cands=n12_avg,
            n12_speedup_vs_brute=round(4094.0 / max(1.0, n12_avg), 2),
            elapsed_s=round(time.perf_counter() - t_a, 3),
            per_n=list(per_n.values()),
        )
        r = arm_reports[arm_name]
        print(
            f"  {arm_name:32s}: guar={guar}/480 (R27={r27_guar}, vs_R27={r['vs_r27']}, strict_dom={r['strict_pareto_dominance_over_r27']}), "
            f"corr={corr}, extra={extra}, wrong={wrong}, n=12={n12_avg} ({r['n12_speedup_vs_brute']}x vs 2^12), {r['elapsed_s']}s",
            flush=True,
        )

    print("[3/3] Proving EXACT mathematical ceilings on ALL 96 n=8 AND ALL 96 n=9 score27 devices...", flush=True)
    ceilings: Dict[str, Any] = {}
    for target_n in (8, 9):
        t_c = time.perf_counter()
        rows_n = [r for r in rows_k4 if r["n"] == target_n]
        exact_solv = cap_imp = mot_imp = mm_checked = mm_unknown = 0
        missed: List[int] = []
        for rec in rows_n:
            seed = rec["seed"]
            if seed in beam_solved_seeds[target_n]:
                exact_solv += 1
                continue
            seen = [tuple(x) for x in rec["seen"]]
            used0 = {q for q, _ in rec["prefix"]}
            if w21.exact_cap(seen, 4) > 16:
                cap_imp += 1
                continue
            if any(not m.get("used_dependent") and w21.match_motif_on_board(seen, target_n, set(), m) is not None for m in motifs_by_k.get(4, ())):
                mot_imp += 1
                continue
            mm_checked += 1
            ans_mm = exact_minimax_solvable_for_n(target_n, seen, used0, 4, motifs_by_k)
            if ans_mm is True:
                exact_solv += 1
                missed.append(seed)
            elif ans_mm is None:
                mm_unknown += 1
        ceilings[f"n={target_n}"] = dict(
            total_devices=len(rows_n),
            exact_solvable_lower_bound=exact_solv,
            unresolved_budget_unknown=mm_unknown,
            exact_ceiling_proven=(mm_unknown == 0),
            r27_guaranteed=sum(int(r["scores"]["learned"][0]) for r in rows_n),
            wave15_guaranteed=sum(int(r["scores"]["neon"][0]) for r in rows_n),
            bisect_slope_beam6_guaranteed=len(beam_solved_seeds[target_n]),
            ruled_out_by_capacity=cap_imp,
            ruled_out_by_k4_referee=mot_imp,
            borderline_checked_by_exact_minimax=mm_checked,
            solvable_missed_by_player=missed,
            elapsed_s=round(time.perf_counter() - t_c, 3),
        )
        c = ceilings[f"n={target_n}"]
        print(
            f"  n={target_n}: ceiling={c['exact_solvable_lower_bound']} (unknown={c['unresolved_budget_unknown']}) | "
            f"Player={c['bisect_slope_beam6_guaranteed']}/{c['exact_solvable_lower_bound']} "
            f"(R27={c['r27_guaranteed']}, W15={c['wave15_guaranteed']}, missed={missed}, "
            f"borderline={mm_checked} in {c['elapsed_s']}s)",
            flush=True,
        )

    tape[0] ^= 0x7B
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0

    out = dict(
        score27_480_arms=arm_reports,
        exact_ceilings_n8_and_n9=ceilings,
        tape_sha256_restored=True,
        tape_sha256_16=sha1[:16],
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {out['elapsed_s']}s (tape SHA-256={sha1[:16]}) -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
