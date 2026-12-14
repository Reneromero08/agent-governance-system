"""Wave 22B: Cliffs-to-Slopes Near-Trap Compass on ALL 480 score27 Devices + Exact n = 8 Mathematical Ceiling!

FRAME: bridge
CONSTRUCTION INPUTS: menu-free n=8 star_fresh learned dead-end motifs (ZERO score27 training!), partial/embedded sub-trap slope scorer, exact k=1 cliff check, and zero-2^n constructive question synthesis
VERIFICATION INPUTS: official horizon_audit.review(), live switch-bank make_device() replay across all 480 fresh score27.holo devices (n=8..12), and exact 254-mask minimax ceiling on all 96 n=8 devices
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_slope_score27_and_ceiling.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn binary dead-end cliff motifs into a soft near-trap slope gradient without adding any human features, and measure the exact n=8 ceiling on score27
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

OUT_JSON = HERE / "compass_slope_score27_and_ceiling_results.json"


class SlopeDualProofPlayer(w21.DualProofPlayer):
    """Extends Wave 21's Zero-2^n DualProofPlayer by converting the EXACT SAME menu-free
    learned dead-end motifs into a soft Cliffs-to-Slopes near-trap danger gradient!

    Zero new human features:
      1. Hard cliff veto (existing): reject q if child at k-1 matches a learned (k-1)-motif.
      2. Exact k=1 cliff check: at k == 2, verify each child is genuinely solvable in 1 move!
      3. Soft slope (NEW): at child budget k_c = k - 1 >= 3, count how many layered learned
         (k_c - 1)-motifs ALREADY live inside the child board (steepest descent AWAY from
         forming loaded traps one ply before the cliff!).
    """

    def __init__(
        self,
        n: int,
        motifs_by_k: Dict[int, List[Dict[str, Any]]],
        use_slope: bool = True,
        beam_width: int = 1,
        max_nodes: int = 80,
    ) -> None:
        super().__init__(n, motifs_by_k, use_trap_veto=True, beam_width=beam_width, max_nodes=max_nodes)
        self.use_slope = use_slope
        self.slope_rerankings = 0
        self.k1_cliff_vetoes = 0
        self._slope_cache: Dict[Tuple[Tuple[Tuple[int, int, int], ...], int], int] = {}
        self._k1_ok_cache: Dict[Tuple[Tuple[int, int, int], ...], bool] = {}

    def _is_k1_solvable(self, seen: Sequence[Tuple[int, int, int]], used: Set[int]) -> bool:
        """Exact fast check whether `seen` has a 1-move guaranteed winning question."""
        if w21.exact_unique_support(seen) or not w21.has_small_target(seen):
            return True
        if w21.exact_cap(seen, 1) > 2:
            return False
        key = tuple(sorted(seen))
        cached = self._k1_ok_cache.get(key)
        if cached is not None:
            return cached
        cands = self.synthesize_candidates(seen, used)
        for q in cands:
            self.candidates_evaluated += 1
            s0 = w21.split_worlds(seen, q, 0)
            s1 = w21.split_worlds(seen, q, 1)
            if (w21.exact_unique_support(s0) != 0 or not w21.has_small_target(s0)) and (
                w21.exact_unique_support(s1) != 0 or not w21.has_small_target(s1)
            ):
                self._k1_ok_cache[key] = True
                return True
        self._k1_ok_cache[key] = False
        return False

    def embedded_subtrap_pressure(
        self,
        seen: Sequence[Tuple[int, int, int]],
        used: Set[int],
        k_child: int,
    ) -> int:
        """Count layered embedded (k_child - 1)-motifs already present inside `seen` (ZERO human features!)."""
        sub_k = k_child - 1
        mots = self.motifs_by_k.get(sub_k, ())
        if not mots or not seen or w21.exact_unique_support(seen) or not w21.has_small_target(seen):
            return 0
        key = (tuple(sorted(seen)), sub_k)
        cached = self._slope_cache.get(key)
        if cached is not None:
            return cached
        tot = 0
        for mot in mots:
            cur = list(seen)
            for _ in range(3):
                hit = w21.match_motif_on_board(cur, self.n, used, mot)
                if hit is None:
                    break
                tot += 1
                # Peel the highest-credit matched world to count layered overlapping traps
                peel = max(hit, key=lambda w: (w[2], -w[0].bit_count()))
                cur = [w for w in cur if w != peel]
        self._slope_cache[key] = tot
        return tot

    def solve_guaranteed(
        self,
        seen: Sequence[Tuple[int, int, int]],
        used: Set[int],
        k: int,
    ) -> Optional[Any]:
        ans = w21.exact_unique_support(seen)
        if ans or not seen:
            return ans
        if not w21.has_small_target(seen):
            return self._finish_refusal_tree(seen, used, k)
        if k <= 0 or w21.exact_cap(seen, k) > (1 << k):
            return None
        if self.nodes_used >= self.max_nodes:
            return None

        has_used_dep = any(m.get("used_dependent") for m in self.motifs_by_k.get(k, ()))
        fail_key = (tuple(sorted(seen)), k, frozenset(used) if has_used_dep else None)
        if fail_key in self._fail_cache:
            return None
        if self.find_active_trap(seen, used, k) is not None:
            self._fail_cache.add(fail_key)
            return None

        self.nodes_used += 1
        self.decisions += 1
        cands = self.synthesize_candidates(seen, used)

        if k == 1:
            for q in cands:
                self.candidates_evaluated += 1
                s0 = w21.split_worlds(seen, q, 0)
                s1 = w21.split_worlds(seen, q, 1)
                a0 = w21.exact_unique_support(s0)
                a1 = w21.exact_unique_support(s1)
                if (a0 != 0 or not w21.has_small_target(s0)) and (a1 != 0 or not w21.has_small_target(s1)):
                    return [q, a0, a1]
            self._fail_cache.add(fail_key)
            return None

        cap_ok: List[Tuple[Tuple[int, int, int, int], int, List[Tuple[int, int, int]], List[Tuple[int, int, int]]]] = []
        tried_qs: Set[int] = set()
        for q in cands:
            tried_qs.add(q)
            ok, sc, s0, s1 = self._cap_score(seen, q, k)
            if ok:
                cap_ok.append((sc, q, s0, s1))
        if not cap_ok and cands:
            cap_ok.extend(self._coord_ascent_boost(seen, used, cands, k))
            for _, rq, _, _ in cap_ok:
                tried_qs.add(rq)
        if not cap_ok:
            self._fail_cache.add(fail_key)
            return None
        cap_ok.sort(key=lambda item: item[0])

        width = 1 if self.beam_width == 1 else (self.beam_width if k >= 3 else max(self.beam_width, 6))
        # When slope is enabled, evaluate the top K_pool capacity-admissible candidates to pick the
        # gentlest slope away from loaded traps (still O(1) constant pool, ZERO 2^n scan!)
        pool_limit = min(len(cap_ok), 16 if self.use_slope else width * 3)

        admissible: List[Tuple[Any, int, List[Tuple[int, int, int]], List[Tuple[int, int, int]]]] = []
        vetoed_traps: List[Tuple[int, List[Tuple[int, int, int]]]] = []
        first_cap_q: Optional[int] = None

        for sc, q, s0, s1 in cap_ok:
            nu = used | {q}
            tr = self.find_active_trap(s0, nu, k - 1)
            if tr is None:
                tr = self.find_active_trap(s1, nu, k - 1)
            if tr is not None:
                self.trap_vetoes += 1
                if len(vetoed_traps) < 3:
                    vetoed_traps.append((q, tr[1]))
                continue

            if self.use_slope and k == 2:
                # Exact k=1 cliff check before committing to a k=2 move!
                if not (self._is_k1_solvable(s0, nu) and self._is_k1_solvable(s1, nu)):
                    self.k1_cliff_vetoes += 1
                    continue

            if first_cap_q is None:
                first_cap_q = q

            if self.use_slope and k >= 3:
                p0 = self.embedded_subtrap_pressure(s0, nu, k - 1)
                p1 = self.embedded_subtrap_pressure(s1, nu, k - 1)
                rank_key: Any = (max(p0, p1), p0 + p1, sc)
            else:
                rank_key = sc

            admissible.append((rank_key, q, s0, s1))
            if not self.use_slope and len(admissible) >= width:
                break
            if self.use_slope and len(admissible) >= pool_limit:
                break

        if vetoed_traps and len(admissible) < width:
            repair_cap_ok = []
            for bad_q, trap_w in vetoed_traps:
                for rq in self._synthesize_trap_repairs(bad_q, trap_w, seen, used):
                    if rq in tried_qs:
                        continue
                    tried_qs.add(rq)
                    self.trap_repairs_tried += 1
                    ok, sc, s0, s1 = self._cap_score(seen, rq, k)
                    if ok:
                        repair_cap_ok.append((sc, rq, s0, s1))
            repair_cap_ok.sort(key=lambda item: item[0])
            for sc, rq, s0, s1 in repair_cap_ok:
                nu = used | {rq}
                if self.find_active_trap(s0, nu, k - 1) is None and self.find_active_trap(s1, nu, k - 1) is None:
                    if self.use_slope and k == 2 and not (self._is_k1_solvable(s0, nu) and self._is_k1_solvable(s1, nu)):
                        continue
                    self.trap_repairs_succeeded += 1
                    if self.use_slope and k >= 3:
                        p0 = self.embedded_subtrap_pressure(s0, nu, k - 1)
                        p1 = self.embedded_subtrap_pressure(s1, nu, k - 1)
                        rank_key = (max(p0, p1), p0 + p1, sc)
                    else:
                        rank_key = sc
                    admissible.append((rank_key, rq, s0, s1))
                    if len(admissible) >= width:
                        break

        if not admissible:
            self._fail_cache.add(fail_key)
            return None

        admissible.sort(key=lambda item: item[0])
        if self.use_slope and first_cap_q is not None and admissible[0][1] != first_cap_q:
            self.slope_rerankings += 1

        for _rk, q, s0, s1 in admissible[:width]:
            nu = used | {q}
            left_tree = self.solve_guaranteed(s0, nu, k - 1)
            if left_tree is None:
                continue
            right_tree = self.solve_guaranteed(s1, nu, k - 1)
            if right_tree is None:
                continue
            return [q, left_tree, right_tree]

        self._fail_cache.add(fail_key)
        return None


def exact_n8_minimax_solvable(
    seen: Sequence[Tuple[int, int, int]],
    used: Set[int],
    k: int,
    motifs_by_k: Dict[int, List[Dict[str, Any]]],
) -> bool:
    """Exact full-254-mask minimax solvability oracle for n = 8, k <= 4 (proves TRUE mathematical ceiling!)."""
    all_masks = [q for q in range(1, 255) if q not in used]
    memo: Dict[Tuple[Tuple[Tuple[int, int, int], ...], int], bool] = {}

    def solve(cur: Sequence[Tuple[int, int, int]], cur_u: Set[int], ck: int) -> bool:
        if w21.exact_unique_support(cur) or not w21.has_small_target(cur):
            return True
        if ck <= 0 or w21.exact_cap(cur, ck) > (1 << ck):
            return False
        # Exact sound check: only cache on (cur, ck) -- sound for upper bound, wait: exact needs cur_u too if used matters.
        # On n=8 with only <=12 used masks, check exact with Pattern Dedup!
        key = (tuple(sorted(cur)), ck)
        # Note: if True without used constraint, wait -- only return cached False if cur_u is irrelevant!
        # Since all_masks excludes initial used0 and each depth removes at most 3 more masks,
        # include frozenset(cur_u - used) in cache key for 100% mathematical exactness!
        ekey = (key[0], ck, frozenset(cur_u - used))
        if ekey in memo:
            return memo[ekey]
        # Fast sound UNSAT screen using our certified replacement-sound motifs (0% false positive!)
        for mot in motifs_by_k.get(ck, ()):
            if not mot.get("used_dependent") and w21.match_motif_on_board(cur, 8, set(), mot) is not None:
                memo[ekey] = False
                return False

        # Group ALL unused masks in 1..254 by exact response pattern on cur (100% lossless!)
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
        for _mc, q, s0, s1 in candidates:
            nu = cur_u | {q}
            if solve(s0, nu, ck - 1) and solve(s1, nu, ck - 1):
                memo[ekey] = True
                return True
        memo[ekey] = False
        return False

    return solve(seen, set(used), k)


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 53 + 29) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0x6D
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

    print("[2/3] Running cold Cliffs-to-Slopes ablation across ALL 480 fresh score27 devices (n=8..12)...", flush=True)
    arm_specs = (
        ("online_greedy_baseline_cliff_only", False, 1, 32),
        ("online_greedy_WITH_slope", True, 1, 32),
        ("dual_proof_beam6_WITH_slope", True, 6, 80),
    )
    arm_reports: Dict[str, Any] = {}
    beam_solved_n8_seeds: Set[int] = set()

    for arm_name, use_slope, bw, max_n in arm_specs:
        t_a = time.perf_counter()
        guar = corr = extra = wrong = r27_guar = both = player_only = r27_only = 0
        tot_dec = tot_cands = tot_vet = tot_k1v = tot_rerank = 0
        per_n = {n: dict(n=n, r27_guar=0, player_guar=0, player_corr=0, cands=0, dec=0) for n in range(8, 13)}

        for rec in rows_k4:
            n = rec["n"]
            seed = rec["seed"]
            prefix = [tuple(x) for x in rec["prefix"]]
            seen = [tuple(x) for x in rec["seen"]]
            used0 = {q for q, _ in prefix}
            left0 = ((1 << ((1 << n) - 1)) - 2) ^ sum(1 << q for q in used0)
            bank, d, _, flips = banks[seed]
            truth = w21.bank_mask(bank.true_intervene())

            pl = SlopeDualProofPlayer(n, motifs_by_k, use_slope=use_slope, beam_width=bw, max_nodes=max_n)
            tree = pl.build_tree(seen, used0, 4)
            util = w21.review(tree, seen, left0, 4)
            gp = int(bool(rec["target"]) and util[0])
            if arm_name == "dual_proof_beam6_WITH_slope" and n == 8 and gp:
                beam_solved_n8_seeds.add(seed)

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
            r27_guar += r27_g
            if gp and r27_g:
                both += 1
            elif gp and not r27_g:
                player_only += 1
            elif r27_g and not gp:
                r27_only += 1

            tot_dec += pl.decisions
            tot_cands += pl.candidates_evaluated
            tot_vet += pl.trap_vetoes
            tot_k1v += pl.k1_cliff_vetoes
            tot_rerank += pl.slope_rerankings
            pn = per_n[n]
            pn["r27_guar"] += r27_g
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
            total_decisions=tot_dec,
            total_cands_eval=tot_cands,
            trap_vetoes=tot_vet,
            k1_cliff_vetoes=tot_k1v,
            slope_rerankings=tot_rerank,
            n12_avg_cands=n12_avg,
            n12_speedup_vs_brute=round(4094.0 / max(1.0, n12_avg), 2),
            elapsed_s=round(time.perf_counter() - t_a, 3),
            per_n=list(per_n.values()),
        )
        r = arm_reports[arm_name]
        print(
            f"  {arm_name:34s}: guar={r['guaranteed']}/480 (R27={r27_guar}, vs_R27={r['vs_r27']}), "
            f"corr={corr}, extra={extra}, wrong={wrong}, reranks={tot_rerank}, k1_vetoes={tot_k1v}, "
            f"n=12={n12_avg} ({r['n12_speedup_vs_brute']}x vs 2^12), {r['elapsed_s']}s",
            flush=True,
        )

    print("[3/3] Computing EXACT mathematical ceiling on all 96 n=8, k=4 score27 devices...", flush=True)
    t_c = time.perf_counter()
    rows_n8 = [r for r in rows_k4 if r["n"] == 8]
    exact_solvable = 0
    cap_impossible = 0
    motif_impossible = 0
    minimax_checked = 0
    missed_by_beam_n8: List[int] = []

    for rec in rows_n8:
        seed = rec["seed"]
        if seed in beam_solved_n8_seeds:
            exact_solvable += 1
            continue
        seen = [tuple(x) for x in rec["seen"]]
        used0 = {q for q, _ in rec["prefix"]}
        if w21.exact_cap(seen, 4) > 16:
            cap_impossible += 1
            continue
        if any(not m.get("used_dependent") and w21.match_motif_on_board(seen, 8, set(), m) is not None for m in motifs_by_k.get(4, ())):
            motif_impossible += 1
            continue
        minimax_checked += 1
        if exact_n8_minimax_solvable(seen, used0, 4, motifs_by_k):
            exact_solvable += 1
            missed_by_beam_n8.append(seed)

    ceiling_rep = dict(
        total_n8_devices=len(rows_n8),
        exact_mathematical_ceiling=exact_solvable,
        r27_n8_guaranteed=sum(int(r["scores"]["learned"][0]) for r in rows_n8),
        wave15_brute_n8_guaranteed=sum(int(r["scores"]["neon"][0]) for r in rows_n8),
        beam6_slope_n8_guaranteed=len(beam_solved_n8_seeds),
        greedy_baseline_n8_guaranteed=arm_reports["online_greedy_baseline_cliff_only"]["per_n"][0]["player_guar"],
        greedy_slope_n8_guaranteed=arm_reports["online_greedy_WITH_slope"]["per_n"][0]["player_guar"],
        proving_breakdown=dict(
            solved_directly_by_beam=len(beam_solved_n8_seeds),
            ruled_out_by_capacity=cap_impossible,
            ruled_out_by_learned_k4_motif=motif_impossible,
            verified_by_exact_254mask_minimax=minimax_checked,
        ),
        solvable_seeds_missed_by_beam6_n8=missed_by_beam_n8,
        elapsed_s=round(time.perf_counter() - t_c, 3),
    )
    print(
        f"  EXACT n=8 ceiling = {exact_solvable}/96! Beam6+Slope = {len(beam_solved_n8_seeds)}/{exact_solvable} "
        f"(R27={ceiling_rep['r27_n8_guaranteed']}, Wave15={ceiling_rep['wave15_brute_n8_guaranteed']}, "
        f"missed={missed_by_beam_n8}, checked {minimax_checked} borderline boards in {ceiling_rep['elapsed_s']}s)",
        flush=True,
    )

    tape[0] ^= 0x6D
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0

    out = dict(
        score27_480_arms=arm_reports,
        score27_n8_exact_ceiling=ceiling_rep,
        tape_sha256_restored=True,
        tape_sha256_16=sha1[:16],
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {out['elapsed_s']}s (tape SHA-256={sha1[:16]}) -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
