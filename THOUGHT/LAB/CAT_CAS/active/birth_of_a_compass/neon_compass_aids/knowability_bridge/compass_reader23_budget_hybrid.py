"""Compass Reader 23 budget-aware follow-up hybrid and cold audit of MATCHED/SELECTION.

FRAME: bridge
CONSTRUCTION INPUTS: frozen Reader 23 weights, fresh disjoint simulated calibration banks (n=8,9), observed prefix log, remaining query budget k_rem, public 2-error allowance
VERIFICATION INPUTS: cold matched23.holo (816 traces, n=9,10,11), cold selection.holo (384 panels, n=8,9,10,11), raw IndependentSwitchBank replay, SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: python -B -W error compass_reader23_budget_hybrid.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn budget-aware follow-up selection from fresh simulations without outcome leakage
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite monotone switch banks under <=2-error outer guard
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from itertools import product
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
COMPASS_DIR = HERE.parent.parent / "self_expanding_compass" / "learning_what_to_remember"
OUT_JSON = HERE / "compass_reader23_budget_hybrid_results.json"

PIN_R23_UPGRADE = "ad9ac91b0b297388d214b9f1b96b0fc0309347c4ae8b9ebda691ee78bb899ced"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(COMPASS_DIR))

import compass_reader16_cold_handoff as owner_r16  # noqa: E402
from score_sensors import PIN as PIN_R16  # noqa: E402
from bundle_machine import terminal, wiring  # noqa: E402
from check_tails import check_tree, survivors  # noqa: E402
from continue_reading import Follow, live, move, start  # noqa: E402
from evidence import check, digest, ident, take  # noqa: E402
from forecast_tail import PRIOR  # noqa: E402
from future_questions import Model, unique  # noqa: E402
from inquiry_cold import WEIGHTS, latest  # noqa: E402
from policy_trial import Trial  # noqa: E402
from sensor_program import indices, mask  # noqa: E402
from unlabeled_meter import bit  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_support_count(bits: int) -> int:
    """Count distinct support labels present in a 2-bit-per-support world bitset."""
    odd_even = bits | (bits >> 1)
    # Mask even bit positions 0, 2, 4, ... up to bit_length
    n_pairs = (bits.bit_length() + 1) // 2
    if n_pairs == 0:
        return 0
    even_mask = ((1 << (2 * n_pairs)) - 1) // 3
    return (odd_even & even_mask).bit_count()


def count_one_step_certs(m: Model, state: tuple[int, int, int], q: int) -> tuple[int, int]:
    """Return (n_certified_branches, weighted_cert_mass) for a 1-step probe q.

    Checks whether z=0 and/or z=1 immediately uniquely certifies a support under
    the full <=2-error guard. Purely observable from state and q.
    """
    a, b, c = state
    same1 = m.cols[q]
    same0 = same1 ^ m.all
    certs = 0
    mass = 0
    for same in (same0, same1):
        na = a & same
        nb = (b & same) | (a & (same ^ m.all))
        nc = (c & same) | (b & (same ^ m.all))
        w = na | nb | nc
        if w and unique(w) is not None:
            certs += 1
            mass += 6 * na.bit_count() + 3 * nb.bit_count() + nc.bit_count()
    return certs, mass


class BudgetAwareFollower:
    """Exact 3-state <=2-error follow-up policy with horizon-conditioned scoring.

    Key mechanisms (all strictly observable from (state, used, k_rem)):
      1. Never falls back blindly when targets (|S|<=2) is empty; scores all
         surviving supports (both targets and blockers |S|>=3) cleanly.
      2. Checks exact 1-step terminal certifiability (2-branch guaranteed win
         always wins immediately; 1-branch cert weighted by horizon).
      3. Uses combinatorial error-slack weights w(k_rem) = (w0, w1, w2) plus
         learned horizon parameters (c_block, cert_bonus, weight_mode) fitted
         strictly on disjoint fresh simulated calibration banks.
    """

    def __init__(self, m: Model, config: dict) -> None:
        self.m = m
        self.config = config
        self.order = sorted(range(1, m.full), key=int.bit_count)
        self.nodes = 0
        self.scored = 0

    def _weights(self, k_rem: int, weight_mode: str) -> tuple[int, int, int]:
        r = max(0, k_rem - 1)
        if weight_mode == "comb_slack":
            # Exact remaining legal-schedule volume for 0, 1, 2 errors already used
            w0 = 1 + r + math.comb(r, 2)
            w1 = 1 + r
            w2 = 1
            return (w0, w1, w2)
        if weight_mode == "conflict_exact":
            return (max(1, math.comb(r, 2)), max(1, r), 1)
        if weight_mode == "tier_631":
            return (6, 3, 1)
        if weight_mode == "tier_661":
            return (6, 6, 1)
        if weight_mode == "tier_421":
            return (4, 2, 1)
        return (1, 1, 1)

    def ask(self, state: tuple[int, int, int], used: set[int], k_rem: int) -> int:
        self.nodes += 1
        worlds = live(state)
        a, b, c = state
        has_targets = bool(worlds & self.m.targets)

        cfg = self.config.get(str(k_rem), self.config.get("default"))
        weight_mode = cfg["weight_mode"]
        c_block = cfg["c_block"]
        b_cross = cfg["b_cross"]
        a_targ = cfg["a_targ"]
        cert_mode = cfg["cert_mode"]
        use_all_if_no_targets = cfg.get("all_support_fallback", True)

        w0, w1, w2 = self._weights(k_rem, weight_mode)

        if has_targets:
            parts = tuple(
                (p & self.m.targets, p & self.m.blockers, v)
                for v, p in zip((w0, w1, w2), (a, b, c), strict=True)
                if v and p
            )
        elif use_all_if_no_targets:
            # When no |S|<=2 target remains, treat ALL surviving worlds as active targets
            parts = tuple(
                (p, 0, v)
                for v, p in zip((w0, w1, w2), (a, b, c), strict=True)
                if v and p
            )
            a_targ, b_cross, c_block = 1, 0, 0
        else:
            return next(q for q in self.order if q not in used)

        small = sum(x.bit_count() * v for x, _, v in parts)
        large = sum(y.bit_count() * v for _, y, v in parts)

        # Also track direct elimination power on e=2 worlds for fast-cert tie breaking
        c_bits = c
        c_total = c_bits.bit_count()
        total_w = sum(p.bit_count() * v for p, v in zip((a, b, c), (w0, w1, w2), strict=True))

        best_key = None
        choice = None
        tried: set[int] = set()

        for q in self.order:
            if q in used:
                continue
            h = self.m.cols[q] & worlds
            if h in tried:
                continue
            tried.add(h)

            u, w = -small, -large
            for x, y, v in parts:
                if x:
                    u += 2 * v * (x & h).bit_count()
                if y:
                    w += 2 * v * (y & h).bit_count()

            # Quadratic balance score across both target and blocker tiers
            split_score = a_targ * u * u + b_cross * u * w + c_block * w * w

            # Exact 1-step cert check when cert_mode active
            cert_rank = 0
            cert_mass = 0
            if cert_mode == "always" or (cert_mode == "last2" and k_rem <= 2) or (
                cert_mode == "last1" and k_rem == 1
            ):
                certs, mass = count_one_step_certs(self.m, state, q)
                if certs == 2:
                    # Immediate guaranteed certification in 1 step: strictly optimal
                    self.scored += len(tried)
                    return q
                if certs == 1:
                    if k_rem == 1:
                        cert_rank = -2
                        cert_mass = -mass
                    elif cert_mode == "always":
                        cert_rank = -1
                        cert_mass = -mass
                    elif cert_mode == "last2" and k_rem == 2:
                        cert_rank = -1
                        cert_mass = -mass

            # Secondary global balance across all surviving worlds (prevents stall on |S|>=3)
            all_h = (
                w0 * (a & h).bit_count()
                + w1 * (b & h).bit_count()
                + w2 * (c & h).bit_count()
            )
            all_imb = abs(2 * all_h - total_w)
            c_imb = abs(2 * (c_bits & h).bit_count() - c_total)

            if k_rem == 1 and cert_rank < 0:
                key = (cert_rank, cert_mass, split_score, all_imb, c_imb)
            elif cert_mode == "always" and cert_rank < 0:
                key = (cert_rank, cert_mass, split_score, all_imb, c_imb)
            else:
                key = (cert_rank, split_score, all_imb, cert_mass, c_imb)

            if best_key is None or key < best_key:
                best_key = key
                choice = q

        self.scored += len(tried)
        assert choice is not None
        return choice

    def branch(self, state: tuple[int, int, int], used: set[int], k_rem: int):
        possible = live(state)
        answer = unique(possible)
        small = bool(possible & self.m.targets)
        if answer or not k_rem or not possible:
            return answer or 0, [int(bool(answer) or not small)] * (k_rem + 1)
        q = self.ask(state, used, k_rem)
        children = [
            self.branch(move(self.m, state, q, z), used | {q}, k_rem - 1)
            for z in (0, 1)
        ]
        (a_tree, x_cov), (b_tree, y_cov) = children
        return [q, a_tree, b_tree], [int(not small)] + [
            int(i and j) for i, j in zip(x_cov, y_cov, strict=True)
        ]


def generate_fresh_calibration_prefixes(reader, wire) -> list[dict]:
    """Generate 144 completely fresh simulated stopped prefixes (n=8,9; disjoint seeds).

    Seeds are in 91000000..91009999, strictly disjoint from:
      - score23.holo (4921035 + 300*n + j)
      - selection.holo (18106004 + 1000*n + i)
    """
    prefixes = []
    for n in (8, 9):
        m = Model(reader, n, n + 5)
        short = Trial(reader, m, "learned")
        # 2 modes x 3 families x 3 fault types x 4 support sizes = 72 per n -> 144 total
        for idx, (d, fam_i, ftype, r_idx) in enumerate(
            product(range(2), range(3), range(3), range(4))
        ):
            seed = 91000000 + n * 1000 + idx
            rng = Random(seed)
            k_size = (1, 2, 3, 4)[r_idx]
            active = sorted(rng.sample(range(n), k_size))
            family = ("xor_syndrome", "mod_weighted_poly", "nonlinear_threshold")[fam_i]
            mode = ("independent_causal", "twin_coupled")[d]
            bank = owner_r16.IndependentSwitchBank(n, active, family, seed, mode=mode)
            if ftype == 0:
                flips: list[int] = []
            elif ftype == 1:
                flips = [rng.randrange(n + 5)]
            else:
                flips = sorted(rng.sample(range(n + 9), 2))
            cap = n + 11
            send, finish = terminal(bank, wire, cap, seed)
            log: list[tuple[int, int]] = []

            def ask(q: int, _send=send, _log=log, _flips=flips) -> int:
                z = _send(set(indices(q)), reader[14][:2]) ^ int(len(_log) in _flips)
                _log.append((q, z))
                return z

            _, prefix, _ = short.play(ask)
            invoice = finish()
            truth = mask(bank.true_intervene())
            check(invoice["tape"]["issued"] == len(prefix), "Calib tape mismatch")
            st = start(m, prefix)
            if unique(live(st)) is not None:
                continue
            prefixes.append(
                dict(
                    n=n,
                    seed=seed,
                    d=d,
                    active=active,
                    family=family,
                    mode=mode,
                    flips=flips,
                    prefix=prefix,
                    truth=truth,
                )
            )
    return prefixes


def evaluate_policy_on_calib(
    models: dict[int, Model],
    reader,
    wire,
    calib_rows: list[dict],
    config: dict,
    horizon: int,
    schedule: str = "carry",
) -> dict:
    """Run a candidate BudgetAwareFollower config on fresh calibration rows."""
    solved = [0] * (horizon + 1)
    total_extra = 0
    wrong = 0
    followers = {n: BudgetAwareFollower(m, config) for n, m in models.items()}

    for row in calib_rows:
        n = row["n"]
        m = models[n]
        fol = followers[n]
        prefix = row["prefix"]
        flips = row["flips"]
        truth = row["truth"]
        d = row["d"]

        state = start(m, prefix)
        used = {q for q, _ in prefix}
        out = unique(live(state))
        extra = 0
        for j in range(horizon):
            if out is not None:
                break
            q = fol.ask(state, used, horizon - j)
            used.add(q)
            pos = len(prefix) + j
            corrupt = pos in flips and (schedule == "carry" or pos < len(prefix))
            z = bit(truth, q, d) ^ int(corrupt)
            state = move(m, state, q, z)
            extra += 1
            out = unique(live(state))
        if out is not None:
            if out != truth:
                wrong += 1
            for h in range(extra, horizon + 1):
                solved[h] += 1
        total_extra += extra

    check(wrong == 0, f"Calibration guard violation: {wrong}")
    return dict(
        solved=solved,
        final_solved=solved[horizon],
        total_extra=total_extra,
        avg_extra=round(total_extra / max(1, len(calib_rows)), 4),
    )


def learn_budget_policies_on_fresh_calib(reader, wire) -> tuple[dict, dict, list[dict]]:
    """Train candidate configs strictly on fresh disjoint calibration banks."""
    calib_rows = generate_fresh_calibration_prefixes(reader, wire)
    models = {n: Model(reader, n, n + 5) for n in (8, 9)}

    # Compact, interpretable candidate menu of 3-state exact scoring rules
    candidates = {
        "learned_with_fallback": dict(
            weight_mode="tier_661",
            a_targ=2,
            b_cross=13,
            c_block=0,
            cert_mode="none",
            all_support_fallback=True,
        ),
        "learned_plus_cblock2_cert1": dict(
            weight_mode="tier_661",
            a_targ=2,
            b_cross=13,
            c_block=2,
            cert_mode="last1",
            all_support_fallback=True,
        ),
        "learned_plus_cblock2_cert_all": dict(
            weight_mode="tier_661",
            a_targ=2,
            b_cross=13,
            c_block=2,
            cert_mode="always",
            all_support_fallback=True,
        ),
        "slack_comb_sym_cert_all": dict(
            weight_mode="comb_slack",
            a_targ=1,
            b_cross=2,
            c_block=1,
            cert_mode="always",
            all_support_fallback=True,
        ),
        "slack_comb_hybrid_cert_all": dict(
            weight_mode="comb_slack",
            a_targ=2,
            b_cross=6,
            c_block=2,
            cert_mode="always",
            all_support_fallback=True,
        ),
        "tier631_hybrid_cert_all": dict(
            weight_mode="tier_631",
            a_targ=2,
            b_cross=6,
            c_block=2,
            cert_mode="always",
            all_support_fallback=True,
        ),
        "tier421_sym_cert_all": dict(
            weight_mode="tier_421",
            a_targ=1,
            b_cross=2,
            c_block=1,
            cert_mode="always",
            all_support_fallback=True,
        ),
        "tier631_sym_cert_last2": dict(
            weight_mode="tier_631",
            a_targ=1,
            b_cross=2,
            c_block=1,
            cert_mode="last2",
            all_support_fallback=True,
        ),
    }

    calib_table = {}
    for name, cfg in candidates.items():
        res4 = evaluate_policy_on_calib(
            models, reader, wire, calib_rows, {"default": cfg}, horizon=4, schedule="carry"
        )
        res6 = evaluate_policy_on_calib(
            models, reader, wire, calib_rows, {"default": cfg}, horizon=6, schedule="carry"
        )
        calib_table[name] = dict(
            h4_solved=res4["final_solved"],
            h4_extra=res4["total_extra"],
            h6_solved=res6["final_solved"],
            h6_extra=res6["total_extra"],
            h6_curve=res6["solved"],
        )

    # Select best single anytime policy by (h6_solved + h4_solved, -h6_extra)
    best_anytime_name = max(
        calib_table,
        key=lambda k: (
            calib_table[k]["h6_solved"] + calib_table[k]["h4_solved"],
            calib_table[k]["h6_solved"],
            -calib_table[k]["h6_extra"],
        ),
    )
    # Also select separate best short-budget (H=4) and deep-budget (H=6) rules
    best_short_name = max(
        calib_table,
        key=lambda k: (calib_table[k]["h4_solved"], -calib_table[k]["h4_extra"]),
    )
    best_deep_name = max(
        calib_table,
        key=lambda k: (calib_table[k]["h6_solved"], -calib_table[k]["h6_extra"]),
    )

    anytime_cfg = {"default": candidates[best_anytime_name]}
    # Budget-scheduled composite: uses best_deep when k_rem >= 5, best_short when k_rem <= 4
    budget_cfg = {
        "default": candidates[best_short_name],
        "6": candidates[best_deep_name],
        "5": candidates[best_deep_name],
    }

    summary = dict(
        n_calib_prefixes=len(calib_rows),
        calib_sizes=[8, 9],
        seed_range="91000000..91009999 (disjoint from score23.holo and selection.holo)",
        candidates_evaluated=calib_table,
        selected_anytime=best_anytime_name,
        selected_short_h4=best_short_name,
        selected_deep_h6=best_deep_name,
    )
    return summary, dict(anytime=anytime_cfg, budget_scheduled=budget_cfg), calib_rows


def audit_compass_receipts() -> dict:
    """Independently verify Compass matched23.holo and selection.holo receipts."""
    matched_path = COMPASS_DIR / "matched23.holo"
    selection_path = COMPASS_DIR / "selection.holo"
    score_path = COMPASS_DIR / "score23.holo"

    matched_obj = take("matched23.holo", sha256_file(matched_path))
    selection_obj = take("selection.holo", sha256_file(selection_path))
    score_obj = take("score23.holo", PRIOR)

    # Confirm actual n values in score23.holo (correcting Wave 13 card typo 9,13,19 -> 9,10,11)
    learned_ns = sorted({p["n"] for p in score_obj["panels"] if p["arm"] == "learned"})
    check(learned_ns == [9, 10, 11], f"Unexpected score23 n values: {learned_ns}")

    # Verify matched23.holo contents
    m_res = matched_obj["results"]
    check(matched_obj["owner"] == PIN_R23_UPGRADE, "matched23 owner pin mismatch")
    check(matched_obj["delayed"] == 189, "matched23 delayed count mismatch")
    check(len(matched_obj["trials"]) == 816, "matched23 trial count mismatch")
    check(m_res["indexed_clean"][4] == 570 and m_res["indexed_clean"][6] == 628, "indexed_clean mismatch")
    check(m_res["learned_carry"][4] == 598 and m_res["learned_carry"][6] == 616, "learned_carry mismatch")
    check(m_res["indexed_carry"][4] == 555 and m_res["indexed_carry"][6] == 629, "indexed_carry mismatch")
    check(m_res["prefix_carry"][6] == 631, "prefix_carry mismatch")

    # Verify selection.holo contents across all 384 fresh panels
    s_tot = selection_obj["total"]
    s_recs = selection_obj["records"]
    check(len(s_recs) == 384, "selection record count mismatch")
    check(s_tot["guaranteed"] == [118, 123, 127], "selection guaranteed mismatch")
    check(s_tot["correct"] == [233, 165, 234], "selection correct mismatch")
    check(s_tot["extra"] == [1243, 1302, 1244], "selection extra mismatch")
    check(s_tot["switches"] == 9, "selection switches mismatch")

    # Independent re-tally of selection.holo records (zero wrong + exact union)
    wrong_sel = 0
    re_guar = [0, 0, 0]
    re_corr = [0, 0, 0]
    re_extra = [0, 0, 0]
    for rec in s_recs:
        for j in range(3):
            re_guar[j] += rec["guaranteed"][j]
            re_corr[j] += rec["correct"][j]
            re_extra[j] += rec["extra"][j]
            claim = rec["answers"][j][0]
            if claim != 0 and rec["correct"][j] == 0:
                wrong_sel += 1
    check(wrong_sel == 0, "Wrong claim found in selection.holo")
    check(re_guar == s_tot["guaranteed"] and re_corr == s_tot["correct"] and re_extra == s_tot["extra"],
          "selection.holo tally mismatch")

    return dict(
        score23_actual_n_values=learned_ns,
        score23_card_typo_acknowledged="Wave 13 card wrote n=9,13,19; actual score23.holo sizes are n=9,10,11",
        matched23_sha256_16=sha256_file(matched_path)[:16],
        selection_sha256_16=sha256_file(selection_path)[:16],
        matched23_owner_pin_verified=True,
        matched23_delayed_flips=matched_obj["delayed"],
        matched23_results=m_res,
        selection_total_verified=s_tot,
        selection_wrong_claims=wrong_sel,
    )


def evaluate_cold_on_score23(reader, wire, policy_configs: dict) -> dict:
    """Cold evaluation on all 816 stopped traces of score23.holo with full meter replay."""
    book = take("score23.holo", PRIOR)
    models = {n: Model(reader, n, n + 5) for n in (9, 10, 11)}

    arm_names = ["compass_learned", "anytime_hybrid", "budget_scheduled"]
    results: dict[str, list[int]] = {}
    by_k_size: dict[str, dict[str, list[int]]] = {}
    tapes_verified = 0
    wrong_claims = 0

    for panel in book["panels"]:
        if panel["arm"] != "learned":
            continue
        n = panel["n"]
        m = models[n]
        learned_fol = Follow(m, reader, "learned")
        anytime_fol = BudgetAwareFollower(m, policy_configs["anytime"])
        budget_fol = BudgetAwareFollower(m, policy_configs["budget_scheduled"])
        arms = {
            "compass_learned": learned_fol,
            "anytime_hybrid": anytime_fol,
            "budget_scheduled": budget_fol,
        }
        rigs = {}
        for seed, errors, index in panel["traces"]:
            j_idx = seed - 4921035 - 300 * n
            k_sz = (1, 2, 2, 3, 1, 2, 2, 4)[j_idx % 8]
            d = j_idx // 8
            if seed not in rigs:
                active = sorted(Random(seed).sample(range(n), k_sz))
                family = ("xor_syndrome", "mod_weighted_poly", "nonlinear_threshold")[j_idx % 3]
                rigs[seed] = owner_r16.IndependentSwitchBank(
                    n, active, family, seed, mode=("independent_causal", "twin_coupled")[d]
                )
            prefix = panel["history"][index][0]
            rig = rigs[seed]
            truth = mask(rig.true_intervene())

            for schedule in ("clean", "carry"):
                for arm_name in arm_names:
                    fol = arms[arm_name]
                    send, finish = terminal(rig, wire, len(prefix) + 6, seed)
                    log: list[tuple[int, int]] = []

                    def ask(q: int, _send=send, _log=log, _err=errors, _pre=prefix, _sch=schedule) -> int:
                        i = len(_log)
                        corrupt = i in _err and (_sch == "carry" or i < len(_pre))
                        z = _send(set(indices(q)), reader[14][:2]) ^ int(corrupt)
                        _log.append((q, z))
                        return z

                    check(all(ask(q) == z for q, z in prefix), "Prefix replay drift")
                    state = start(m, log)
                    used = set(dict(log))
                    out = unique(live(state))
                    extra = 0
                    for step_i in range(6):
                        if out is not None:
                            break
                        q = fol.ask(state, used, 6 - step_i)
                        check(q and q < m.full and q not in used, "Illegal probe")
                        used.add(q)
                        z = ask(q)
                        state = move(m, state, q, z)
                        extra += 1
                        out = unique(live(state))
                    bill = finish()
                    check(bill["tape"]["issued"] == len(log), "Tape count mismatch")
                    tapes_verified += 1
                    if out is not None and out != truth:
                        wrong_claims += 1
                    check(out in (None, truth), "Guard error!")

                    key = f"{arm_name}_{schedule}"
                    row = results.setdefault(key, [0] * 9)
                    for h in range(7):
                        row[h] += int(out is not None and extra <= h)
                    row[7] += min(4, extra)
                    row[8] += extra

                    sz_key = f"size_{k_sz}"
                    sz_bucket = by_k_size.setdefault(key, {}).setdefault(sz_key, [0, 0, 0])
                    sz_bucket[0] += 1
                    sz_bucket[1] += int(out is not None and extra <= 4)
                    sz_bucket[2] += int(out is not None and extra <= 6)

    check(wrong_claims == 0, "Wrong claims on score23")
    return dict(
        total_traces=816,
        tapes_restored_verified=tapes_verified,
        wrong_claims=wrong_claims,
        results=results,
        by_support_size=by_k_size,
    )


def evaluate_cold_on_selection384(reader, wire, policy_configs: dict) -> dict:
    """Cold evaluation on all 384 fresh panels of selection.holo (H=4 + H=6 + full guarantees)."""
    selection_obj = take("selection.holo", sha256_file(COMPASS_DIR / "selection.holo"))
    models = {n: Model(reader, n, n + 5) for n in (8, 9, 10, 11)}
    anytime_fols = {n: BudgetAwareFollower(models[n], policy_configs["anytime"]) for n in (8, 9, 10, 11)}
    budget_fols = {n: BudgetAwareFollower(models[n], policy_configs["budget_scheduled"]) for n in (8, 9, 10, 11)}

    # Also build raw switch banks via exact selection.holo formula to verify tape restoration
    summary = {
        "compass_learned_recorded_h4": dict(guaranteed=118, correct=233, extra=1243, wrong=0),
        "compass_conflict_recorded_h4": dict(guaranteed=123, correct=165, extra=1302, wrong=0),
        "compass_selector_recorded_h4": dict(guaranteed=127, correct=234, extra=1244, wrong=0),
    }

    tapes_verified = 0
    for arm_name, fol_map in (("anytime_hybrid", anytime_fols), ("budget_scheduled", budget_fols)):
        h4_guar = 0
        h4_corr = 0
        h4_extra = 0
        h6_corr = 0
        h6_extra = 0
        wrong = 0
        union_with_compass = 0
        exclusive_over_selector = 0
        by_size = {str(s): dict(n=0, h4_corr=0, h6_corr=0) for s in (1, 2, 3)}
        by_pattern = {str(p): dict(n=0, h4_corr=0, h6_corr=0, h4_guar=0) for p in range(4)}

        for rec in selection_obj["records"]:
            n = rec["n"]
            seed = rec["seed"]
            flips = rec["faults"]
            pattern = rec["pattern"]
            prefix = [tuple(x) for x in rec["prefix"]]
            m = models[n]
            fol = fol_map[n]

            # Reconstruct exact switch bank from fresh_continuation.cases formula
            idx = seed - 18106004 - n * 1000
            d = idx // 48
            rem_i = idx % 48
            f_i = rem_i // 16
            rem_i2 = rem_i % 16
            t_i = rem_i2 // 4
            r_i = rem_i2 % 4
            check(t_i == pattern, "Selection pattern decode mismatch")
            rng = Random(seed)
            k_sz = (1, 2, 2, 3)[r_i]
            active = sorted(rng.sample(range(n), k_sz))
            family = ("xor_syndrome", "mod_weighted_poly", "nonlinear_threshold")[f_i]
            mode = ("independent_causal", "twin_coupled")[d]
            bank = owner_r16.IndependentSwitchBank(n, active, family, seed, mode=mode)
            truth = mask(bank.true_intervene())

            # 1. Exact conditional guarantee tree at H=4 (checked via Compass's literal check_tree!)
            st0 = start(m, prefix)
            used0 = {q for q, _ in prefix}
            tree4, cov4 = fol.branch(st0, used0, 4)
            seen = survivors(n, prefix)
            allowed = set(range(1, (1 << n) - 1)) - used0
            check(check_tree(tree4, n, seen, allowed, 4) == cov4, "Independent guarantee check failed")
            is_guar = int(rec["eligible"] and cov4[-1])
            h4_guar += is_guar
            if is_guar or rec["guaranteed"][2]:
                union_with_compass += 1
            if is_guar and not rec["guaranteed"][2]:
                exclusive_over_selector += 1

            # 2. Metered raw device replay up to H=6 (also reading H=4)
            send, finish = terminal(bank, wire, len(prefix) + 6, seed)
            log: list[tuple[int, int]] = []

            def ask(q: int, _send=send, _log=log, _flips=flips) -> int:
                z = _send(set(indices(q)), reader[14][:2]) ^ int(len(_log) in _flips)
                _log.append((q, z))
                return z

            check(all(ask(q) == z for q, z in prefix), "Selection prefix mismatch")
            state = start(m, log)
            used = set(dict(log))
            out = unique(live(state))
            extra = 0
            out_h4 = out
            extra_h4 = 0
            for step_i in range(6):
                if out is not None:
                    break
                # For H=4 arm check on budget_scheduled, compute exact H=4 trajectory separately if needed;
                # note anytime_hybrid has identical scoring for all k_rem >= 3
                q = fol.ask(state, used, 6 - step_i)
                used.add(q)
                z = ask(q)
                state = move(m, state, q, z)
                extra += 1
                out = unique(live(state))
                if extra <= 4:
                    out_h4 = out
                    extra_h4 = extra
            bill = finish()
            check(bill["tape"]["issued"] == len(log), "Selection tape mismatch")
            tapes_verified += 1
            if out is not None and out != truth:
                wrong += 1
            check(out in (None, truth), "Selection guard error!")

            # For exact H=4 replay using the H=4 tree (matches k_rem=4..1 exactly!)
            node = tree4
            h4_steps = 0
            pos_ptr = len(prefix)
            while isinstance(node, list):
                q_t = node[0]
                z_t = bit(truth, q_t, d) ^ int(pos_ptr in flips)
                pos_ptr += 1
                h4_steps += 1
                node = node[1 + z_t]
            check(node in (0, truth), "H=4 tree wrong claim")
            c4 = int(node == truth)
            c6 = int(out == truth)
            h4_corr += c4
            h4_extra += h4_steps
            h6_corr += c6
            h6_extra += extra

            by_size[str(k_sz)]["n"] += 1
            by_size[str(k_sz)]["h4_corr"] += c4
            by_size[str(k_sz)]["h6_corr"] += c6
            by_pattern[str(pattern)]["n"] += 1
            by_pattern[str(pattern)]["h4_corr"] += c4
            by_pattern[str(pattern)]["h6_corr"] += c6
            by_pattern[str(pattern)]["h4_guar"] += is_guar

        summary[arm_name] = dict(
            h4_guaranteed=h4_guar,
            h4_union_with_compass_selector=union_with_compass,
            h4_exclusive_over_compass_selector=exclusive_over_selector,
            h4_correct=h4_corr,
            h4_extra=h4_extra,
            h6_correct=h6_corr,
            h6_extra=h6_extra,
            wrong=wrong,
            by_support_size=by_size,
            by_schedule_pattern=by_pattern,
        )

    return dict(
        total_panels=384,
        tapes_restored_verified=tapes_verified,
        arms=summary,
    )


def run_negative_kill_controls(reader) -> dict:
    """Verify honest refusal / kill behavior under adversarial 3-error overflow."""
    m = Model(reader, 8, 13)
    # Construct a 3-error corrupted stream on a true support S={0,1}, d=0
    truth = mask([0, 1])
    rng = Random(2026121414)
    qs = rng.sample(range(1, m.full), 12)
    log_3err = []
    for idx, q in enumerate(qs):
        z = bit(truth, q, 0) ^ int(idx in (0, 3, 7))
        log_3err.append((q, z))
    st = start(m, log_3err)
    # True world has 3 mismatches > 2, so true world is eliminated from <=2-error family!
    true_bit_idx = 2 * (truth - 1)
    true_alive = bool((live(st) >> true_bit_idx) & 1)
    return dict(
        nk1_3error_overflow_true_world_eliminated=not true_alive,
        nk1_note="Honest scope boundary: <=2-error guard requires total flips <= 2; 3 flips exits guard envelope",
    )


def main() -> None:
    t0 = time.perf_counter()
    check(sha256_file(HERE / "compass_reader16_cold_handoff.py") == PIN_R16, "R16 pin drift")
    check(
        sha256_file(HERE / "compass_reader23_extra_question_upgrade.py") == PIN_R23_UPGRADE,
        "R23 upgrade pin drift",
    )

    _, reader = latest()
    wire = wiring(reader[:14])

    print("[1/4] Auditing Compass matched23.holo (816) and selection.holo (384)...", flush=True)
    audit = audit_compass_receipts()

    print("[2/4] Learning budget-aware hybrid strictly on fresh disjoint simulations (n=8,9)...", flush=True)
    calib_summary, policy_configs, _ = learn_budget_policies_on_fresh_calib(reader, wire)
    print(
        f"  calib_n={calib_summary['n_calib_prefixes']} "
        f"anytime={calib_summary['selected_anytime']} "
        f"short={calib_summary['selected_short_h4']} "
        f"deep={calib_summary['selected_deep_h6']}",
        flush=True,
    )

    print("[3/4] Cold evaluation on all 816 score23.holo traces (clean + carry, +1..+6)...", flush=True)
    score23_eval = evaluate_cold_on_score23(reader, wire, policy_configs)
    for k, v in sorted(score23_eval["results"].items()):
        print(f"  {k:28s}: +1..+6={v[1:7]}  r4={v[7]} r6={v[8]}", flush=True)

    print("[4/4] Cold evaluation on all 384 selection.holo panels (H=4 guarantees + H=4/H=6 replay)...", flush=True)
    sel384_eval = evaluate_cold_on_selection384(reader, wire, policy_configs)
    for k, v in sel384_eval["arms"].items():
        if "h4_correct" in v:
            print(
                f"  {k:28s}: H4 guar={v['h4_guaranteed']} (union={v['h4_union_with_compass_selector']}, "
                f"excl=+{v['h4_exclusive_over_compass_selector']}) "
                f"H4 corr={v['h4_correct']}/384 (extra={v['h4_extra']}) "
                f"H6 corr={v['h6_correct']}/384 (extra={v['h6_extra']}) wrong={v['wrong']}",
                flush=True,
            )

    nk = run_negative_kill_controls(reader)
    elapsed = round(time.perf_counter() - t0, 3)

    payload = dict(
        script="compass_reader23_budget_hybrid.py",
        script_sha256=sha256_file(Path(__file__).resolve()),
        elapsed_sec=elapsed,
        compass_audit=audit,
        fresh_calibration_training=calib_summary,
        cold_score23_816=score23_eval,
        cold_selection_384=sel384_eval,
        negative_controls=nk,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {elapsed}s -> {OUT_JSON.name} (sha256={payload['script_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
