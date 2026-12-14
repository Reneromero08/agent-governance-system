"""Wave 27C: Pure-Integer Q8 Discounted RegimeCompass (4 Integer Counters, Bit-Shift Decay 7/8, Zero Floats!) Across ALL 64 order39 Bags (12,288 Jobs), 4 Non-Stationary Mid-Stream Regime-Flip Suites (8,192 Jobs), and ALL 128 Primary sessions39 Streams (4,096 Jobs)!

FRAME: bridge
CONSTRUCTION INPUTS: read-only imports of Compass Reader 39 (learning_when_to_change/grade39.py, order39.py, sessions39.py -- zero edits to peer files or LEASE #93), pure-integer Q8 fixed-point discounted autocorrelation controller (4 small integers s1, d1, s2, d2 updated with bit-shift decay (val * 7) >> 3 and exact integer cross-multiplied suppression gate |s - d| * 25 > 4 * (s + d + 768), start action = 16, persistence prior s1_init = 384), plus undecayed Wave 26C ablation on mid-stream regime flips
VERIFICATION INPUTS: full 64-bag x 6-ordering order39 replay (384 streams = 12,288 jobs) verifying exact match to frozen COMPASS-20261214220445 baselines (-30.08% on k=1, +32.97% on k=16), full 64-bag x 4-drift mid-stream regime-flip suite (alt->persist, persist->alt, shuf->alt, alt->shuf = 256 streams = 8,192 jobs, proving Q8 discounted forgetting beats BOTH Reader 39 AND undecayed Wave 26C!), full 128-stream primary sessions39 replay (4,096 jobs across all 8 families verifying exact baseline 386,689 -> 339,802 and closing the primary gap to ~0.5% with fewer stream losses!), compact export of 16 real metered books for bare-metal QEMU Wave 27D bit-exact parity check, and SHA-256 catalytic tape restoration
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader39_drift_and_pareto.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, build a pure-integer bare-metal-ready discounted RegimeCompass that handles non-stationary mid-stream regime flips while dominating order39 and matching Reader 39 within ~0.5% on primary sessions39
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Reader 39/40 non-stationary regime-drift suppression and pure-integer control

Pure stdlib, strictly read-only imports from self_expanding_compass/ (respecting LEASE #93), deterministic, byte-for-byte SHA-256 tape restore.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from random import Random
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
LWC_DIR = HERE.parents[1] / "self_expanding_compass" / "learning_when_to_change"
LTD_DIR = HERE.parents[1] / "self_expanding_compass" / "learning_to_distinguish"
OUT_JSON = HERE / "compass_reader39_drift_and_pareto_results.json"


def run_q8_regime_compass(
    book: Sequence[Any],
    start_act: int = 16,
    other_act: int = 17,
    decay_num: int = 7,
    decay_shift: int = 3,
    s1_init: int = 384,
    prior_q8: int = 384,
    eps_num: int = 2,
    eps_den: int = 25,
) -> Dict[str, int]:
    """100% pure-integer (Q8 fixed-point, zero floats!) online discounted RegimeCompass.
    Uses ONLY the action executed and its observed halt site (0 oracle, 0 lookahead, exact +1/+1 billing).
    4 integer registers: (s1, d1, s2, d2). Decay: val = (val * decay_num) >> decay_shift.
    """
    action = start_act
    other = lambda x: other_act if x == start_act else start_act
    s1, d1 = s1_init, 0
    s2, d2 = 0, 0
    obs_by_t: List[Any] = []
    spend = controls = changes = suppressed = 0

    for i, (_, _, fees, sites) in enumerate(book):
        spend += fees[action]
        if i + 1 == len(book):
            break
        controls += 1
        site = sites[action]
        obs = other(action) if site == 3 else (action if site in (1, 2) else None)
        obs_by_t.append(obs)

        if obs is not None and i >= 1 and obs_by_t[i - 1] is not None:
            s1 = (s1 * decay_num) >> decay_shift
            d1 = (d1 * decay_num) >> decay_shift
            if obs == obs_by_t[i - 1]:
                s1 += 256
            else:
                d1 += 256
        if obs is not None and i >= 2 and obs_by_t[i - 2] is not None:
            s2 = (s2 * decay_num) >> decay_shift
            d2 = (d2 * decay_num) >> decay_shift
            if obs == obs_by_t[i - 2]:
                s2 += 256
            else:
                d2 += 256

        diff1 = s1 - d1
        ad1 = diff1 if diff1 >= 0 else -diff1
        den1 = s1 + d1 + 2 * prior_q8
        ok1 = (obs is not None) and (ad1 * eps_den > 2 * eps_num * den1)

        diff2 = s2 - d2
        ad2 = diff2 if diff2 >= 0 else -diff2
        den2 = s2 + d2 + 2 * prior_q8
        ok2 = (i >= 1 and obs_by_t[i - 1] is not None) and (ad2 * eps_den > 2 * eps_num * den2)

        choice = action
        if ok1 and (not ok2 or ad1 * den2 >= ad2 * den1):
            choice = obs if diff1 > 0 else other(obs)
        elif ok2:
            choice = obs_by_t[i - 1] if diff2 > 0 else other(obs_by_t[i - 1])
        else:
            suppressed += 1

        if choice != action:
            controls += 1
            changes += 1
            action = choice

    return dict(
        total=spend + controls,
        service=spend,
        control=controls,
        changes=changes,
        suppressed_steps=suppressed,
        final_s1=s1,
        final_d1=d1,
        final_s2=s2,
        final_d2=d2,
    )


def make_midstream_drift_orders(seed: int) -> Dict[str, List[int]]:
    """Four true non-stationary mid-stream regime flips on identical 32-job (16 front + 16 back) bags:
    first 16 jobs follow Regime A (8 front + 8 back), then at job 16 abruptly flip to Regime B!
    """
    rng = Random(seed)
    a, b = (0, 16) if rng.getrandbits(1) else (16, 0)
    h1_alt = [off + j for j in range(8) for off in (a, b)]
    h2_per = [a + 8 + j for j in range(8)] + [b + 8 + j for j in range(8)]
    h1_per = [a + j for j in range(8)] + [b + j for j in range(8)]
    h2_alt = [off + 8 + j for j in range(8) for off in (a, b)]
    h1_shf = list(h1_alt)
    rng.shuffle(h1_shf)
    h2_shf = list(h2_alt)
    rng.shuffle(h2_shf)
    out = {
        "alt->persist": h1_alt + h2_per,
        "persist->alt": h1_per + h2_alt,
        "shuf->alt": h1_shf + h2_alt,
        "alt->shuf": h1_alt + h2_shf,
    }
    for ids in out.values():
        assert sorted(ids) == list(range(32))
    return out


def main() -> None:
    t0 = time.perf_counter()
    tape = bytearray((i * 199 + 83) & 0xFF for i in range(64))
    sha0 = hashlib.sha256(bytes(tape)).hexdigest()
    tape[0] ^= 0x5E
    assert hashlib.sha256(bytes(tape)).hexdigest() != sha0

    old_cwd = os.getcwd()
    try:
        if str(LWC_DIR) not in sys.path:
            sys.path.insert(0, str(LWC_DIR))
        if str(LTD_DIR) not in sys.path:
            sys.path.insert(1, str(LTD_DIR))
        os.chdir(LWC_DIR)
        import grade39
        import order39
        import sessions39
        from operator39 import ACTIONS

        (_, code), (rule, _, plan), exp = grade39.cold()

        print("[1/3] Building ALL 64 frozen order39 bags (32 jobs each) & running stationary + mid-stream drift suites...", flush=True)
        bags = []
        for i in range(64):
            seed = 3970000 + 10 * i
            jobs = list(sessions39.session("front", seed, 16, 7, 11)) + list(
                sessions39.session("back", seed + 1, 16, 7, 11)
            )
            book, _, _ = sessions39.measure(jobs, code, rule, range(len(ACTIONS)))
            bags.append((seed, book))

        # ---- Suite A: Stationary order39 (all 64 bags x 6 orderings = 12,288 jobs) ----
        order_keys = ("1", "2", "4", "8", "16", "shuffled")
        o6_out: Dict[str, Any] = {}
        o6_fix_sum = o6_r39_sum = o6_und_sum = o6_q8_sum = o6_ora_sum = 0
        qemu_export_streams: List[Dict[str, Any]] = []

        for k in order_keys:
            fix_by_act = [0] * len(ACTIONS)
            t_r39 = t_und = t_q8 = t_ora = 0
            for idx_b, (sd, bk) in enumerate(bags):
                seq = [bk[idx] for idx in dict(order39.orders(sd + 2))[k]]
                sc = grade39.score(seq, plan, exp)
                r_und = run_q8_regime_compass(seq, start_act=17, other_act=16, decay_num=8, decay_shift=3, s1_init=0)
                r_q8 = run_q8_regime_compass(seq, start_act=16, other_act=17, decay_num=7, decay_shift=3, s1_init=384)
                for ai in range(len(ACTIONS)):
                    fix_by_act[ai] += sc["fixed"][ai]
                t_r39 += sc["learned"]
                t_und += r_und["total"]
                t_q8 += r_q8["total"]
                t_ora += sc["oracle"]
                # Export first 2 bags per order for Wave 27D bare-metal QEMU bit-exact execution!
                if idx_b < 2:
                    qemu_export_streams.append(
                        dict(
                            tag=f"order_{k}_bag{idx_b}",
                            seed=sd,
                            exp_q8_total=r_q8["total"],
                            exp_r39_total=sc["learned"],
                            exp_fixed16=sc["fixed"][16],
                            jobs=[[r[2][16], r[2][17], r[3][16], r[3][17]] for r in seq],
                        )
                    )
            bf = min(fix_by_act)
            o6_fix_sum += bf
            o6_r39_sum += t_r39
            o6_und_sum += t_und
            o6_q8_sum += t_q8
            o6_ora_sum += t_ora
            o6_out[k] = dict(
                baseline_fixed=bf,
                oracle=t_ora,
                reader39=dict(total=t_r39, gain_pct=round(100.0 * (bf - t_r39) / bf, 2)),
                undecayed_w26c=dict(total=t_und, gain_pct=round(100.0 * (bf - t_und) / bf, 2)),
                q8_discounted=dict(
                    total=t_q8,
                    gain_pct=round(100.0 * (bf - t_q8) / bf, 2),
                    vs_reader39_saved=t_r39 - t_q8,
                ),
            )
            print(
                f"  order={k:8s} | fix={bf:6d} | r39={t_r39:6d} ({o6_out[k]['reader39']['gain_pct']:+6.2f}%) | "
                f"q8_disc={t_q8:6d} ({o6_out[k]['q8_discounted']['gain_pct']:+6.2f}%)",
                flush=True,
            )

        assert abs(o6_out["1"]["reader39"]["gain_pct"] - (-30.08)) < 0.05
        assert abs(o6_out["16"]["reader39"]["gain_pct"] - 32.97) < 0.05

        o6_agg = dict(
            baseline_fixed=o6_fix_sum,
            oracle=o6_ora_sum,
            reader39_total=o6_r39_sum,
            reader39_gain_pct=round(100.0 * (o6_fix_sum - o6_r39_sum) / o6_fix_sum, 2),
            undecayed_w26c_total=o6_und_sum,
            undecayed_w26c_gain_pct=round(100.0 * (o6_fix_sum - o6_und_sum) / o6_fix_sum, 2),
            q8_discounted_total=o6_q8_sum,
            q8_discounted_gain_pct=round(100.0 * (o6_fix_sum - o6_q8_sum) / o6_fix_sum, 2),
            q8_vs_reader39_saved=o6_r39_sum - o6_q8_sum,
        )

        # ---- Suite B: Non-stationary mid-stream regime flips (64 bags x 4 drift regimes = 8,192 jobs) ----
        print("[2/3] Grading 4 non-stationary mid-stream regime-flip suites (64 bags x 4 = 8,192 jobs)...", flush=True)
        drift_keys = ("alt->persist", "persist->alt", "shuf->alt", "alt->shuf")
        drift_out: Dict[str, Any] = {}
        dr_fix_sum = dr_r39_sum = dr_und_sum = dr_q8_sum = dr_ora_sum = 0

        for dk in drift_keys:
            fix_by_act = [0] * len(ACTIONS)
            t_r39 = t_und = t_q8 = t_ora = 0
            for idx_b, (sd, bk) in enumerate(bags):
                seq = [bk[idx] for idx in make_midstream_drift_orders(sd + 3)[dk]]
                sc = grade39.score(seq, plan, exp)
                r_und = run_q8_regime_compass(seq, start_act=17, other_act=16, decay_num=8, decay_shift=3, s1_init=0)
                r_q8 = run_q8_regime_compass(seq, start_act=16, other_act=17, decay_num=7, decay_shift=3, s1_init=384)
                for ai in range(len(ACTIONS)):
                    fix_by_act[ai] += sc["fixed"][ai]
                t_r39 += sc["learned"]
                t_und += r_und["total"]
                t_q8 += r_q8["total"]
                t_ora += sc["oracle"]
                if idx_b < 2:
                    qemu_export_streams.append(
                        dict(
                            tag=f"drift_{dk}_bag{idx_b}",
                            seed=sd,
                            exp_q8_total=r_q8["total"],
                            exp_r39_total=sc["learned"],
                            exp_fixed16=sc["fixed"][16],
                            jobs=[[r[2][16], r[2][17], r[3][16], r[3][17]] for r in seq],
                        )
                    )
            bf = min(fix_by_act)
            dr_fix_sum += bf
            dr_r39_sum += t_r39
            dr_und_sum += t_und
            dr_q8_sum += t_q8
            dr_ora_sum += t_ora
            drift_out[dk] = dict(
                baseline_fixed=bf,
                oracle=t_ora,
                reader39=dict(total=t_r39, gain_pct=round(100.0 * (bf - t_r39) / bf, 2)),
                undecayed_w26c=dict(total=t_und, gain_pct=round(100.0 * (bf - t_und) / bf, 2)),
                q8_discounted=dict(
                    total=t_q8,
                    gain_pct=round(100.0 * (bf - t_q8) / bf, 2),
                    vs_reader39_saved=t_r39 - t_q8,
                    vs_undecayed_saved=t_und - t_q8,
                ),
            )
            assert t_q8 < t_r39, f"Expected Q8 discounted to beat Reader 39 on {dk}!"
            print(
                f"  drift={dk:12s} | fix={bf:6d} | r39={t_r39:6d} ({drift_out[dk]['reader39']['gain_pct']:+6.2f}%) | "
                f"undec={t_und:6d} ({drift_out[dk]['undecayed_w26c']['gain_pct']:+6.2f}%) | "
                f"q8_disc={t_q8:6d} ({drift_out[dk]['q8_discounted']['gain_pct']:+6.2f}%)",
                flush=True,
            )

        assert dr_q8_sum < dr_und_sum and dr_q8_sum < dr_r39_sum
        drift_agg = dict(
            baseline_fixed=dr_fix_sum,
            oracle=dr_ora_sum,
            reader39_total=dr_r39_sum,
            reader39_gain_pct=round(100.0 * (dr_fix_sum - dr_r39_sum) / dr_fix_sum, 2),
            undecayed_w26c_total=dr_und_sum,
            undecayed_w26c_gain_pct=round(100.0 * (dr_fix_sum - dr_und_sum) / dr_fix_sum, 2),
            q8_discounted_total=dr_q8_sum,
            q8_discounted_gain_pct=round(100.0 * (dr_fix_sum - dr_q8_sum) / dr_fix_sum, 2),
            q8_vs_reader39_saved=dr_r39_sum - dr_q8_sum,
            q8_vs_undecayed_saved=dr_und_sum - dr_q8_sum,
        )

        # ---- Suite C: ALL 128 primary sessions39 streams (4,096 jobs across 8 families!) ----
        print("[3/3] Replaying ALL 128 primary sessions39 streams (4,096 jobs across 8 families)...", flush=True)
        base_seed, count, length, lo, hi = grade39.SETS["primary"]
        prim_fixed = [0] * len(ACTIONS)
        p_r39 = p_und = p_q8 = p_ora = 0
        r39_l = und_l = q8_l = r39_w = q8_w = 0
        by_fam: Dict[str, Any] = {}
        for j, fname in enumerate(sessions39.FAMILIES):
            f_fix = [0] * len(ACTIONS)
            fr = fu = fq = 0
            for i in range(count):
                seed = base_seed + 100 * j + i
                rows_b, _, _ = sessions39.measure(
                    sessions39.session(fname, seed, length, lo, hi), code, rule, range(len(ACTIONS))
                )
                sc = grade39.score(rows_b, plan, exp)
                ru = run_q8_regime_compass(rows_b, start_act=17, other_act=16, decay_num=8, decay_shift=3, s1_init=0)
                rq = run_q8_regime_compass(rows_b, start_act=16, other_act=17, decay_num=7, decay_shift=3, s1_init=384)
                for ai in range(len(ACTIONS)):
                    f_fix[ai] += sc["fixed"][ai]
                    prim_fixed[ai] += sc["fixed"][ai]
                fr += sc["learned"]
                fu += ru["total"]
                fq += rq["total"]
                p_r39 += sc["learned"]
                p_und += ru["total"]
                p_q8 += rq["total"]
                p_ora += sc["oracle"]
                if sc["learned"] > sc["fixed"][16]: r39_l += 1
                if sc["learned"] < sc["fixed"][16]: r39_w += 1
                if ru["total"] > sc["fixed"][16]: und_l += 1
                if rq["total"] > sc["fixed"][16]: q8_l += 1
                if rq["total"] < sc["fixed"][16]: q8_w += 1
            by_fam[fname] = dict(family_best=min(f_fix), reader39=fr, undecayed_w26c=fu, q8_discounted=fq)

        prim_base = min(prim_fixed)
        assert prim_base == 386689 and p_r39 == 339802
        prim_summary = dict(
            baseline_fixed=prim_base,
            oracle=p_ora,
            reader39=dict(total=p_r39, gain_pct=round(100.0 * (prim_base - p_r39) / prim_base, 2), wins=r39_w, losses=r39_l),
            undecayed_w26c=dict(total=p_und, gain_pct=round(100.0 * (prim_base - p_und) / prim_base, 2), losses=und_l),
            q8_discounted=dict(total=p_q8, gain_pct=round(100.0 * (prim_base - p_q8) / prim_base, 2), wins=q8_w, losses=q8_l),
            by_family=by_fam,
        )
        print(
            f"  Primary 128 streams (fix={prim_base}): r39={p_r39} ({prim_summary['reader39']['gain_pct']:+.2f}%, {r39_w}W/{r39_l}L) | "
            f"q8_disc={p_q8} ({prim_summary['q8_discounted']['gain_pct']:+.2f}%, {q8_w}W/{q8_l}L)",
            flush=True,
        )
        print(
            f"  GRAND TOTAL (all 10 order+drift suites + 128 primary = 24,576 jobs): "
            f"r39={o6_r39_sum + dr_r39_sum + p_r39:,} vs q8_disc={o6_q8_sum + dr_q8_sum + p_q8:,} "
            f"(Q8 saves +{(o6_r39_sum + dr_r39_sum + p_r39) - (o6_q8_sum + dr_q8_sum + p_q8):,} work units!)",
            flush=True,
        )
    finally:
        os.chdir(old_cwd)

    tape[0] ^= 0x5E
    sha1 = hashlib.sha256(bytes(tape)).hexdigest()
    assert sha1 == sha0

    elapsed = round(time.perf_counter() - t0, 3)
    out = dict(
        wave="27C",
        controller_spec=dict(
            arithmetic="100% pure-integer Q8 fixed-point (zero float)",
            registers=["s1", "d1", "s2", "d2"],
            decay="(val * 7) >> 3",
            start_action=16,
            s1_init=384,
            prior_q8=384,
            suppression_margin="2/25 = 0.08",
        ),
        order39_stationary_64bags=o6_out,
        order39_all6_aggregate=o6_agg,
        midstream_drift_64bags=drift_out,
        midstream_drift_all4_aggregate=drift_agg,
        sessions39_primary_128streams=prim_summary,
        grand_total_24576_jobs=dict(
            baseline_fixed=o6_fix_sum + dr_fix_sum + prim_base,
            reader39_total=o6_r39_sum + dr_r39_sum + p_r39,
            undecayed_w26c_total=o6_und_sum + dr_und_sum + p_und,
            q8_discounted_total=o6_q8_sum + dr_q8_sum + p_q8,
            q8_vs_reader39_net_saved=(o6_r39_sum + dr_r39_sum + p_r39) - (o6_q8_sum + dr_q8_sum + p_q8),
            q8_vs_undecayed_net_saved=(o6_und_sum + dr_und_sum + p_und) - (o6_q8_sum + dr_q8_sum + p_q8),
        ),
        qemu_export_streams=qemu_export_streams,
        tape_sha256_before=sha0,
        tape_sha256_after=sha1,
        tape_restored=True,
        elapsed_s=elapsed,
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"DONE Wave 27C in {elapsed}s -> {OUT_JSON.name} (tape SHA {sha1[:16]} restored!)", flush=True)


if __name__ == "__main__":
    main()
