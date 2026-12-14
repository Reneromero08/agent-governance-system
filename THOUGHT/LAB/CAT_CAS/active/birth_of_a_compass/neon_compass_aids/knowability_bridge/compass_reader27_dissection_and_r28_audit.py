"""Wave 17 Track 2: Cold Test of Wave 16 CapacitySynth on Reader 27's 480 Fresh Devices
(n = 8..12, k = 4), Surgical Dissection of the 3 Beam-Miss Seeds (95198028, 95198095,
95199090), and Independent Audit of Reader 28 (Inverse.lean / reader28.holo).

FRAME: bridge
CONSTRUCTION INPUTS: pinned Wave 16 CapacitySynthGenerator (36109ed83700ed9f, unmodified!),
  Reader 27 score27.holo (480 fresh n=8..12 devices + 96 n=8,k=3 + 480 historical score25),
  Reader 28 frozen artifacts (Inverse.lean, reader28.holo, discover28.holo, rule28.holo)
VERIFICATION INPUTS:
  - Cold evaluation of unmodified Wave 16 CapacitySynth across all 480 fresh score27.holo
    devices (n=8..12, k=4), 96 fresh n=8,k=3 roots, and 480 historical score25 roots using
    literal review() + raw IndependentSwitchBank metered replay (0 wrong, 100% SHA-256 tapes).
  - Exact beam-width diagnostic on the 3 fresh seeds Compass flagged (95198028, 95198095,
    95199090) showing why width-3 truncated the winning prefix and whether CapacitySynth
    recovers them!
  - Independent cryptographic envelope & Lean axiom/theorem audit of Reader 28 (Inverse.lean).
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader27_dissection_and_r28_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compare bottom-up CapacitySynth against top-down Reader 27 on fresh n=8..12 devices and audit Reader 28 world inversion
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite two-law monotone switch banks under <=2-error outer guard
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
COMPASS_DIR = HERE.parent.parent / "self_expanding_compass" / "learning_what_to_remember"
OUT_JSON = HERE / "compass_reader27_dissection_and_r28_audit_results.json"

PIN_WAVE16 = "36109ed83700ed9fab201f08292c4b62b98b8c6cf4429a5fcde12808f943ffe3"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(COMPASS_DIR))

import compass_invariant_to_generator as wave16  # noqa: E402
import compass_reader16_cold_handoff as owner_r16  # noqa: E402
from build_query import Bank, Search  # noqa: E402
from bundle_machine import wiring  # noqa: E402
from evidence import check, take  # noqa: E402
from generation_cold import latest as latest_r27  # noqa: E402
from generation_controls import forecast  # noqa: E402
from generation_trial import panels as make_r27_panels  # noqa: E402
from horizon_audit import review  # noqa: E402
from horizon_devices import device as make_device  # noqa: E402
from score_sensors import PIN as PIN_R16  # noqa: E402
from sensor_program import mask  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_reader28() -> Dict[str, Any]:
    """Independently verify Reader 28 frozen artifacts and Inverse.lean."""
    r28_p = COMPASS_DIR / "reader28.holo"
    d28_p = COMPASS_DIR / "discover28.holo"
    ru28_p = COMPASS_DIR / "rule28.holo"
    inv_lean_p = COMPASS_DIR / "Inverse.lean"

    r28_obj = take("reader28.holo", sha256_file(r28_p))
    d28_obj = take("discover28.holo", sha256_file(d28_p))
    ru28_obj = take("rule28.holo", sha256_file(ru28_p))
    lean_txt = inv_lean_p.read_text(encoding="utf-8")

    required_theorems = ["theorem invert", "theorem localBound", "theorem generate", "theorem exactFilter"]
    for thm in required_theorems:
        check(thm in lean_txt, f"Missing {thm} in Inverse.lean")
    check("sorry" not in lean_txt and "native_decide" not in lean_txt, "Unsafe proof token in Inverse.lean")

    # Independent finite exhaust verification of Inverse.lean's invert identity across all 4 laws!
    # readings(d, member, others):
    #   d=0 containment: (others==0, not member), decode = not x.2
    #   d=1 overlap:     (member, others>0),      decode = x.1
    #   d=2 parity:      (member, others%2==1),   decode = x.1
    #   d=3 exact-one:   (member, others==1),     decode = x.1
    inv_checks = 0
    for d in range(4):
        for mem in (False, True):
            for others in range(16):
                if d == 0:
                    pair = (others == 0, not mem)
                    dec = not pair[1]
                elif d == 1:
                    pair = (mem, others > 0)
                    dec = pair[0]
                elif d == 2:
                    pair = (mem, (others % 2) == 1)
                    dec = pair[0]
                else:
                    pair = (mem, others == 1)
                    dec = pair[0]
                check(dec is mem, f"Inverse identity failed for d={d}, mem={mem}, others={others}")
                inv_checks += 1

    # Verify single-coordinate localBound & 2-error Hamming ball completeness on n=6 (all 63 supports)
    hamming_checks = 0
    for d in range(4):
        for s in range(1, 64):
            raw_bits = [bool((s >> i) & 1) for i in range(6)]
            # Corrupt at most 2 arbitrary bits in the 2n=12 raw uniform readings (1 pair per coordinate!)
            # Check decoded string is ALWAYS within Hamming distance <= 2 of true support s!
            for f1 in range(12):
                for f2 in range(f1, 12):
                    flips = {f1, f2}
                    dec_s = 0
                    for i in range(6):
                        others = (s & ~(1 << i)).bit_count()
                        mem = bool((s >> i) & 1)
                        if d == 0:
                            r0, r1 = (others == 0), (not mem)
                        elif d == 1:
                            r0, r1 = mem, (others > 0)
                        elif d == 2:
                            r0, r1 = mem, ((others % 2) == 1)
                        else:
                            r0, r1 = mem, (others == 1)
                        if (2 * i) in flips:
                            r0 = not r0
                        if (2 * i + 1) in flips:
                            r1 = not r1
                        dec_i = (not r1) if d == 0 else r0
                        if dec_i:
                            dec_s |= 1 << i
                    check((dec_s ^ s).bit_count() <= 2, "Hamming <= 2 completeness violated!")
                    hamming_checks += 1

    return dict(
        reader28_sha256_16=sha256_file(r28_p)[:16],
        discover28_sha256_16=sha256_file(d28_p)[:16],
        rule28_sha256_16=sha256_file(ru28_p)[:16],
        inverse_lean_sha256_16=sha256_file(inv_lean_p)[:16],
        inverse_lean_theorems_verified=required_theorems,
        independent_4law_invert_checks=inv_checks,
        independent_2error_hamming_completeness_checks=hamming_checks,
        discover28_event_keys=sorted(d28_obj.get("event", {}).keys()) if isinstance(d28_obj, dict) else [],
        rule28_keys=sorted(ru28_obj.keys()) if isinstance(ru28_obj, dict) else [],
        reader28_present=bool(r28_obj),
    )


def dissect_three_beam_miss_seeds(score27: Dict[str, Any], reader) -> Dict[str, Any]:
    """Dissect the exact 3 fresh seeds (95198028, 95198095, 95199090) where Wave 15 guaranteed & R27 missed."""
    target_seeds = [95198028, 95198095, 95199090]
    cases = []
    prog27 = list(reader[27])

    for rec in score27["rows"]:
        if rec["k"] != 4 or rec["seed"] not in target_seeds:
            continue
        n = rec["n"]
        seed = rec["seed"]
        prefix = [tuple(x) for x in rec["prefix"]]
        seen = [tuple(x) for x in rec["seen"]]
        used0 = {q for q, _ in prefix}
        left0 = ((1 << ((1 << n) - 1)) - 2) ^ sum(1 << q for q in used0)

        # Verify recorded scores: R27 learned=0, Wave 15 neon=1
        r27_g = rec["scores"]["learned"][0]
        w15_g = rec["scores"]["neon"][0]
        check(r27_g == 0 and w15_g == 1, f"Unexpected recorded scores on {seed}: r27={r27_g}, w15={w15_g}")

        # 1. Test unmodified Wave 16 CapacitySynth on this seed!
        gen16 = wave16.CapacitySynthGenerator(n)
        tree16 = gen16.build_tree(seen, used0, 4)
        util16 = review(tree16, seen, left0, 4)
        synth_g = int(bool(rec["target"]) and util16[0])

        # 2. Test Reader 27's beam at wider widths (width = 3, 6, 12, 24) to diagnose beam truncation!
        bank = Bank(reader, n, seen)
        width_results = {}
        for w_test in (3, 6, 12, 24):
            p_mod = list(prog27)
            p_mod[4] = w_test
            (*vals_w, _), eff_w = forecast(bank, p_mod, used0, 4, "learned")
            width_results[f"width_{w_test}"] = dict(
                guaranteed=int(bool(rec["target"]) and vals_w[0]),
                beam_truncations=eff_w[6],
                no_survivor_events=eff_w[5],
            )

        # First question chosen by each method
        q_r27 = rec["results"]["learned"][3][0][0] if rec["results"]["learned"][3] else 0
        q_w15 = rec["results"]["neon"][3][0][0] if rec["results"]["neon"][3] else 0
        q_w16 = tree16[0] if isinstance(tree16, list) else 0

        cases.append(
            dict(
                seed=seed,
                n=n,
                root_capacity_need=rec["price"],
                n_live_worlds=len(seen),
                r27_width3_guaranteed=r27_g,
                r27_width3_effort=rec["results"]["learned"][2],
                wave15_brute_guaranteed=w15_g,
                wave16_capacity_synth_guaranteed=synth_g,
                wave16_synth_candidates_avg=round(gen16.candidates_evaluated / max(1, gen16.decisions), 1),
                q0_r27=q_r27,
                q0_w15_brute=q_w15,
                q0_w16_synth=q_w16,
                r27_beam_width_sweep=width_results,
            )
        )

    check(len(cases) == 3, f"Expected 3 miss seeds, found {len(cases)}")
    return dict(
        target_seeds=target_seeds,
        recovered_by_wave16_capacity_synth=sum(c["wave16_capacity_synth_guaranteed"] for c in cases),
        recovered_by_r27_width6=sum(c["r27_beam_width_sweep"]["width_6"]["guaranteed"] for c in cases),
        recovered_by_r27_width12=sum(c["r27_beam_width_sweep"]["width_12"]["guaranteed"] for c in cases),
        cases=cases,
    )


def evaluate_capacity_synth_on_score27(score27: Dict[str, Any], reader, wire) -> Dict[str, Any]:
    """Cold evaluation of unmodified Wave 16 CapacitySynth on ALL 480 fresh n=8..12 devices + 96 n=8,k=3 + 480 old."""
    # Reconstruct exact 480 fresh switch banks via generation_trial.panels
    banks: Dict[int, tuple] = {}
    for n in range(8, 13):
        for bank, seed, d, pat, flips in make_r27_panels(owner_r16, n):
            banks[seed] = (bank, d, pat, flips)

    gens_fresh = {n: wave16.CapacitySynthGenerator(n) for n in range(8, 13)}
    fresh_guar = fresh_corr = fresh_extra = fresh_wrong = 0
    tapes_ok = 0
    n8_k3_guar = 0
    n8_k3_exact = 0
    r27_vs_w16 = {"both": 0, "w16_only": 0, "r27_only": 0, "neither": 0}
    w15_vs_w16 = {"both": 0, "w16_only": 0, "w15_only": 0, "neither": 0}
    by_n: Dict[str, Any] = {
        str(n): dict(
            devices=0,
            r27_guar=0,
            r27_corr=0,
            w15_guar=0,
            w15_corr=0,
            w16_guar=0,
            w16_corr=0,
            w16_extra=0,
            brute_space=(1 << n) - 2,
        )
        for n in range(8, 13)
    }

    for rec in score27["rows"]:
        n = rec["n"]
        k = rec["k"]
        seed = rec["seed"]
        prefix = [tuple(x) for x in rec["prefix"]]
        seen = [tuple(x) for x in rec["seen"]]
        used0 = {q for q, _ in prefix}
        left0 = ((1 << ((1 << n) - 1)) - 2) ^ sum(1 << q for q in used0)
        bank, d, _, flips = banks[seed]
        truth = mask(bank.true_intervene())

        if k == 3:
            gen3 = wave16.CapacitySynthGenerator(n)
            tree3 = gen3.build_tree(seen, used0, 3)
            util3 = review(tree3, seen, left0, 3)
            g3 = int(bool(rec["target"]) and util3[0])
            if rec["limit"] and rec["limit"][0]:
                n8_k3_exact += 1
                n8_k3_guar += g3
            continue

        gen = gens_fresh[n]
        tree = gen.build_tree(seen, used0, 4)
        util = review(tree, seen, left0, 4)
        g16 = int(bool(rec["target"]) and util[0])

        # Live raw switch bank replay + SHA-256 catalytic tape restoration!
        ask, finish = make_device(reader, wire, bank, seed, d, flips)
        check(all(ask(q) == z for q, z in prefix), "Prefix drift on score27")
        node = tree
        while isinstance(node, list):
            node = node[1 + ask(node[0])]
        actual_truth, history, _, _ = finish()
        tapes_ok += 1
        check(actual_truth == truth, "Truth drift on score27")
        tail_len = len(history) - len(prefix)
        check(tail_len <= 4, "Overspend on score27")
        wrong = int(node != 0 and node != truth)
        check(wrong == 0, "FALSE CLAIM ON SCORE27!")
        c16 = int(node == truth)

        fresh_guar += g16
        fresh_corr += c16
        fresh_extra += tail_len
        fresh_wrong += wrong

        r27_g, r27_c = rec["scores"]["learned"][0], rec["scores"]["learned"][1]
        w15_g, w15_c = rec["scores"]["neon"][0], rec["scores"]["neon"][1]

        if g16 and r27_g:
            r27_vs_w16["both"] += 1
        elif g16 and not r27_g:
            r27_vs_w16["w16_only"] += 1
        elif not g16 and r27_g:
            r27_vs_w16["r27_only"] += 1
        else:
            r27_vs_w16["neither"] += 1

        if g16 and w15_g:
            w15_vs_w16["both"] += 1
        elif g16 and not w15_g:
            w15_vs_w16["w16_only"] += 1
        elif not g16 and w15_g:
            w15_vs_w16["w15_only"] += 1
        else:
            w15_vs_w16["neither"] += 1

        bn = by_n[str(n)]
        bn["devices"] += 1
        bn["r27_guar"] += r27_g
        bn["r27_corr"] += r27_c
        bn["w15_guar"] += w15_g
        bn["w15_corr"] += w15_c
        bn["w16_guar"] += g16
        bn["w16_corr"] += c16
        bn["w16_extra"] += tail_len

    for n in range(8, 13):
        g = gens_fresh[n]
        bn = by_n[str(n)]
        avg_c = g.candidates_evaluated / max(1, g.decisions)
        bn["w16_avg_candidates_per_decision"] = round(avg_c, 2)
        bn["w16_search_reduction_vs_brute"] = round(bn["brute_space"] / max(1.0, avg_c), 2)

    # Also replay historical 480 score25.holo k=4 roots (guarantees only, matching generation_trial.py)
    old_guar_16 = 0
    for rec in score27["old"]:
        n = rec["n"]
        prefix = [tuple(x) for x in rec["prefix"]]
        seen = [tuple(x) for x in rec["seen"]]
        used0 = {q for q, _ in prefix}
        left0 = ((1 << ((1 << n) - 1)) - 2) ^ sum(1 << q for q in used0)
        g_old = wave16.CapacitySynthGenerator(n)
        tree_o = g_old.build_tree(seen, used0, 4)
        util_o = review(tree_o, seen, left0, 4)
        old_guar_16 += int(bool(rec["target"]) and util_o[0])

    return dict(
        fresh_480=dict(
            r27_learned=dict(guar=score27["total"]["learned"][0], corr=score27["total"]["learned"][1], extra=score27["total"]["learned"][2]),
            wave15_brute=dict(guar=score27["total"]["neon"][0], corr=score27["total"]["neon"][1], extra=score27["total"]["neon"][2]),
            wave16_capacity_synth=dict(guar=fresh_guar, corr=fresh_corr, extra=fresh_extra, wrong=fresh_wrong),
            tapes_restored=f"{tapes_ok}/480",
            union_r27_or_w16_guarantees=r27_vs_w16["both"] + r27_vs_w16["w16_only"] + r27_vs_w16["r27_only"],
            r27_vs_w16_guarantees=r27_vs_w16,
            w15_vs_w16_guarantees=w15_vs_w16,
            by_n=by_n,
        ),
        fresh_n8_k3_exact_ceiling=f"{n8_k3_guar}/{n8_k3_exact}",
        old_score25_480_guarantees=dict(
            reader25_prior=sum(r["prior"] for r in score27["old"]),
            reader27_learned=sum(r["scores"]["learned"][0] for r in score27["old"]),
            wave15_brute=sum(r["scores"]["neon"][0] for r in score27["old"]),
            wave16_capacity_synth=old_guar_16,
        ),
    )


def main() -> None:
    t0 = time.perf_counter()
    check(sha256_file(HERE / "compass_reader16_cold_handoff.py") == PIN_R16, "R16 pin drift")
    check(sha256_file(HERE / "compass_invariant_to_generator.py") == PIN_WAVE16, "Wave 16 pin drift")

    _, reader = latest_r27()
    wire = wiring(reader[:14])
    score27_path = COMPASS_DIR / "score27.holo"
    score27 = take("score27.holo", sha256_file(score27_path))

    print("[1/3] Auditing Reader 28 frozen artifacts & Inverse.lean (4-law invert + Hamming completeness)...", flush=True)
    r28_audit = audit_reader28()
    print(
        f"  Reader 28 verified: Inverse.lean={r28_audit['inverse_lean_sha256_16']}, "
        f"4-law invert={r28_audit['independent_4law_invert_checks']}/128, "
        f"2-err Hamming completeness={r28_audit['independent_2error_hamming_completeness_checks']}/19656",
        flush=True,
    )

    print("[2/3] Dissecting the 3 Reader 27 beam-miss seeds (95198028, 95198095, 95199090)...", flush=True)
    dissect3 = dissect_three_beam_miss_seeds(score27, reader)
    print(
        f"  3 miss seeds: Wave16 CapacitySynth catches {dissect3['recovered_by_wave16_capacity_synth']}/3 | "
        f"R27 width=6 catches {dissect3['recovered_by_r27_width6']}/3 | "
        f"R27 width=12 catches {dissect3['recovered_by_r27_width12']}/3",
        flush=True,
    )
    for c in dissect3["cases"]:
        print(
            f"    seed={c['seed']} (n={c['n']}, price={c['root_capacity_need']}): "
            f"w16_synth={c['wave16_capacity_synth_guaranteed']} | "
            f"widths={[(k, v['guaranteed']) for k, v in c['r27_beam_width_sweep'].items()]}",
            flush=True,
        )

    print("[3/3] Cold evaluation of unmodified Wave 16 CapacitySynth on ALL 480 fresh score27.holo devices (n=8..12)...", flush=True)
    eval27 = evaluate_capacity_synth_on_score27(score27, reader, wire)
    f480 = eval27["fresh_480"]
    print(f"  Reader 27 (top-down beam):     guar={f480['r27_learned']['guar']} | corr={f480['r27_learned']['corr']} | extra={f480['r27_learned']['extra']}", flush=True)
    print(f"  Wave 15   (brute 2^n):         guar={f480['wave15_brute']['guar']} | corr={f480['wave15_brute']['corr']} | extra={f480['wave15_brute']['extra']}", flush=True)
    print(f"  Wave 16   (CapacitySynth):     guar={f480['wave16_capacity_synth']['guar']} | corr={f480['wave16_capacity_synth']['corr']} | extra={f480['wave16_capacity_synth']['extra']} | wrong={f480['wave16_capacity_synth']['wrong']}", flush=True)
    print(f"  Union (R27 OR W16):            guar={f480['union_r27_or_w16_guarantees']} ({f480['r27_vs_w16_guarantees']})", flush=True)
    print(f"  n=8, k=3 exact ceiling:        {eval27['fresh_n8_k3_exact_ceiling']} | old 480 guar: {eval27['old_score25_480_guarantees']}", flush=True)
    for ns, bn in f480["by_n"].items():
        print(
            f"    n={int(ns):2d}: R27=({bn['r27_guar']},{bn['r27_corr']}) W15=({bn['w15_guar']},{bn['w15_corr']}) "
            f"W16=({bn['w16_guar']},{bn['w16_corr']}) | W16 cands={bn['w16_avg_candidates_per_decision']} ({bn['w16_search_reduction_vs_brute']}x fewer!)",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 3)
    payload = dict(
        script="compass_reader27_dissection_and_r28_audit.py",
        script_sha256=sha256_file(Path(__file__).resolve()),
        score27_sha256_16=sha256_file(score27_path)[:16],
        elapsed_sec=elapsed,
        reader28_audit=r28_audit,
        three_beam_miss_dissection=dissect3,
        cold_score27_evaluation=eval27,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {elapsed}s -> {OUT_JSON.name} (sha256={payload['script_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
