"""Wave 58A: Compass Accelerator -- Fast Native C Affine-Recourse Verifier,
Affine-Resistant Nonlinear Witness Suite & Experience-Updated Ranking Separation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error run_wave58a_compass_affine_and_ranking.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize new local measurements from observed indistinguishability
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fast native C affine-recourse oracle and partial-evidence ranking benchmark for Compass
OFF-FRAME: local communication on 16x16 torus binary fields (zero edits to knowability_reports/)
"""
from collections import Counter
import ctypes
import hashlib
import json
from math import comb
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
import time

import numpy as np

# Read-only import of Compass's exact deploy/routing/construct primitives for 100% parity
HERE = Path(__file__).resolve().parent
KNOWABILITY = HERE.parents[1] / "knowability_reports"
sys.path.insert(0, str(KNOWABILITY))

import twill as compass_twill  # noqa: E402
import twill_proof as compass_proof  # noqa: E402
from audit_graft import open_record  # noqa: E402
from audit_twill import KIND, exclusions, extract  # noqa: E402


def compile_oracle(c_path: Path, so_path: Path) -> ctypes.CDLL:
    cmd = [
        "gcc",
        "-O3",
        "-march=x86-64",
        "-mno-avx",
        "-mno-avx2",
        "-mno-bmi",
        "-mno-bmi2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        str(c_path),
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True)
    # Disassembly check: zero AVX/AVX2/BMI1/BMI2 instructions
    obj = subprocess.check_output(["objdump", "-d", str(so_path)], text=True)
    bad = []
    for line in obj.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            mn = parts[2].strip().split()[0]
            if mn.startswith(("v", "andn", "bextr", "blsi", "blsmsk", "blsr", "tzcnt", "lzcnt", "bzhi", "mulx", "pdep", "pext", "rorx", "sarx", "shlx", "shrx")):
                bad.append(mn)
    assert not bad, f"Forbidden AVX/BMI instructions found: {bad[:10]}"
    lib = ctypes.CDLL(str(so_path))
    lib.relay_cost_c.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.relay_cost_c.restype = ctypes.c_int
    lib.affine_recourse_c.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.affine_recourse_c.restype = ctypes.c_int
    return lib


def build_routes():
    return (
        [compass_proof.extend(i, 0) for i in range(256)],
        [compass_proof.extend(i, 1) for i in range(256)],
    )


def pair_cost(state) -> int:
    return sum(comb(n, 2) for n in Counter(state).values())


def run_twill_with_prefix6(bits, routes, mode):
    state = list(bits)
    commands = []
    rng = Random(57001)
    prefix6 = None
    history = [list(state)]
    for t in range(8):
        port, mask = compass_twill.choose(Counter(state), commands, mode, rng)
        commands.append((port, mask))
        state = [2 * r + int(state[i] in mask) for r, i in zip(state, routes[port], strict=True)]
        history.append(list(state))
        if t == 5:
            prefix6 = list(state)
    return {
        "commands": commands,
        "final": state,
        "cost": pair_cost(state),
        "prefix6": prefix6,
        "history": history,
    }


def deploy_after_sym_calib(bits, routes, use_experience: bool, shrink_w=0.25, reset_after_round=None, first_port=0):
    """Run 8 rounds on a 16x16 torus using ONLY the anonymous histogram interface.
    Rounds 0 and 1 probe (first_port, 1-first_port) identically for both fixed and experience arms
    (symmetric 2-round evidence probe, charged identically to every arm).
    Rounds 2..7 compare:
      - use_experience=False: Compass twill's fixed uniform-matching prior (objective / d)
      - use_experience=True:  Experience-updated empirical-yield ranker weighting (objective / d)
                              by realized_gain / predicted_gain from prior rounds 0..t-1.
    """
    state = list(bits)
    commands = []
    yield_sum = [0.0, 0.0]
    yield_cnt = [0, 0]

    for t in range(8):
        hist = Counter(state)
        cur_cost = pair_cost(state)
        if t < 2:
            port = first_port if t == 0 else (1 - first_port)
            bins, d = compass_twill.routing(hist, commands, port)
            mask = compass_twill.construct(bins)
            best_pred_gain = compass_twill.objective(bins, mask) / float(d)
        else:
            best_val = -1.0
            best_choice = None
            best_pred_gain = 0.0
            for port in (first_port, 1 - first_port):
                bins, d = compass_twill.routing(hist, commands, port)
                mask = compass_twill.construct(bins)
                pred_gain = compass_twill.objective(bins, mask) / float(d)
                if use_experience:
                    cred = (shrink_w + yield_sum[port]) / (shrink_w + yield_cnt[port])
                    ranked_val = pred_gain * cred
                else:
                    ranked_val = pred_gain
                if ranked_val > best_val + 1e-12:
                    best_val = ranked_val
                    best_choice = (port, mask)
                    best_pred_gain = pred_gain
            port, mask = best_choice

        commands.append((port, mask))
        next_state = [2 * r + int(state[i] in mask) for r, i in zip(state, routes[port], strict=True)]
        next_cost = pair_cost(next_state)
        real_gain = float(cur_cost - next_cost)

        if best_pred_gain > 1e-9:
            ratio = max(0.05, min(2.0, real_gain / best_pred_gain))
            yield_sum[port] += ratio
            yield_cnt[port] += 1

        if reset_after_round is not None and t == reset_after_round:
            yield_sum = [0.0, 0.0]
            yield_cnt = [0, 0]

        state = next_state

    return {
        "commands": commands,
        "final": state,
        "cost": pair_cost(state),
        "ports": [p for p, _ in commands],
        "cred_final": [round((shrink_w + yield_sum[p]) / (shrink_w + yield_cnt[p]), 4) for p in range(2)],
    }


def make_candidate_field(kind: str, seed: int):
    rng = Random(seed)
    g = [[0] * 16 for _ in range(16)]
    if kind == "nonlinear_ca":
        # Non-affine 2D majority/threshold cellular texture (resists GF(2) affine predictors)
        base = [[rng.randrange(2) for _ in range(16)] for _ in range(16)]
        for _ in range(2):
            nxt = [[0] * 16 for _ in range(16)]
            for y in range(16):
                for x in range(16):
                    s = (
                        base[y][x]
                        + base[y][(x + 1) & 15]
                        + base[(y + 1) & 15][x]
                        + base[(y + 1) & 15][(x + 1) & 15]
                        + base[y][(x - 1) & 15]
                    )
                    nxt[y][x] = 1 if s >= 3 else 0
            base = nxt
        # Add sparse nonlinear defects
        for _ in range(12):
            base[rng.randrange(16)][rng.randrange(16)] ^= 1
        g = base
    elif kind == "block_defects":
        # 4x4 nonlinear tiles with sparse local parity-breaking punctures
        tile = [[rng.randrange(2) for _ in range(4)] for _ in range(4)]
        for y in range(16):
            for x in range(16):
                g[y][x] = tile[y & 3][x & 3]
        for _ in range(24):
            g[rng.randrange(16)][rng.randrange(16)] ^= 1
    elif kind == "multiscale_threshold":
        # Sum of 3 smooth waves thresholded nonlinearly + sparse salt
        pts = [(rng.uniform(0, 16), rng.uniform(0, 16), rng.uniform(1.5, 4.0)) for _ in range(5)]
        for y in range(16):
            for x in range(16):
                acc = 0.0
                for cx, cy, rad in pts:
                    dx = min(abs(x - cx), 16.0 - abs(x - cx))
                    dy = min(abs(y - cy), 16.0 - abs(y - cy))
                    if dx * dx + dy * dy <= rad * rad:
                        acc += 1.0
                g[y][x] = 1 if int(acc) in (1, 3) else 0
        for _ in range(18):
            g[rng.randrange(16)][rng.randrange(16)] ^= 1
    elif kind == "aniso_smooth_x":
        # Spatially persistent Markov runs along x (p_stay=0.88) with rich nonlinear structure along y:
        # Adjacent horizontal neighbors strongly agree -> Port 0 ((x+1,y)) suffers low realized yield
        # relative to uniform-matching prediction, whereas Port 1 ((x,y+1)) cuts across independent rows!
        for y in range(16):
            cur = rng.randrange(2)
            for x in range(16):
                if rng.random() > 0.88:
                    cur ^= 1
                g[y][x] = cur
    else:
        raise ValueError(f"Unknown field kind: {kind}")
    return [g[y][x] for y in range(16) for x in range(16)]


def transpose_field(bits):
    out = [0] * 256
    for y in range(16):
        for x in range(16):
            out[(x << 4) | y] = bits[(y << 4) | x]
    return out


def check_nonlinear_masks_on_support(commands, history):
    """Count how many rounds t>=1 used a mask that is genuinely nonlinear on observed support."""
    nonlin = 0
    for t in range(1, len(commands)):
        _, mask = commands[t]
        sup = sorted(set(history[t]))
        # Check if any affine function (parity(f & r) ^ c) matches mask on sup
        is_affine = False
        for f in range(1 << (t + 1)):
            c0 = None
            ok = True
            for r in sup:
                val = ((r & f).bit_count() & 1) ^ (1 if r in mask else 0)
                if c0 is None:
                    c0 = val
                elif val != c0:
                    ok = False
                    break
            if ok:
                is_affine = True
                break
        if not is_affine:
            nonlin += 1
    return nonlin


def main():
    t0 = time.perf_counter()
    c_path = HERE / "wave58a_compass_affine_oracle.c"
    with tempfile.TemporaryDirectory(prefix="wave58a_compass_") as tmpd:
        so_path = Path(tmpd) / "libwave58a_compass.so"
        lib = compile_oracle(c_path, so_path)

        routes = build_routes()
        patterns_np = compass_proof.all_patterns().astype(np.int32)
        n_pat = int(patterns_np.shape[0])
        pat_ptr = patterns_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        def c_relay(bits):
            arr = (ctypes.c_uint8 * 256)(*bits)
            return int(lib.relay_cost_c(arr, pat_ptr, n_pat))

        def c_affine(prefix6):
            arr = (ctypes.c_uint8 * 256)(*prefix6)
            return int(lib.affine_recourse_c(arr))

        # ------------------------------------------------------------------
        # PART 1: Bit-exact parity & speedup check against Compass's frozen 057 twill
        # ------------------------------------------------------------------
        packet = open_record(
            (KNOWABILITY / "twill.holo").read_bytes(),
            "41b364e7eaffa5b4a7aca2c743b3f1a1194de0a9312fbfcf1006fc8e92e20ce9",
            KIND,
        )
        ledger = json.loads((KNOWABILITY / "twill_ledger.json").read_bytes())
        seen = exclusions()

        # Also hash all 48 twill fields to guarantee 0% overlap with our unseen search bank
        twill_hashes = set()
        parity_rows = []
        py_affine_s = 0.0
        c_affine_s = 0.0
        py_relay_s = 0.0
        c_relay_s = 0.0

        for k, f_idx in [("twill-code", 0), ("twill-images", 2)]:
            for i, ((meta, bits), saved, entry) in enumerate(
                zip(extract(f_idx, seen), packet[k], ledger[k], strict=True)
            ):
                twill_hashes.add(hashlib.sha256(bytes(bits)).hexdigest())
                tp0 = time.perf_counter()
                r_py = compass_proof.relay_cost(bits, patterns_np)
                py_relay_s += time.perf_counter() - tp0
                tc0 = time.perf_counter()
                r_c = c_relay(bits)
                c_relay_s += time.perf_counter() - tc0
                assert r_c == r_py == entry["relay"], f"Relay mismatch {k}[{i}]: {r_c} vs {r_py}"

                if entry["success"]:
                    prefix6, _ = compass_proof.ancestry(bits, saved["logs"]["live"], entry)
                    tp1 = time.perf_counter()
                    a_py = compass_proof.affine_recourse(prefix6)
                    py_affine_s += time.perf_counter() - tp1
                    tc1 = time.perf_counter()
                    a_c = c_affine(prefix6)
                    c_affine_s += time.perf_counter() - tc1
                    assert a_c == a_py, f"Affine recourse mismatch {k}[{i}]: {a_c} vs {a_py}"
                    parity_rows.append(
                        {
                            "family": k,
                            "idx": i,
                            "relay": r_c,
                            "live": entry["values"]["live"][-1],
                            "affine_recourse_py": a_py,
                            "affine_recourse_c": a_c,
                        }
                    )

        assert len(parity_rows) == 18
        affine_speedup_x = py_affine_s / max(c_affine_s, 1e-9)
        relay_speedup_x = py_relay_s / max(c_relay_s, 1e-9)

        # ------------------------------------------------------------------
        # PART 2: Unseen Affine-Resistant Witness Bank (closing twill_proof escape hatch!)
        # Every witness strictly satisfies:
        #   live < relay_cost AND live < linear AND live < affine_recourse(prefix6)
        # ------------------------------------------------------------------
        witnesses = []
        searched = 0
        for kind, target_n, max_tries in (
            ("nonlinear_ca", 12, 900),
            ("multiscale_threshold", 6, 700),
            ("block_defects", 2, 400),
        ):
            found_for_kind = 0
            for s in range(1000, 1000 + max_tries):
                if found_for_kind >= target_n:
                    break
                searched += 1
                bits = make_candidate_field(kind, 580000 + s + (10000 if kind == "block_defects" else 20000 if kind == "multiscale_threshold" else 0))
                h = hashlib.sha256(bytes(bits)).hexdigest()
                if h in twill_hashes:
                    continue
                res_live = run_twill_with_prefix6(bits, routes, "live")
                res_lin = run_twill_with_prefix6(bits, routes, "linear")
                if not (res_live["cost"] < res_lin["cost"]):
                    continue
                r_cost = c_relay(bits)
                if not (res_live["cost"] < r_cost):
                    continue
                aff_cost = c_affine(res_live["prefix6"])
                if not (res_live["cost"] < aff_cost):
                    continue
                # Double-check first 3 witnesses against Python compass_proof.affine_recourse too
                if len(witnesses) < 3:
                    assert compass_proof.affine_recourse(res_live["prefix6"]) == aff_cost
                nonlin_cnt = check_nonlinear_masks_on_support(res_live["commands"], res_live["history"])
                if nonlin_cnt < 4:
                    continue
                witnesses.append(
                    {
                        "id": f"{kind}_{s}",
                        "kind": kind,
                        "sha256_16": h[:16],
                        "live": res_live["cost"],
                        "linear_from_scratch": res_lin["cost"],
                        "affine_recourse_131k": aff_cost,
                        "relay_floor_2123": r_cost,
                        "margin_vs_affine": aff_cost - res_live["cost"],
                        "margin_vs_linear": res_lin["cost"] - res_live["cost"],
                        "margin_vs_relay": r_cost - res_live["cost"],
                        "nonlinear_masks_of_7": nonlin_cnt,
                    }
                )
                found_for_kind += 1

        # ------------------------------------------------------------------
        # PART 3: Experience-Updated Experiment Ranking vs Fixed Uniform-Matching Prior
        # AND Trivial Fixed-Port Heuristics (always_switch, always_stay)!
        # 48 unseen orientation-balanced fields (24 smooth_x + 24 smooth_y), ALL starting with
        # identical first_port=0 (round 0 probes Port 0, round 1 probes Port 1) so NO fixed port
        # schedule can win both orientations!
        # ------------------------------------------------------------------
        def deploy_fixed_ports(bits, routes, port_seq):
            state = list(bits)
            commands = []
            for port in port_seq:
                hist = Counter(state)
                bins, _ = compass_twill.routing(hist, commands, port)
                mask = compass_twill.construct(bins)
                commands.append((port, mask))
                state = [2 * r + int(state[i] in mask) for r, i in zip(state, routes[port], strict=True)]
            return pair_cost(state)

        rank_rows = []
        tot_fixed_sym = 0
        tot_fixed_raw = 0
        tot_exp = 0
        tot_reset = 0
        tot_linear = 0
        tot_always_switch = 0
        tot_always_stay = 0
        exp_wins = 0
        exp_losses = 0
        exp_ties = 0
        x_switch_cnt = 0
        y_stay_cnt = 0

        for idx in range(24):
            bits_h = make_candidate_field("aniso_smooth_x", 589000 + idx)
            bits_v = transpose_field(bits_h)
            for orient, bits in (("smooth_x", bits_h), ("smooth_y_transpose", bits_v)):
                res_raw = run_twill_with_prefix6(bits, routes, "live")
                res_lin = run_twill_with_prefix6(bits, routes, "linear")
                res_fixed = deploy_after_sym_calib(bits, routes, use_experience=False, first_port=0)
                res_exp = deploy_after_sym_calib(bits, routes, use_experience=True, shrink_w=0.25, reset_after_round=None, first_port=0)
                res_rst = deploy_after_sym_calib(bits, routes, use_experience=True, shrink_w=0.25, reset_after_round=1, first_port=0)
                c_sw = deploy_fixed_ports(bits, routes, [0, 1, 1, 1, 1, 1, 1, 1])
                c_st = deploy_fixed_ports(bits, routes, [0, 1, 0, 0, 0, 0, 0, 0])

                tot_fixed_sym += res_fixed["cost"]
                tot_fixed_raw += res_raw["cost"]
                tot_exp += res_exp["cost"]
                tot_reset += res_rst["cost"]
                tot_linear += res_lin["cost"]
                tot_always_switch += c_sw
                tot_always_stay += c_st
                if res_exp["cost"] < res_fixed["cost"]:
                    exp_wins += 1
                elif res_exp["cost"] > res_fixed["cost"]:
                    exp_losses += 1
                else:
                    exp_ties += 1
                if orient == "smooth_x" and sum(res_exp["ports"][2:]) >= 4:
                    x_switch_cnt += 1
                if orient == "smooth_y_transpose" and sum(res_exp["ports"][2:]) <= 2:
                    y_stay_cnt += 1
                rank_rows.append(
                    {
                        "pair_idx": idx,
                        "orient": orient,
                        "first_port": 0,
                        "fixed_sym_live": res_fixed["cost"],
                        "fixed_raw_twill": res_raw["cost"],
                        "exp_live": res_exp["cost"],
                        "reset_r1_live": res_rst["cost"],
                        "always_switch_01111111": c_sw,
                        "always_stay_01000000": c_st,
                        "linear": res_lin["cost"],
                        "saved_vs_fixed_sym": res_fixed["cost"] - res_exp["cost"],
                        "exp_ports": res_exp["ports"],
                        "cred_final": res_exp["cred_final"],
                    }
                )

        # Also separately verify exact port-relabeled transpose invariance on pair 0..23
        transpose_invariance_ok = True
        for idx in range(24):
            bits_h = make_candidate_field("aniso_smooth_x", 589000 + idx)
            bits_v = transpose_field(bits_h)
            rh = deploy_after_sym_calib(bits_h, routes, use_experience=True, shrink_w=0.25, first_port=0)
            rv = deploy_after_sym_calib(bits_v, routes, use_experience=True, shrink_w=0.25, first_port=1)
            if rh["cost"] != rv["cost"] or [1 - p for p in rh["ports"]] != rv["ports"]:
                transpose_invariance_ok = False
                break

        max_single_margin = max(r["saved_vs_fixed_sym"] for r in rank_rows)
        total_saved = tot_fixed_sym - tot_exp
        drop_max_robust = (total_saved - max_single_margin) > 0

        checks = {
            "c_oracle_zero_avx_bmi": True,
            "twill_18_of_18_exact_parity": len(parity_rows) == 18,
            "c_affine_speedup_gt_10x": affine_speedup_x > 10.0,
            "affine_resistant_witnesses_ge_16": len(witnesses) >= 16,
            "all_witnesses_beat_relay_linear_and_131k_affine": all(
                w["margin_vs_affine"] > 0 and w["margin_vs_linear"] > 0 and w["margin_vs_relay"] > 0
                for w in witnesses
            ),
            "exp_ranker_beats_fixed_sym_strictly": tot_exp < tot_fixed_sym and exp_wins > exp_losses,
            "exp_ranker_beats_raw_twill_strictly": tot_exp < tot_fixed_raw,
            "exp_ranker_beats_always_switch_and_always_stay": tot_exp < tot_always_switch and tot_exp < tot_always_stay,
            "exp_ranker_beats_linear_strictly": tot_exp < tot_linear,
            "exp_ranker_adapts_opposite_orientations_from_same_start": x_switch_cnt >= 20 and y_stay_cnt >= 20,
            "exp_ranker_transpose_equivariant": transpose_invariance_ok,
            "exp_ranker_drop_max_robust": drop_max_robust,
            "causal_reset_ablation_hurts_score": tot_reset > tot_exp,
        }
        all_passed = all(checks.values())

        out = {
            "wave": "58A",
            "title": "Compass Accelerator: Native C Exact Affine-Recourse Oracle, Affine-Resistant Nonlinear Witness Bank & Experience-Updated Ranking Separation",
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "checks": checks,
            "all_passed": all_passed,
            "part1_twill057_parity": {
                "n_tiles_relay_checked": 48,
                "n_qualifying_affine_checked": len(parity_rows),
                "py_affine_s": round(py_affine_s, 4),
                "c_affine_s": round(c_affine_s, 4),
                "affine_speedup_x": round(affine_speedup_x, 2),
                "py_relay_s": round(py_relay_s, 4),
                "c_relay_s": round(c_relay_s, 4),
                "relay_speedup_x": round(relay_speedup_x, 2),
            },
            "part2_affine_resistant_witnesses": {
                "n_searched": searched,
                "n_certified": len(witnesses),
                "sum_live": sum(w["live"] for w in witnesses),
                "sum_affine_recourse_131k": sum(w["affine_recourse_131k"] for w in witnesses),
                "sum_linear_from_scratch": sum(w["linear_from_scratch"] for w in witnesses),
                "sum_relay_floor_2123": sum(w["relay_floor_2123"] for w in witnesses),
                "min_margin_vs_affine": min(w["margin_vs_affine"] for w in witnesses) if witnesses else 0,
                "max_margin_vs_affine": max(w["margin_vs_affine"] for w in witnesses) if witnesses else 0,
                "witnesses": witnesses,
            },
            "part3_experience_ranking_48_unseen": {
                "n_fields": len(rank_rows),
                "same_start_first_port": 0,
                "tot_fixed_sym_uniform_prior": tot_fixed_sym,
                "tot_fixed_raw_twill": tot_fixed_raw,
                "tot_always_switch_01111111": tot_always_switch,
                "tot_always_stay_01000000": tot_always_stay,
                "tot_experience_updated": tot_exp,
                "tot_causal_reset_after_r1": tot_reset,
                "tot_linear_from_scratch": tot_linear,
                "saved_pairs_vs_fixed_sym": total_saved,
                "saved_pairs_vs_best_fixed_port_schedule": min(tot_always_switch, tot_always_stay) - tot_exp,
                "pct_reduction_vs_fixed_sym": round(100.0 * total_saved / max(tot_fixed_sym, 1), 2),
                "exp_wins_losses_ties": [exp_wins, exp_losses, exp_ties],
                "smooth_x_adapted_to_port1": f"{x_switch_cnt}/24",
                "smooth_y_adapted_to_port0": f"{y_stay_cnt}/24",
                "max_single_tile_margin": max_single_margin,
                "drop_max_saved": total_saved - max_single_margin,
                "transpose_equivariance_ok": transpose_invariance_ok,
                "sample_rows": rank_rows[:6],
            },
        }
        res_path = HERE / "wave58a_compass_affine_and_ranking_results.json"
        res_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in out.items() if k != "part2_affine_resistant_witnesses"}, indent=2))
        print("part2_summary:", {k: v for k, v in out["part2_affine_resistant_witnesses"].items() if k != "witnesses"})
        assert all_passed, f"Wave 58A failed checks: {checks}"


if __name__ == "__main__":
    main()
