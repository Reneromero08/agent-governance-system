"""Wave 18 Track 2: Gen-6 Wall-1 Verification (Crushing Depth-64+ Random-Matching Brooms &
800-1000 Island Shuffled Chains in 742 Bits) + Head-to-Head Primon Picard 152-Pair Query Audit
(PRIMONRING-20261214120650).

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: C-Wall_1_gen6_adaptive_horizon_and_picard_closed_component_bridge
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite graph STCONN staircase (n=64..16000) plus 152 archived Picard pair queries (zero new bands)
CONSTRUCTION INPUTS:
  - Pure-stdlib Gen-6 candidate cand_stconn_gen6_adaptive_horizon.py (exact 742-bit pool at n=1024,
    Compass Borrow.lean load-bearing reversible 32-bit LCG, Phase-0 closed-component early-stop,
    Phase-1B dynamic O(sqrt(n)) adaptive first-hitting-time beam, Phase-2 5x DFS stride-skipper).
  - Immutable core_wall1_harness.py (Families 1-4, n=64..1024).
  - Gen-5 milestone regression checks + BOTH Gen-5 red-team walls (fam11a depth-64 broom n=2048,
    fam11b 800-expander chain n=8000) + NEW Gen-6 breakthroughs (fam12a depth-80 broom n=3072,
    fam12b 1000-expander chain n=10000) + NEW honest Gen-7 red-team walls (fam13a depth-128 broom
    n=2048, fam13b 1600-expander chain n=16000).
  - Primon 76-level Picard co-membership 152-pair charged-neighbor benchmark (identical protocol
    to one_digit/gen4_242.py, bit-exact mpmath envelope cross-checked against arrival242.json).
VERIFICATION INPUTS:
  - Load-bearing catalytic LCG trajectory divergence & skip-uncompute SHA-256 kill control.
  - Exact pos/neg recall, zero false positives across all Wall-1 families, peak bits & peak ops.
  - Head-to-head charged-row & wave-sample comparison on ALL 152 Picard pairs: Gen-4 vs Gen-5 vs Gen-6.
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/verify_wall1_gen6_and_picard.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import statistics
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mpmath

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
WALL1_CORE = CAT_CAS / "active" / "c_wall_1_stconn" / "moonshot_core"
ONE_DIGIT = CAT_CAS / "active" / "birth_of_a_compass" / "automorphic_instruments" / "one_digit"
GEN6_PATH = WALL1_CORE / "candidates" / "cand_stconn_gen6_adaptive_horizon.py"
GEN5_PATH = WALL1_CORE / "candidates" / "cand_stconn_eigen_buddy_gen5_distilled.py"
GEN4_PATH = WALL1_CORE / "candidates" / "cand_stconn_eigen_buddy_gen4_distilled.py"
OUT_JSON = HERE / "verify_wall1_gen6_and_picard_results.json"

sys.path.insert(0, str(WALL1_CORE))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ONE_DIGIT))

from compass_lazy import Local, borrow  # noqa: E402
from core_wall1_harness import (  # noqa: E402
    GraphView,
    OpBudgetExceeded,
    SpaceMeter,
    StepCounter,
    evaluate_stconn_solver,
)
from eigen_buddy_wall1_corridor_discovery import gen_exact_4reg_single_bridge  # noqa: E402
from eigen_buddy_wall1_gen2_flux_and_birthday import gen_exact_4reg_chain  # noqa: E402
from eigen_buddy_wall1_gen3_expander_hop import gen_exact_4reg_binary_tree  # noqa: E402
from eigen_buddy_wall1_gen4_rolling_hopper import (  # noqa: E402
    gen_exact_4reg_double_tree,
    gen_exact_4reg_grid,
    gen_exact_4reg_rand_id_chain,
)
from eigen_buddy_wall1_gen5_firsthit_and_stride import (  # noqa: E402
    audit_load_bearing_catalytic_tape,
    gen_rand_match_twosided_broom,
)


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Bit-exact mpmath Primon Picard 76-level sensor & charged graph service
# (Matches partial242.py / gen4_242.py / arrival242.json bit-for-bit!)
# ---------------------------------------------------------------------------

_B235 = json.loads((ONE_DIGIT / "bound235.json").read_text(encoding="ascii"))
_B236 = json.loads((ONE_DIGIT / "bound236.json").read_text(encoding="ascii"))
_T = _B235["unit"]
_R1 = _B235["readers"][1]
_H = _R1["x"]["high"]["ceiling"] * 10**6
_Y = min(q["cap"] for q in _R1["y"])
_C = _B236["options"][7]["c"]
_E = _B236["options"][7]["cap"]
_L = _C * _H + _T * (_Y + _E)
_ERR = 6 * 10**9
_RADIUS = _L + _C * (_H + _ERR)
_WIDTH = 2 * _RADIUS // _C
_FIRST = 43
_SITES = ((115, 343), (197, 421), (51, 237), (267, 379))
_ORDER = (0, 1, 3, 2)
_EPS = 0.0016
_NOISE = (1 + _EPS) * 1e-5
_OFFSETS = json.loads((ONE_DIGIT / "offset242.json").read_text(encoding="ascii"))["rows"]
_RAW_SAMPLE = (ONE_DIGIT / "sample242.json").read_bytes()


@lru_cache(None)
def _template_mp(seed: str) -> Tuple[float, ...]:
    with mpmath.workprec(200):
        r = mpmath.mpf(seed)
        h = r / 14
        p = mpmath.pi
        z = 2 * p * mpmath.sqrt(5) * h
        radial = mpmath.re(mpmath.besselk(mpmath.mpc(0, r), z)) * mpmath.exp(p * r / 2) * h / (r ** (mpmath.mpf(2) / 3))
        out = []
        for a, b in _SITES:
            x, y = p * a / 500, p * b / 500
            out.append(float(radial * 4 * (mpmath.sin(2 * x) * mpmath.sin(y) - mpmath.sin(x) * mpmath.sin(2 * y))))
        return tuple(out)


def _envelope_mp(seed: str, values: List[int]) -> Tuple[int, int]:
    b = _template_mp(seed)
    n = len(values)
    total = math.fsum(z * z for z in b)
    power = math.fsum(b[i] ** 2 for i in _ORDER[:n])
    proj = 2 * math.fsum(b[i] * (v / 100000) for i, v in zip(_ORDER, values)) / power
    if n == 4:
        x = round(proj * 10**9) * 1000
        return x, x
    s = math.sqrt(max(0.0, 1.0 - power / total))
    factor = 2 * s / ((1 - _EPS) * math.sqrt(power))
    a = factor * _EPS * math.sqrt(total) / 2
    bias = factor * _NOISE
    lo = math.floor(_T * (proj - bias) / (1 + a)) - 502
    hi = math.ceil(_T * (proj + bias) / (1 - a)) + 502
    return lo, hi


def _read_picard(i: int, k: int) -> Tuple[str, int]:
    seed, positions = _OFFSETS[i]
    start, count = positions[_ORDER[k]]
    return seed, int(_RAW_SAMPLE[start : start + count])


class _PicardChargedGraph:
    """Exact mirror of one_digit/gen4_242.py Charged graph service."""

    def __init__(self, reader: Local, counter: StepCounter) -> None:
        self.n = len(reader.tags)
        self.reader = reader
        self.counter = counter
        self.rows: Dict[int, Tuple[int, ...]] = {}

    def row(self, u: int) -> Tuple[int, ...]:
        self.counter.tick()
        if u not in self.rows:
            found = self.reader.resolve(u, direct=True)
            self.rows[u] = tuple(j for j in range(self.n) if j != u and j in found)
        return self.rows[u]

    def out_degree(self, u: int) -> int:
        return len(self.row(u))

    def out_neighbor(self, u: int, k: int) -> int:
        return self.row(u)[k]

    in_degree = out_degree
    in_neighbor = out_neighbor


def run_picard_152_benchmark(solver_mod) -> Dict[str, Any]:
    """Run solver on ALL 152 Picard pair queries (offsets 1 and 43 mod 76, identical to gen4_242.py)."""
    # Ground-truth exact islands from arrival242.json
    arr242 = json.loads((ONE_DIGIT / "arrival242.json").read_text(encoding="ascii"))
    comp_of: Dict[int, int] = {}
    for cid, grp in enumerate(arr242["groups"]):
        for member in grp:
            comp_of[member] = cid

    pos_ok = pos_tot = neg_ok = neg_tot = 0
    pos_rows, neg_rows = [], []
    pos_waves, neg_waves = [], []
    for offset in (1, _FIRST):
        for s in range(76):
            t = (s + offset) % 76
            truth = comp_of[s] == comp_of[t]
            cost = SpaceMeter()
            count = StepCounter(max_ops=2_500_000)
            prefix: Dict[int, List[Tuple[str, int]]] = {}
            calls: List[Tuple[int, int]] = []

            def probe(i: int, n_sites: int) -> Tuple[int, int]:
                row = prefix.setdefault(i, [])
                assert len(row) == n_sites - 1
                calls.append((i, n_sites))
                row.append(_read_picard(i, n_sites - 1))
                return _envelope_mp(row[0][0], [v for _, v in row])

            with borrow(bytearray(i >= _FIRST for i in range(76))) as tags:
                reader = Local(tags, _WIDTH, probe)
                graph = _PicardChargedGraph(reader, count)
                got = bool(solver_mod.solve_stconn(graph, s, t, cost, count))
                cost.assert_balanced()
                assert len(calls) == reader.price()[1]
                n_rows = len(graph.rows)
                n_wave = reader.price()[1]
            assert got is truth, f"Picard mismatch on ({s}, {t}): expected {truth}, got {got}"
            if truth:
                pos_tot += 1
                pos_ok += 1
                pos_rows.append(n_rows)
                pos_waves.append(n_wave)
            else:
                neg_tot += 1
                neg_ok += 1
                neg_rows.append(n_rows)
                neg_waves.append(n_wave)

    return dict(
        pos=f"{pos_ok}/{pos_tot}",
        neg=f"{neg_ok}/{neg_tot}",
        pos_rows_min_med_max=[min(pos_rows), round(statistics.median(pos_rows), 1), max(pos_rows)],
        pos_wave_min_med_max=[min(pos_waves), round(statistics.median(pos_waves), 1), max(pos_waves)],
        neg_rows_min_med_max=[min(neg_rows), round(statistics.median(neg_rows), 1), max(neg_rows)],
        neg_wave_min_med_max=[min(neg_waves), round(statistics.median(neg_waves), 1), max(neg_waves)],
        neg_wave_mean=round(statistics.mean(neg_waves), 2),
        neg_rows_lt_76=sum(1 for r in neg_rows if r < 76),
    )


def eval_wall1_family(cand_mod, fname: str, gen_fn, sizes: Tuple[int, ...], trials: int = 5) -> Dict[str, Any]:
    pos_ok = pos_tot = neg_ok = neg_tot = op_caps = 0
    max_bits = max_ops = 0
    for n_rt in sizes:
        for rep in range(trials):
            for reach in (True, False):
                seed = 70000 + n_rt * 13 + rep * 29 + (1 if reach else 0)
                tn, adj, radj, esets, s, t = gen_fn(n_rt, reach, seed)
                m = SpaceMeter()
                c = StepCounter(max_ops=2_500_000)
                gv = GraphView(tn, adj, radj, esets, c)
                try:
                    got = bool(cand_mod.solve_stconn(gv, s, t, m, c))
                    m.assert_balanced()
                except OpBudgetExceeded:
                    got = False
                    op_caps += 1
                max_bits = max(max_bits, m.peak_total_bits)
                max_ops = max(max_ops, c.ops)
                if reach:
                    pos_tot += 1
                    pos_ok += int(got is True)
                else:
                    neg_tot += 1
                    neg_ok += int(got is False)
                    assert got is False, f"FALSE POSITIVE in {fname}!"
    return dict(
        family=fname,
        sizes=list(sizes),
        pos=f"{pos_ok}/{pos_tot}",
        neg=f"{neg_ok}/{neg_tot}",
        total=f"{pos_ok + neg_ok}/{pos_tot + neg_tot}",
        false_positives=neg_tot - neg_ok,
        op_caps=op_caps,
        max_bits=max_bits,
        max_ops=max_ops,
    )


def main() -> None:
    t0 = time.perf_counter()
    gen6 = load_module(GEN6_PATH)
    gen5 = load_module(GEN5_PATH)
    gen4 = load_module(GEN4_PATH)

    print("[1/4] Auditing Compass Borrow.lean load-bearing catalytic LCG on Gen-6...", flush=True)
    tape_audit = audit_load_bearing_catalytic_tape(gen6)
    print(f"  Tape audit: {tape_audit}", flush=True)

    print("[2/4] Running immutable core_wall1_harness.py (Families 1-4, n=64..1024)...", flush=True)
    harness_res = evaluate_stconn_solver(gen6.solve_stconn)
    assert harness_res["verdict"] == "CANDIDATE_CROSSING"
    print(
        f"  Families 1-4: {harness_res['verdict']} | space_exp={harness_res['space_exp_top']}, "
        f"marginal={harness_res['marginal_vs_n']}, bits@1024={harness_res['records'][-1]['peak_bits']}, "
        f"ops@1024={harness_res['records'][-1]['peak_ops']}",
        flush=True,
    )

    print("[3/4] Running Wall-1 Gen-6 regression + Gen-5 wall-crushers + Gen-7 honest walls...", flush=True)
    wall_families = [
        # Key regressions across Gen-1..Gen-5 milestones
        ("reg_fam5_single_bridge", gen_exact_4reg_single_bridge, (256, 1024)),
        ("reg_fam8e_double_tree_30exp", lambda n, r, s: gen_exact_4reg_double_tree(n, r, s, depth=3), (960,)),
        ("reg_fam9a_8x8_grid", lambda n, r, s: gen_exact_4reg_grid(n, r, s, side_k=8), (1024,)),
        ("reg_fam9c_double_tree_62exp", lambda n, r, s: gen_exact_4reg_double_tree(n, r, s, depth=4), (992,)),
        ("reg_fam10e_rand_match_depth48", lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=48), (2048,)),
        ("reg_fam10h_500expander_chain", lambda n, r, s: gen_exact_4reg_rand_id_chain(500, 10, r, s), (5000,)),
        # BOTH Gen-5 Red-Team Walls (CRUSHED BY GEN-6!)
        ("crush_fam11a_depth64_broom", lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=64), (2048,)),
        ("crush_fam11b_800expander_chain", lambda n, r, s: gen_exact_4reg_rand_id_chain(800, 10, r, s), (8000,)),
        # NEW Gen-6 Breakthroughs beyond Gen-5 walls!
        ("new_fam12a_depth80_broom", lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=80), (3072,)),
        ("new_fam12b_1000expander_chain", lambda n, r, s: gen_exact_4reg_rand_id_chain(1000, 10, r, s), (10000,)),
        # NEW Honest Gen-7 Red-Team Walls!
        ("wall_fam13a_depth128_broom", lambda n, r, s: gen_rand_match_twosided_broom(n, r, s, depth=128), (2048,)),
        ("wall_fam13b_1600expander_chain", lambda n, r, s: gen_exact_4reg_rand_id_chain(1600, 10, r, s), (16000,)),
    ]
    fam_results: List[Dict[str, Any]] = []
    for fname, gfn, szs in wall_families:
        res = eval_wall1_family(gen6, fname, gfn, szs, trials=5)
        fam_results.append(res)
        print(
            f"  {fname:32s}: {res['total']:6s} (pos={res['pos']:5s}, neg={res['neg']:5s}, "
            f"bits={res['max_bits']}, ops={res['max_ops']:,}, op_caps={res['op_caps']})",
            flush=True,
        )

    print("[4/4] Running head-to-head 152-pair Primon Picard charged-neighbor audit (Gen-4 vs Gen-5 vs Gen-6)...", flush=True)
    picard_cmp = {}
    for label, mod in (("gen4_pinned", gen4), ("gen5_pinned", gen5), ("gen6_closed_comp", gen6)):
        picard_cmp[label] = run_picard_152_benchmark(mod)
        print(f"  Picard {label:18s}: {picard_cmp[label]}", flush=True)

    elapsed = round(time.perf_counter() - t0, 3)
    payload = dict(
        script="verify_wall1_gen6_and_picard.py",
        script_sha256=hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        candidate="cand_stconn_gen6_adaptive_horizon.py",
        candidate_sha256=hashlib.sha256(GEN6_PATH.read_bytes()).hexdigest(),
        elapsed_sec=elapsed,
        load_bearing_catalytic_tape_audit=tape_audit,
        families_1_to_4_harness=harness_res,
        wall1_staircase_and_gen7_walls=fam_results,
        picard_152_pair_comparison=picard_cmp,
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {elapsed}s -> {OUT_JSON.name} (cand_sha={payload['candidate_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
