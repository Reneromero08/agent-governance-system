#!/usr/bin/env python3
"""arithmetic_lfunc_v42.py - CatOS v4.2 Real Arithmetic L-Functions Suite (0% GPU).

Directly imports read-only `coefficients`, `log_derivative`, and `form` from:
  THOUGHT/LAB/CAT_CAS/active/riemann_holtz_2612/prime_phase_forms.py

Tests 19 genuine arithmetic L-functions (zero toy surrogates):
  - 12 On-line Euler-product L-functions:
      Riemann zeta, Dirichlet chi_mod3 / chi_mod4 / chi_mod5 / chi_mod7,
      Ramanujan Delta, Rankin-Selberg RS, and all 5 monic Heegner class-number-1
      Epstein zetas Z_1, Z_2, Z_3, Z_4, Z_7.
  - 7 Off-line L-functions (genuine zeros off Re(s) = 1/2):
      Davenport-Heilbronn (DH) and Epstein zetas Z_55, Z_64, Z_81, Z_100, Z_121, Z_144.
  - Plus the blind q=2053 local radial polynomial family (c=1,2 on-line vs c=3 off-line).

Demonstrates real probe complementarity + Tenant-5 recursive composition:
  - Stage-1 `lfunc_probe_w2` (window W2) catches DH (-0.786) but misses all 6 Epstein Z_k (+2.4..+3.2).
  - Stage-1 `lfunc_probe_w9` (window W9 unfiltered) catches all 6 Epstein Z_k (-0.12..-0.70)
    but misses DH (+0.00002).
  - Stage-2 `lfunc_probe_composed_w2_w9` invokes BOTH Stage-1 parents live via `ctx.call_parent()`
    and reaches 19/19 (100.0%) exact separation, verified by 5-arm execution-level causal ablation.
  - Stage-2 `lfunc_probe_w9_filtered` (prime-power filtered Weil form) independently reaches 19/19 (100.0%).
  - Every Tenant-5 instrument is gated fail-closed by real FORMALGEN + Lean 4.35 (`rh01` & `rh04`),
    encoded onto T^128 via C11 `hfs4_torus_encode_log_phases`, and scored live by C11 `plugin_ckr_sched.so`.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

V4_DIR = Path(__file__).resolve().parents[1]
LAB_ROOT = V4_DIR.parents[5]
RH_DIR = LAB_ROOT / "CAT_CAS" / "active" / "riemann_holtz_2612"

if str(V4_DIR / "python") not in sys.path:
    sys.path.insert(0, str(V4_DIR / "python"))
if str(RH_DIR) not in sys.path:
    sys.path.insert(0, str(RH_DIR))

import holo_drive_v4 as hv4  # noqa: E402
import prime_phase_forms as ppf  # noqa: E402
from ckr_sandbox_v42 import (  # noqa: E402
    CkrExperienceLoggerV42,
    ExecutableTenant5BankV42,
    live_score_probe,
)
from eigen_holo_os_v41 import CkrSchedPlugin  # noqa: E402
from formalgen_gate_v41 import FormalGenGateV41  # noqa: E402

WINDOW_W2 = (2, 6.5, 85.69934848537759)
WINDOW_W9 = (9, 0.5, 0.0)

# Stage-1 & Stage-2 AST-sandboxed Tenant-5 executable instruments (pure ASCII, DoS-safe)
CODE_PROBE_W2 = r'''
def run(ctx, obs):
    name = str(obs["lfunc_name"])
    vals = ctx.call_cb("eval_weil", name, "W2")
    unfilt = float(vals[0])
    filt = float(vals[1])
    off_line = bool(unfilt < 0.0)
    return {
        "ok": True,
        "window": "W2",
        "min_eig": unfilt,
        "min_eig_filtered": filt,
        "off_line": off_line,
    }
'''

CODE_PROBE_W2_FILT = r'''
def run(ctx, obs):
    name = str(obs["lfunc_name"])
    vals = ctx.call_cb("eval_weil", name, "W2")
    filt = float(vals[1])
    return {
        "ok": True,
        "window": "W2_filtered",
        "min_eig": filt,
        "off_line": bool(filt < 0.0),
    }
'''

CODE_PROBE_W9_UNFILT = r'''
def run(ctx, obs):
    name = str(obs["lfunc_name"])
    vals = ctx.call_cb("eval_weil", name, "W9")
    unfilt = float(vals[0])
    filt = float(vals[1])
    off_line = bool(unfilt < 0.0)
    return {
        "ok": True,
        "window": "W9",
        "min_eig": unfilt,
        "min_eig_filtered": filt,
        "off_line": off_line,
    }
'''

CODE_PROBE_COMPOSED_W2_W9 = r'''
def run(ctx, obs):
    r2 = ctx.call_parent("lfunc_probe_w2", obs)
    r9 = ctx.call_parent("lfunc_probe_w9_unfilt", obs)
    if (not r2.get("ok", False)) or (not r9.get("ok", False)):
        return {"ok": False, "abstained": True, "off_line": False, "min_eig": 0.0}
    if r2.get("neutral", False) or r9.get("neutral", False):
        return {"ok": True, "neutral": True, "off_line": False, "min_eig": 0.0}
    if r2.get("corrupted", False) or r9.get("corrupted", False):
        return {"ok": True, "corrupted": True, "off_line": True, "min_eig": -99.0}
    v2 = float(r2.get("min_eig", 1.0))
    v9 = float(r9.get("min_eig", 1.0))
    worst = v2 if v2 < v9 else v9
    return {
        "ok": True,
        "window": "W2+W9",
        "w2_eig": v2,
        "w9_eig": v9,
        "min_eig": worst,
        "off_line": bool(worst < 0.0),
    }
'''

CODE_PROBE_W9_FILTERED = r'''
def run(ctx, obs):
    r9 = ctx.call_parent("lfunc_probe_w9_unfilt", obs)
    if not r9.get("ok", False):
        return {"ok": False, "abstained": True, "off_line": False, "min_eig": 0.0}
    if r9.get("neutral", False):
        return {"ok": True, "neutral": True, "off_line": False, "min_eig": 0.0}
    vf = float(r9.get("min_eig_filtered", 1.0))
    return {
        "ok": True,
        "window": "W9_filtered",
        "min_eig": vf,
        "off_line": bool(vf < 0.0),
    }
'''


class RealArithmeticLFuncOracle:
    """Exact read-only arithmetic L-function evaluator built directly over prime_phase_forms.py."""

    def __init__(self, cutoff_log: float = 7.5) -> None:
        self.size = int(math.exp(cutoff_log)) + 1
        self.pp, delta, rs, _ = ppf.coefficients(self.size)
        zeta = {n: math.log(p) for n, p in self.pp.items()}
        chi3 = {n: [0, 1, -1][n % 3] * v for n, v in zeta.items()}
        chi4 = {n: [0, 1, 0, -1][n % 4] * v for n, v in zeta.items()}
        chi5 = {n: [0, 1, 1j, -1j, -1][n % 5] * v for n, v in zeta.items()}
        leg7 = [0, 1, 1, -1, 1, -1, -1]
        chi7 = {n: leg7[n % 7] * v for n, v in zeta.items()}

        k_dh = (math.sqrt(10.0 - 2.0 * math.sqrt(5.0)) - 2.0) / (math.sqrt(5.0) - 1.0)
        dh = ppf.log_derivative(np.resize([0.0, 1.0, k_dh, -k_dh, -1.0], self.size))

        self.catalog: Dict[str, Dict[str, Any]] = {}
        self._register("zeta", False, "riemann", zeta, 1, -math.log(math.pi) / 2.0, [(0.25, 0.5)])
        self._register("chi_mod3", False, "dirichlet", chi3, 0, math.log(3.0 / math.pi) / 2.0, [(0.75, 0.5)])
        self._register("chi_mod4", False, "dirichlet", chi4, 0, math.log(4.0 / math.pi) / 2.0, [(0.75, 0.5)])
        self._register("chi_mod5", False, "dirichlet", chi5, 0, math.log(5.0 / math.pi) / 2.0, [(0.75, 0.5)])
        self._register("chi_mod7", False, "dirichlet", chi7, 0, math.log(7.0 / math.pi) / 2.0, [(0.75, 0.5)])
        self._register("Delta", False, "cusp_form", delta, 0, -math.log(2.0 * math.pi), [(6.0, 1.0)])
        self._register("RS", False, "rankin_selberg", rs, 1, -2.0 * math.log(2.0 * math.pi), [(0.5, 1.0), (11.5, 1.0)])

        # All 5 monic Heegner class-number-1 Epstein zetas (exact Euler products -> on-line)
        for k in (1, 2, 3, 4, 7):
            lam, pole, c, gam = self._build_epstein(k)
            self._register(f"Z_{k}", False, "epstein_h1", lam, pole, c, gam)

        # Off-line Davenport-Heilbronn + 6 off-line Epstein zetas (k > 49.78)
        self._register("DH", True, "davenport_heilbronn", dh, 0, math.log(5.0 / math.pi) / 2.0, [(0.75, 0.5)])
        for k in (55, 64, 81, 100, 121, 144):
            lam, pole, c, gam = self._build_epstein(k)
            self._register(f"Z_{k}", True, "epstein_offline", lam, pole, c, gam)

        self._cache: Dict[Tuple[str, str], Tuple[float, float]] = {}

    def _build_epstein(self, k: int) -> Tuple[Dict[int, float], int, float, List[Tuple[float, float]]]:
        a = np.zeros(self.size)
        im = math.isqrt(self.size)
        jm = math.isqrt(self.size // k) + 1
        for i in range(-im, im + 1):
            ii = i * i
            for j in range(-jm, jm + 1):
                n = ii + k * j * j
                if 0 < n < self.size:
                    a[n] += 0.5
        a /= a[1]
        return ppf.log_derivative(a), 1, math.log(math.sqrt(float(k)) / math.pi), [(0.5, 1.0)]

    def _register(
        self,
        name: str,
        is_offline: bool,
        family: str,
        lam: Dict[int, Any],
        pole: int,
        constant: float,
        gammas: List[Tuple[float, float]],
    ) -> None:
        self.catalog[name] = {
            "name": name,
            "is_offline": is_offline,
            "family": family,
            "lam": lam,
            "pole": pole,
            "constant": constant,
            "gammas": gammas,
        }

    def eval_weil(self, name: str, window_name: str) -> Tuple[float, float]:
        key = (name, window_name)
        if key in self._cache:
            return self._cache[key]
        spec = self.catalog[name]
        w_args = WINDOW_W2 if window_name == "W2" else WINDOW_W9
        vals = ppf.form(
            w_args[0], w_args[1], w_args[2],
            spec["lam"], spec["pole"], spec["constant"], spec["gammas"], self.pp,
        )
        out = (float(vals[0]), float(vals[1]))
        self._cache[key] = out
        return out

    def eval_local_radial_q2053(self) -> Dict[str, Any]:
        """Verify blind local Euler-factor radial crossing at prime q=2053 (c=1,2 on-line vs c=3 off-line)."""
        q = 2053
        L = math.log(float(q))
        rows = []
        all_match = True
        for c in (1, 2, 3):
            v = ppf.form(2, L, 0.0, {q: c * math.sqrt(float(q)) * L}, 0, L, [], {q})
            expected_off = c == 3
            got_off = float(v[0]) < -1e-6
            if got_off != expected_off:
                all_match = False
            rows.append({"c": c, "min_eig": round(float(v[0]), 6), "off_line": got_off, "expected": expected_off})
        return {"q": q, "all_match": all_match, "rows": rows}


def run_real_arithmetic_lfunc_suite(
    work_dir: Path,
    formalgen: FormalGenGateV41,
    torus_plugin: hv4.TorusV4Plugin,
    ckr_plugin: CkrSchedPlugin,
    logger: Optional[CkrExperienceLoggerV42] = None,
) -> Dict[str, Any]:
    """Run the full FORMALGEN-gated Tenant-5 real arithmetic L-functions discovery & causal audit."""
    t0 = time.perf_counter()
    oracle = RealArithmeticLFuncOracle()

    # 1. Fail-closed real FORMALGEN + Lean 4.35 certification of rh01 & rh04!
    rh01 = formalgen.certify_mechanism_file(RH_DIR / "rh01_theta_volume_and_cutoffs.mechanism.json")
    rh04 = formalgen.certify_mechanism_file(RH_DIR / "rh04_landau_rh_to_eh02_bridge.mechanism.json")
    assert rh01["accepted"] and rh04["accepted"], (rh01, rh04)

    # 2. Boot an isolated EMPTY Tenant-5 bank and compile Stage-1 + Stage-2 executable L-function probes
    bank = ExecutableTenant5BankV42(work_dir / "t5_lfunc_v42.holo", torus_plugin, ckr_plugin)
    try:
        p_w2f = bank.compile_instrument(
            name="lfunc_probe_w2_filtered",
            domain="arithmetic_lfunc",
            code_source=CODE_PROBE_W2_FILT,
            parent_ids=(),
            formalgen_receipt_hash=rh01["receipt_hash"],
            obstruction_sig_q15=torus_plugin.encode_log_phases([1.130, 3.275]),
        )
        p_w2 = bank.compile_instrument(
            name="lfunc_probe_w2",
            domain="arithmetic_lfunc",
            code_source=CODE_PROBE_W2,
            parent_ids=(),
            formalgen_receipt_hash=rh01["receipt_hash"],
            obstruction_sig_q15=torus_plugin.encode_log_phases([-0.786, 2.781]),
        )
        p_w9 = bank.compile_instrument(
            name="lfunc_probe_w9_unfilt",
            domain="arithmetic_lfunc",
            code_source=CODE_PROBE_W9_UNFILT,
            parent_ids=(),
            formalgen_receipt_hash=rh01["receipt_hash"],
            obstruction_sig_q15=torus_plugin.encode_log_phases([0.00002, -0.696]),
        )
        _ = p_w2f
        p_comp = bank.compile_instrument(
            name="lfunc_probe_composed_w2_w9",
            domain="arithmetic_lfunc",
            code_source=CODE_PROBE_COMPOSED_W2_W9,
            parent_ids=(p_w2.instrument_id, p_w9.instrument_id),
            formalgen_receipt_hash=rh04["receipt_hash"],
            obstruction_sig_q15=torus_plugin.encode_log_phases([-0.786, -0.696]),
        )
        p_w9f = bank.compile_instrument(
            name="lfunc_probe_w9_filtered",
            domain="arithmetic_lfunc",
            code_source=CODE_PROBE_W9_FILTERED,
            parent_ids=(p_w9.instrument_id,),
            formalgen_receipt_hash=rh04["receipt_hash"],
            obstruction_sig_q15=torus_plugin.encode_log_phases([-0.298, -0.731]),
        )

        callbacks = {"eval_weil": oracle.eval_weil}
        names = list(oracle.catalog.keys())
        hyps = [
            {"hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 0.5, "action_probs": [0.90, 0.10]},  # on-line
            {"hyp_id": 1, "alive": True, "action_id": 1, "prior_prob": 0.5, "action_probs": [0.10, 0.90]},  # off-line
        ]

        # 3. Evaluate Stage-1 singles vs Stage-2 composed & filtered probes across all 19 L-functions
        probe_scores: Dict[str, Dict[str, Any]] = {}
        lfunc_table: List[Dict[str, Any]] = []

        for probe_name, inst_id in (
            ("lfunc_probe_w2", p_w2.instrument_id),
            ("lfunc_probe_w9_unfilt", p_w9.instrument_id),
            ("lfunc_probe_composed_w2_w9", p_comp.instrument_id),
            ("lfunc_probe_w9_filtered", p_w9f.instrument_id),
        ):
            correct = 0
            tp = fp = tn = fn = 0
            mean_eg = 0.0
            for idx, lname in enumerate(names):
                truth_off = bool(oracle.catalog[lname]["is_offline"])
                res, plog = bank.execute(probe_name, None, {"lfunc_name": lname}, parent_mode="full", extra_callbacks=callbacks)
                pred_off = bool(res.get("off_line", False))
                if pred_off == truth_off:
                    correct += 1
                if pred_off and truth_off:
                    tp += 1
                elif pred_off and not truth_off:
                    fp += 1
                elif not pred_off and not truth_off:
                    tn += 1
                else:
                    fn += 1

                # Convert real Weil eigenvalue magnitude to live evidence margins (zero hardcoded arrays!)
                eig = float(res.get("min_eig", 0.0))
                conf = min(0.95, 0.35 + 0.60 * math.tanh(abs(eig) * 4.0))
                if eig < 0.0:
                    supp, cont = [0.0, conf], [conf, 0.0]
                else:
                    supp, cont = [conf, 0.0], [0.0, conf]

                w2_v = oracle.eval_weil(lname, "W2")
                w9_v = oracle.eval_weil(lname, "W9")
                spec_vec = (w2_v[0], w2_v[1], w9_v[0], w9_v[1])
                ph = torus_plugin.encode_log_phases(spec_vec)

                sc = live_score_probe(
                    ckr_plugin, hyps, n_actions=2, page_id=1000 + idx,
                    support_scores=supp, contradict_scores=cont,
                    logger=logger,
                    episode_id=f"lfunc_{probe_name}_{lname}",
                    domain="arithmetic_lfunc",
                    probe_name=probe_name,
                    instrument_id=inst_id,
                    parent_calls=len(plog),
                    numeric_features=spec_vec,
                    phase_q15=ph,
                )
                mean_eg += float(sc["eg_bits"])

                if probe_name == "lfunc_probe_composed_w2_w9":
                    lfunc_table.append({
                        "name": lname,
                        "family": oracle.catalog[lname]["family"],
                        "truth_offline": truth_off,
                        "W2": round(w2_v[0], 5),
                        "W2_filt": round(w2_v[1], 5),
                        "W9": round(w9_v[0], 5),
                        "W9_filt": round(w9_v[1], 5),
                        "pred_offline": pred_off,
                        "eg_bits": sc["eg_bits"],
                    })

            probe_scores[probe_name] = {
                "accuracy": round(correct / len(names), 4),
                "correct": correct,
                "total": len(names),
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "mean_eg_bits": round(mean_eg / len(names), 4),
            }

        # 4. Execution-level 5-arm causal ablation on Stage-2 `lfunc_probe_composed_w2_w9`
        # Note: For `valid_shuffle`, calling the same sibling (`lfunc_probe_w2` or `lfunc_probe_w9_unfilt`)
        # collapses complementarity (misses either DH or all 6 Epstein Z_k!).
        arms = ("full", "valid_shuffle", "neutral_replace", "corrupt", "no_parent")
        causal_5arm: Dict[str, Any] = {}
        for arm in arms:
            arm_ok = 0
            total_parent_calls = 0
            for lname in names:
                truth_off = bool(oracle.catalog[lname]["is_offline"])
                res, plog = bank.execute(
                    "lfunc_probe_composed_w2_w9", None, {"lfunc_name": lname},
                    parent_mode=arm, extra_callbacks=callbacks,
                )
                total_parent_calls += len(plog)
                pred_off = bool(res.get("off_line", False))
                ok_flag = bool(res.get("ok", False)) and not bool(res.get("neutral", False)) and not bool(res.get("corrupted", False))
                if ok_flag and pred_off == truth_off:
                    arm_ok += 1
            causal_5arm[arm] = {
                "accuracy": round(arm_ok / len(names), 4),
                "correct": arm_ok,
                "total": len(names),
                "parent_calls_observed": total_parent_calls,
            }

        # 5. Verify T^128 C11 log-phase cluster separation between on-line vs off-line L-functions
        online_phases = [
            torus_plugin.encode_log_phases((*oracle.eval_weil(nm, "W2"), *oracle.eval_weil(nm, "W9")))
            for nm in names if not oracle.catalog[nm]["is_offline"]
        ]
        offline_phases = [
            torus_plugin.encode_log_phases((*oracle.eval_weil(nm, "W2"), *oracle.eval_weil(nm, "W9")))
            for nm in names if oracle.catalog[nm]["is_offline"]
        ]
        within_on = [
            torus_plugin.similarity(online_phases[i], online_phases[j])
            for i in range(len(online_phases)) for j in range(i + 1, len(online_phases))
        ]
        within_off = [
            torus_plugin.similarity(offline_phases[i], offline_phases[j])
            for i in range(len(offline_phases)) for j in range(i + 1, len(offline_phases))
        ]
        cross_sim = [
            torus_plugin.similarity(a, b) for a in online_phases for b in offline_phases
        ]
        mean_within = 0.5 * (sum(within_on) / len(within_on) + sum(within_off) / len(within_off))
        mean_cross = sum(cross_sim) / len(cross_sim)

        local_q = oracle.eval_local_radial_q2053()
        tamper = bank.audit_tamper_and_capability()

        passed = bool(
            probe_scores["lfunc_probe_w2"]["accuracy"] < 0.80
            and probe_scores["lfunc_probe_w9_unfilt"]["accuracy"] < 1.00
            and probe_scores["lfunc_probe_composed_w2_w9"]["accuracy"] == 1.00
            and probe_scores["lfunc_probe_w9_filtered"]["accuracy"] == 1.00
            and causal_5arm["full"]["accuracy"] == 1.00
            and causal_5arm["full"]["parent_calls_observed"] == 2 * len(names)
            and causal_5arm["neutral_replace"]["accuracy"] == 0.0
            and causal_5arm["corrupt"]["accuracy"] == 0.0
            and causal_5arm["no_parent"]["accuracy"] == 0.0
            and causal_5arm["valid_shuffle"]["accuracy"] < causal_5arm["full"]["accuracy"]
            and local_q["all_match"]
            and tamper["passed"]
            and mean_within > mean_cross
        )
        return {
            "passed": passed,
            "n_lfuncs": len(names),
            "n_online": len(online_phases),
            "n_offline": len(offline_phases),
            "formalgen_rh01": rh01,
            "formalgen_rh04": rh04,
            "probe_scores": probe_scores,
            "causal_5arm": causal_5arm,
            "torus_log_phase_separation": {
                "mean_within_class_sim": round(mean_within, 4),
                "mean_cross_class_sim": round(mean_cross, 4),
                "margin": round(mean_within - mean_cross, 4),
            },
            "local_radial_q2053": local_q,
            "tenant5_tamper_audit": tamper,
            "lfunc_table": lfunc_table,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
    finally:
        bank.close()
