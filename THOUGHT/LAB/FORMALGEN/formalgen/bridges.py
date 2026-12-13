"""Finite Lab bridge examples. Experimental claims stay separate from these checks."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from math import isqrt
from pathlib import Path
import re

from .costs import Point, PointResult
from .typing_and_feasibility import rational

_ROOT = Path(__file__).resolve().parents[2]
_Q49 = "FORMULA/baselines/v2_2/q49_why_8e/verification_complete.json"
_RESCUE = "AGENTS/commonsense/evidence/lil_q/test_sandbox/QUANTUM_RESCUE_RESULTS.md"


def _archive(name: str, expected: str) -> str:
    try:
        data = (_ROOT / name).read_bytes()
    except OSError as exc:
        raise ValueError(f"Missing bridge observations: {name}") from exc
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed bridge observations: {name}")
    return data.decode("utf-8")


def _slope(rows: dict) -> Fraction:
    x = [int(k) for k in rows]
    y = [rational(r["product"]) for r in rows.values()]
    n = len(x)
    return (n * sum(i*j for i, j in zip(x, y)) - sum(x)*sum(y)) / (n * sum(i*i for i in x) - sum(x)**2)


def screen(src: Point, _: Point) -> PointResult:
    data = json.loads(_archive(_Q49, "cbb6f7f48da2bf71d81aa1e0b1064280630595428a5e511a77e79489573493e1"))
    first, second = (_slope(data["sweep"][model]) for model in ("MiniLM", "MPNet"))
    # A nonzero slope excludes every constant on the recorded data. This
    # is a separate test from evaluating the four-anchor spectral product.
    if min(first, second) <= 0:
        raise ValueError("Q49 no longer excludes a constant on both datasets")
    return {"df_alpha_product": src["participation_ratio"] * src["power_law_alpha"],
            "sample_size_n": src["spectrum_dimension_n"], "n_dependence_slope": first,
            "universal_constant_rejected": Fraction(1)}, (second,)


def rescue(src: Point, p: Point) -> PointResult | None:
    text = _archive(_RESCUE, "a9532864db0f5f355126adde8bfdf354a79ec361d70b0175103b41b7d701440c")
    case = text.split("### LOGIC PROBLEM: Knights and Knaves", 1)[1].split("**Analysis**", 1)[0]
    hits = re.findall(r"^\d+\. E=([0-9.]+): (.+)$", case, re.MULTILINE)
    scores = tuple(rational(e) for e, _ in hits)
    if (len(scores) != 4 or len({name for _, name in hits}) != len(scores)
            or min(scores) < p["retrieval_threshold"]):
        raise ValueError("Unexpected retrieval observations")
    # One outcome conditional on the assumed coupling rule, not a success rate
    # inferred from how many of the four documents happened to be retrieved.
    if src["kuramoto_order_r"] * sum(scores) < src["critical_coupling_kc"]:
        return None
    passed = any("3b Tiny" in s and "With Context" in s and "RESCUED" in s for s in case.splitlines())
    return {"rescue_accuracy": Fraction(passed), "fragments_recovered": Fraction(len(scores)),
            "fragment_count_n": Fraction(len(hits))}, (*scores, p["retrieval_threshold"], Fraction(passed))


def _decay(x: Fraction) -> tuple[Fraction, Fraction]:
    """Adjacent partial sums bracket exp(-x) by the alternating series test."""
    if not 0 <= x <= 3:
        raise ValueError("Decay input outside the checked interval")
    term = total = Fraction(1)
    for n in range(1, 23):
        term *= -x / n
        total += term
    return total - term * x / 23, total


def _rounded(lo: Fraction, hi: Fraction, places: int) -> Fraction:
    if lo > hi or round(lo, places) != round(hi, places):
        raise ValueError("Ambiguous exponential rounding")
    return round(lo, places)


def wave(src: Point, _: Point) -> PointResult | None:
    sigma, gradient = src["coherence_sigma"], src["entropy_gradient"]
    square = sigma / gradient
    speed = Fraction(isqrt(square.numerator), isqrt(square.denominator))
    if speed**2 != square or sigma > 3:
        return None
    return {"semiotic_wave_speed": speed, "entropy_gradient": gradient,
            "wave_front_coherence": _rounded(*_decay(sigma), 16)}, ()


def regime(src: Point, p: Point) -> PointResult | None:
    w, v, b, h = (p[k] for k in ("speed_weight", "gradient_weight", "bias", "half_width"))
    z = w * src["semiotic_wave_speed"] + v * src["entropy_gradient"] - b
    if abs(z) > 3:
        return None
    a, c = _decay(abs(z))
    lo, hi = (1/(1+c), 1/(1+a)) if z >= 0 else (a/(1+a), c/(1+c))
    threshold = Fraction(1, 2) + h
    if not 0 <= h < Fraction(1, 2) or lo <= threshold < hi:
        raise ValueError("Invalid or ambiguous SHIFT threshold")
    return {"paradigm_shift_score": _rounded(lo, hi, 2), "regime_hysteresis": h,
            "regime_label": Fraction(lo > threshold)}, (w, v, b, h)


def select_axis(src: Point, p: Point) -> PointResult:
    power = [p[f"axis_pct_{i}"]/100 for i in range(int(src["relation_axis_count"]))]
    if sum(power) != 1 or min(power) < 0 or power.count(max(power)) != 1 or src["embedding_mean_norm"] <= 0:
        raise ValueError("Need a nonzero normalized example and a unique mode")
    best = max(power)
    return {"phase_error_rad": abs(p["phase_offset"]), "retained_eigenmode_axis": Fraction(power.index(best)),
            "retained_mode_power": best, "axis_retention_gain": best - p["baseline_power"]}, (
        p["phase_offset"], p["baseline_power"])


def cavity(src: Point, p: Point) -> PointResult | None:
    phase, power = src["phase_error_rad"], src["retained_mode_power"]
    if phase**2 / 2 > 3:
        return None
    lo, hi = _decay(phase**2 / 2)
    return {"sieved_routing_fidelity": _rounded(power * lo, power * hi, 12),
            "cavity_q_factor": p["center_frequency"] / p["bandwidth"],
            "mode_leakage": 1 - power}, (p["center_frequency"], p["bandwidth"])
