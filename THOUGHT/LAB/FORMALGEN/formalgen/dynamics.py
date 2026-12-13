"""Rational checks for the finite bath, cascade and lattice experiments."""
from __future__ import annotations

from fractions import Fraction

from .costs import Point, PointResult


def cascade(src: Point, params: Point) -> PointResult:
    depth = src["Df"]
    if depth.denominator != 1 or not 1 <= depth <= 6:
        raise ValueError("EH-08 needs an integer depth from 1 to 6")
    floor = params["eps_floor"]
    score = src["E_norm"] * src["sigma_norm"] ** int(depth) / (src["s_norm"] + floor)
    return {"R_dimless": round(score, 12)}, (floor,)


def _fit(x: list[Fraction], y: list[Fraction], *, intercept: bool) -> tuple[Fraction, Fraction]:
    """Return OLS slope and R², using the centered total variation in both fits."""
    n = len(x)
    mx, my = (sum(x) / n, sum(y) / n) if intercept else (0, 0)
    xx = sum((u - mx)**2 for u in x)
    xy = sum((u - mx)*(v - my) for u, v in zip(x, y, strict=True))
    total = sum(v*v for v in y) - sum(y)**2 / n
    if xx <= 0 or total <= 0:
        raise ValueError("degenerate EH-14 series")
    slope = xy / xx
    rss = sum((v - my - slope*(u - mx))**2 for u, v in zip(x, y))
    return slope, 1 - rss / total


def cft_fit(src: Point, params: Point) -> PointResult | None:
    if src["n_sites"] != params["n_sites"]:
        return None
    sizes = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    slope, ads = _fit([params[f"chord_log_{i}"] for i in sizes],
                      [params[f"entropy_{i}"] for i in sizes], intercept=True)
    _, boost = _fit([params[f"boost_{j}"] for j in range(1, 16)],
                    [params[f"hopping_{j}"] for j in range(1, 16)], intercept=False)
    target = params["exact_central_charge_c"]
    if abs(3*slope - target) >= Fraction(1, 100) or ads <= Fraction(9999, 10000) or boost <= Fraction(995, 1000):
        raise ValueError("EH-14 fit outside the declared tolerances")
    return {"central_charge_c": round(3*slope, 6), "ads2_R2": round(ads, 8),
            "bw_boost_R2": round(boost, 6)}, (target,)


def full_control(src: Point, params: Point) -> PointResult | None:
    """Only a completely tracked bath has the exact inverse used here."""
    if src["S_global_bits"] != 0 or src["f_ctrl"] != 1:
        return None
    system = params["n_system_qubits"]
    bath = params["n_bath_qubits"]
    tracked = bath * src["f_ctrl"]
    return {
        "F_restore": Fraction(1), "S_sys_post_bits": Fraction(0),
        "S_global_post_bits": src["S_global_bits"],
    }, (system, bath, tracked)


def lattice_cone(src: Point, params: Point) -> PointResult | None:
    """Fit t = t0 + x/v on the recorded grid and check both outside signals."""
    sites = src["n_sites"]
    if sites != params["n_sites"] or src["S_origin_bits"] != 0:
        return None
    x = list(range(1, int(sites)))
    times = [params[f"arrival_t_{i}"] for i in x]
    n = len(x)
    xx = n * sum(i*i for i in x) - sum(x)**2
    xy = n * sum(i*t for i, t in zip(x, times)) - sum(x) * sum(times)
    yy = n * sum(t*t for t in times) - sum(times)**2
    if xy <= 0 or yy <= 0 or 100 * xy**2 <= 98 * xx * yy:
        raise ValueError("invalid arrival-time fit")
    clean, dirty = params["max_outside_clean"], params["max_outside_dirty"]
    asym = params["max_measured_asymmetry_bits"]
    if not (0 <= clean < Fraction(1, 10000) and 0 <= dirty < Fraction(1, 10000) and asym == 0):
        raise ValueError("outside signal or measured symmetry check failed")
    return {
        "v_LR": xx / xy, "janus_asym_bits": asym, "n_sites_post": sites,
        "S_global_post_bits": Fraction(0),
    }, (clean, dirty, asym)
