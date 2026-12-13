"""Exact proposals at full bath control and on the measured ten-site lattice."""
from __future__ import annotations

from fractions import Fraction

from .costs import Point, PointResult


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
