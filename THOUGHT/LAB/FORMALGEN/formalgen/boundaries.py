"""Finite boundary observations for the sealed CAT_CAS EH-07, EH-11 and EH-13 records.

None means the input is outside the experiment. The caller may still check
an interface, but cannot promote it to an equation witness.
"""
from __future__ import annotations

from fractions import Fraction

from .costs import LN2_HI, LN2_LO, Point, PointResult, energy_ledger

_HALF_NAT_STEP = Fraction(1, 2 * 10**12)
_HALF_BIT_STEP = Fraction(1, 2 * 10**9)


def observer(src: Point, params: Point) -> PointResult | None:
    """Combine the separately measured tape, Bell boundary and observer examples."""
    if src["H_min_C_bits"] != params["catalytic_tape_qubits_c"] or src["S_A_given_B_bits"] != -4:
        return None
    tracked, bath = params["controlled_bath_qubits"], params["bath_qubits"]
    return {"S_global_bits": Fraction(0), "f_ctrl": tracked / bath}, (
        params["catalytic_tape_qubits_c"], tracked, bath, params["clock_ticks"],
    )


def readout(src: Point, params: Point) -> PointResult | None:
    """Check the measured survival rate independently of the ideal reset calculation."""
    if src["S_global_bits"] != 0 or src["f_ctrl"] != Fraction(1, 2):
        return None
    temp, erased = params["temperature_K"], params["erased_bits_per_cycle"]
    survived, trials = params["surviving_tape_trials"], params["tape_trials"]
    cycle, _ = energy_ledger({"erased_bits": erased, "bath_temp_K": temp})
    reset, (places,) = energy_ledger({"erased_bits": Fraction(1), "bath_temp_K": temp})
    return {"Q_unitary_J": cycle["Q_diss_J"], "winding_survival_prob": survived / trials}, (
        temp, erased, survived, trials, reset["Q_diss_J"], places,
    )


def clock_projection(src: Point, params: Point) -> PointResult | None:
    """Read the complete uniform clock. Only the exact history has this proof."""
    if src["S_global_bits"] != 0 or src["constraint_residual"] != 0:
        return None
    ticks = params["clock_ticks_T"]
    if ticks != 8:
        raise ValueError("expected the eight-tick history")
    bits = Fraction(ticks.numerator.bit_length() - 1)
    return {"evolution_fidelity": Fraction(1), "S_record_prefix_bits": bits}, (ticks,)


def planck_area(src: Point, params: Point) -> PointResult | None:
    """Only one and two bits occur on nontrivial cuts of the five-qubit code."""
    bits = src["rt_mincut_bits"]
    if bits not in (1, 2):
        return None
    scale = params["area_per_bit_m2"]
    sq = params["planck_length_squared_m2"]
    if not round(4 * sq * LN2_LO, 81) == scale == round(4 * sq * LN2_HI, 81):
        raise ValueError("area scale disagrees with the Planck conversion")
    return {"A_RT_m2": bits * scale, "wedge_recovery_fid": Fraction(1)}, (scale, sq)


def _bits(nats: Fraction) -> Fraction:
    """Convert a positive twelve-place measurement only if nine bit decimals are unique."""
    bits = round(nats / LN2_LO, 9)
    if not ((bits - _HALF_BIT_STEP) * LN2_HI < nats - _HALF_NAT_STEP
            and nats + _HALF_NAT_STEP < (bits + _HALF_BIT_STEP) * LN2_LO):
        raise ValueError("ambiguous entropy rounding")
    return bits


def first_law(src: Point, params: Point) -> PointResult | None:
    """Check the identity at zero or the fixed direction at a measured amplitude."""
    initial, eps = src["S_A0_bits"], src["eps_amp"]
    if not 0 < initial <= 3:  # full-rank three-qubit reference
        return None
    if eps == 0:
        zero = Fraction(0)
        return {"delta_S_A": zero, "delta_K_A": zero, "S_A_post_bits": initial}, (zero,) * 3

    key = eps * 10**6
    ref = params["S0_nats"]
    if key not in (100, 500, 1000, 5000, 10000, 50000) or initial != _bits(ref):
        return None
    post = params[f"S_post_nats_{key}"]
    ds = post - ref
    dk = params[f"delta_K_nats_{key}"]
    direct = params[f"S_rel_nats_{key}"]
    # The residual combines four independently rounded measurements.
    if not (0 <= dk - ds <= eps**2 and 0 <= direct <= eps**2
            and abs(dk - ds - direct) <= 4 * _HALF_NAT_STEP):
        raise ValueError("inconsistent relative entropy observations")
    return {"delta_S_A": ds, "delta_K_A": dk, "S_A_post_bits": _bits(post)}, (ref, post, direct)
