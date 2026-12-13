"""Finite RH experiment measurements and the EH-02 winding readout.

The analytic hypotheses, particularly estimate (A), are inputs. These
functions check the recorded samples only. They make no claim about all zeros.
"""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path

from .costs import Point, PointResult
from .typing_and_feasibility import rational


def measurements(stage: int, data: dict) -> dict:
    """Project simulator output to the measured parameters of a finite law."""
    if stage == 1:
        a, b = data["lemma_41_two_cutoffs"], data["proposition_51_adelic_volume"]
        return dict(modulus_Q=a["Q_mod"], phi_Q=a["phi_Q"], observed_rank=b["subspace_rank_n"],
                    min_slack=b["prop51_min_slack"], trials=b["prop51_twisted_trials"],
                    violations=b["prop51_violations"], identity_err=a["lemma41_identity_err"],
                    max_basis_err=b["max_basis_invariance_err"])
    if stage == 2:
        a = data["lemma_21_quadrature"]
        row = a["pole_preservation_rows"][-1]
        return dict(delta=row["s_minus_beta"], q_pole=row["Q_pole_fourth_power"],
                    m_pole=row["M_pole_exact"], limit_err=a["holomorphic_diff_vs_4gamma_err"],
                    max_tail=max(r["j16_over_j2_err_ratio"] for r in a["sigma_quadrature_rows"]))
    if stage == 3:
        a = data["lemma_31_large_sieve"]
        rows = a["mollifier_sweep_rows"]
        if [r["U_mollifier"] for r in rows] != [6, 12, 24, 48]:
            raise ValueError("Unexpected twist sweep")
        n = rows[-1]["n_prime_twists"]
        rate = rational(rows[-1]["good_twist_survival_frac"])
        count = round(n * rate)
        if (rate != rational(a["u48_good_twist_survival_frac"])
                or abs(Fraction(count, n) - rate) > Fraction(1, 2_000_000)):
            raise ValueError("Inconsistent twist totals")
        return dict(prime_count=n, good_count=count, cancel_err=a["max_mobius_cancellation_err"],
                    **{f"mean_{r['U_mollifier']}": r["mean_Pd_sq"] for r in rows})
    if stage == 4:
        a = data["theorem_11_landau_and_eh02_bridge"]
        rows = a["right_half_strip_contours"]
        if len(rows) != 3 or any(r["winding_W"] != 0 for r in rows):
            raise ValueError("Expected three zero-winding right-strip contours")
        if min(r["puncture_radius_r_min"] for r in rows) != a["min_right_strip_puncture_radius"]:
            raise ValueError("Inconsistent contour minimum")
        return {f"{name}_{i}": r[field] for i, r in enumerate(rows, 1)
                for name, field in (("phase", "total_phase_rad"), ("radius", "puncture_radius_r_min"))}
    raise ValueError("Unknown RH experiment")


def _check_sample(path: Path, data: dict, stage: int) -> None:
    from .loader import mechanism_from_json
    from .equations import record_obligations

    record = mechanism_from_json(path)
    params = {k: rational(v) for law in record.morphisms for k, v in law.parameters}
    if (data["experiment"] != f"RH-{stage:02d}" or not record.mechanism_id.startswith(f"cat_cas_rh{stage:02d}_") or
            any(params.get(k) != rational(v) for k, v in measurements(stage, data).items())):
        raise ValueError(f"RH-{stage:02d} replay disagrees with the registered measurements")
    checks = record_obligations(record)
    if checks.opaque_laws or checks.unresolved:
        raise ValueError("Unverified RH experiment record")


def check_replay(path: Path, data: dict, stage: int) -> str | None:
    """Require the measured inputs and every preceding seal before publishing."""
    from .diagnostics import audit_evidence_file

    _check_sample(path, data, stage)
    parent = None
    for i in range(1, stage):
        source = path.with_name(f"evidence_rh{i:02d}.json")
        issues = audit_evidence_file(source)
        if issues:
            raise ValueError(f"Invalid upstream RH-{i:02d} evidence: {issues}")
        upstream = json.loads(source.read_bytes())
        cert = upstream["formalgen_certification"]
        _check_sample(path.with_name(cert["mechanism_file"]), upstream, i)
        if cert["upstream_receipt_hash"] != (parent or ""):
            raise ValueError("Incorrect RH evidence order")
        parent = upstream["receipt"]["receipt_hash"]
    return parent


def volume(src: Point, p: Point) -> PointResult:
    if (p["observed_rank"] != src["column_rank_n"] or p["violations"] or p["trials"] != 20
            or p["min_slack"] <= 0):
        raise ValueError("Incorrect volume calibration")
    return {"volume_margin": p["min_slack"], "alpha_scale": src["alpha_scale"]}, (
        p["modulus_Q"], p["phi_Q"], p["observed_rank"], p["min_slack"], p["trials"], p["violations"])


def cutoff(src: Point, p: Point) -> PointResult:
    theta = Fraction(1, 2) + 5 * src["alpha_scale"]
    return {"theta_exp": theta, "cutoff_err": p["identity_err"], "basis_inv_err": p["max_basis_err"]}, (
        p["identity_err"], p["max_basis_err"])


def mellin(src: Point, p: Point) -> PointResult:
    ratio = round(p["q_pole"] / p["m_pole"], 9)
    return {"theta_exp": src["theta_exp"], "pole_ratio": ratio,
            "quadrature_abscissa": p["critical_abscissa"]}, (
        p["delta"], p["q_pole"], p["m_pole"], p["limit_err"], p["max_tail"])


def twist(src: Point, p: Point) -> PointResult:
    rate = round(p["good_count"] / p["prime_count"], 6)
    means = tuple(p[f"mean_{n}"] for n in (6, 12, 24, 48))
    if not all(x > y for x, y in zip(means, means[1:])) or rate <= Fraction(95, 100):
        raise ValueError("Twist measurements fail the declared test")
    return {"theta_exp": src["theta_exp"], "good_twist_frac": rate,
            "mobius_cancel_err": p["cancel_err"]}, (p["prime_count"], p["good_count"], *means)


def contour(src: Point, p: Point) -> PointResult:
    boxes = [(p[f"radius_{i}"], p[f"phase_{i}"]) for i in (1, 2, 3)]
    radius, phase = min(boxes)
    if radius <= Fraction(1, 20) or any(abs(x) >= Fraction(1, 10**10) for _, x in boxes):
        raise ValueError("Invalid right-strip contour sample")
    return {"total_phase_rad": phase, "puncture_radius": radius, "critical_line_re": Fraction(1, 2)}, (
        p["phi_Q"], *(x for pair in boxes for x in pair))


def winding(src: Point, p: Point) -> PointResult | None:
    """Check a unique nearest turn even at the two ends of the 2π interval."""
    angle = src["total_phase_rad"] if "total_phase_rad" in src else src["perturbed_phase_rad"]
    lo = Fraction("6.283185307179586")
    hi = lo + Fraction(1, 10**15)
    if p.get("gap_rad", lo) != lo:
        raise ValueError("Unexpected winding gap")
    n = round(angle / lo)
    if any(2 * abs(angle - n * gap) >= gap for gap in (lo, hi)):
        return None
    return {"winding_int": Fraction(n)}, ()
