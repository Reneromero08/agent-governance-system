"""Interface typing s(x) = (N(l_x), d_x, c_x) and joint linear/rational feasibility.

Implements FormalGen (arXiv:2611.41809v1) Methods 'Graph construction and comparison':
  1. Field signature matching: s(x) == s(y) on normalized label, SI/domain
     dimension vector, and mathematical type.
  2. Required-input completeness check for directed object pairs (donor -> recipient).
  3. Joint bounds + linear-constraint feasibility check using HiGHS LP
     (scipy.optimize.linprog) backed by exact rational (fractions.Fraction)
     verification of the candidate witness state.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

from .schema import DimensionVec, FieldSpec, LinearConstraint, ObjectSpec

_PUNCT_RE = re.compile(r"[^a-z0-9]+")

# Canonical alias map N(l_x) uniting terminology across Lab doors & physics benchmarks.
DEFAULT_LABEL_ALIASES: Dict[str, str] = {
    "df": "participation_ratio",
    "d_f": "participation_ratio",
    "effective_dimension": "participation_ratio",
    "effective_rank": "participation_ratio",
    "pr": "participation_ratio",
    "ck": "cumulative_variance_spectrum",
    "c_k": "cumulative_variance_spectrum",
    "cum_var": "cumulative_variance_spectrum",
    "eigen_spectrum": "cumulative_variance_spectrum",
    "spectral_slope": "power_law_alpha",
    "alpha": "power_law_alpha",
    "decay_exponent": "power_law_alpha",
    "phase_error": "phase_error_rad",
    "phase_angle": "phase_angle_rad",
    "theta": "phase_angle_rad",
    "order_param": "kuramoto_order_r",
    "kuramoto_r": "kuramoto_order_r",
    "coupling_strength": "coupling_k",
    "critical_coupling": "critical_coupling_kc",
    "nabla_s": "entropy_gradient",
    "semiotic_mass": "entropy_gradient",
    "entropy_dispersion": "entropy_gradient",
    "coherence": "coherence_sigma",
    "sigma": "coherence_sigma",
    "wave_speed": "semiotic_wave_speed",
    "c_sem": "semiotic_wave_speed",
    "shift_score": "paradigm_shift_score",
    "receipt": "catalytic_receipt_hash",
    "receipt_hash": "catalytic_receipt_hash",
    "state_hash": "substrate_sha256",
    "substrate_hash": "substrate_sha256",
    "flexural_rigidity": "flexural_rigidity",
    "bending_rigidity": "flexural_rigidity",
    "fiber_angle": "fiber_orientation_rad",
    "bend_angle": "bend_angle_rad",
    "youngs_modulus": "radial_modulus_profile",
    "modulus_profile": "radial_modulus_profile",
    # Canonical entropy, quantum information, and catalytic tape wire aliases
    "catalytic_min_entropy_bits": "catalytic_min_entropy_bits",
    "dirty_tape_min_entropy": "catalytic_min_entropy_bits",
    "min_entropy_bits": "catalytic_min_entropy_bits",
    "global_entropy_bits": "global_entropy_bits",
    "global_bulk_entropy_bits": "global_entropy_bits",
    "conditional_entropy_bits": "conditional_entropy_bits",
    "quantum_conditional_entropy": "conditional_entropy_bits",
    "wall_conditional_entropy_bits": "conditional_entropy_bits",
    "dissipated_heat_j": "dissipated_heat_j",
    "cycle_dissipation_j": "dissipated_heat_j",
    "boundary_entropy_bits": "boundary_entropy_bits",
    "rt_entanglement_bits": "boundary_entropy_bits",
    "reversal_fidelity": "restoration_fidelity",
    "conditional_evolution_fidelity": "restoration_fidelity",
    "internal_fine_fidelity": "restoration_fidelity",
}

FieldSignature = Tuple[str, Tuple[int, int, int, int, int, int, int, str], str]


def canonical_wire_vocabulary(
    aliases: Optional[Mapping[str, str]] = None,
) -> Dict[str, List[str]]:
    """Return sorted map of canonical wire label -> sorted list of accepted aliases."""
    table = DEFAULT_LABEL_ALIASES if aliases is None else aliases
    grouped: Dict[str, List[str]] = {}
    for alias, canon in table.items():
        grouped.setdefault(canon, [])
        if alias not in grouped[canon]:
            grouped[canon].append(alias)
    return {k: sorted(v) for k, v in sorted(grouped.items())}


def normalize_label(label: str, aliases: Optional[Mapping[str, str]] = None) -> str:
    """Standardize capitalization/punctuation and apply alias canonicalization N(l_x)."""
    cleaned = _PUNCT_RE.sub("_", label.strip().lower()).strip("_")
    table = DEFAULT_LABEL_ALIASES if aliases is None else aliases
    return table.get(cleaned, cleaned)


def field_signature(
    field_spec: FieldSpec,
    aliases: Optional[Mapping[str, str]] = None,
) -> FieldSignature:
    """Exact FormalGen comparison signature s(x) = (N(l_x), d_x, c_x)."""
    return (
        normalize_label(field_spec.label, aliases=aliases),
        field_spec.dim.as_tuple(),
        field_spec.math_type,
    )


def fields_type_compatible(
    donor_field: FieldSpec,
    recipient_field: FieldSpec,
    aliases: Optional[Mapping[str, str]] = None,
) -> bool:
    return field_signature(donor_field, aliases) == field_signature(recipient_field, aliases)


@dataclass(frozen=True)
class TypingMatchReport:
    donor_object: str
    recipient_object: str
    matched_bindings: Tuple[Tuple[str, str], ...]  # (donor_field_name, recipient_field_name)
    unfilled_required: Tuple[str, ...]
    label_only_matches: int
    typed_matches: int
    all_required_filled: bool


def match_object_interfaces(
    donor: ObjectSpec,
    recipient: ObjectSpec,
    aliases: Optional[Mapping[str, str]] = None,
) -> TypingMatchReport:
    """Check directed field transfer from donor output object to recipient input object."""
    bindings: List[Tuple[str, str]] = []
    unfilled: List[str] = []
    label_only = 0
    typed_count = 0

    donor_by_sig: Dict[FieldSignature, FieldSpec] = {}
    donor_labels = set()
    for df in donor.fields:
        sig = field_signature(df, aliases)
        donor_by_sig.setdefault(sig, df)
        donor_labels.add(sig[0])

    for rf in recipient.fields:
        rsig = field_signature(rf, aliases)
        if rsig[0] in donor_labels:
            label_only += 1
        matched_df = donor_by_sig.get(rsig)
        if matched_df is not None:
            typed_count += 1
            bindings.append((matched_df.name, rf.name))
        elif rf.required:
            unfilled.append(rf.name)

    return TypingMatchReport(
        donor_object=donor.object_id,
        recipient_object=recipient.object_id,
        matched_bindings=tuple(bindings),
        unfilled_required=tuple(unfilled),
        label_only_matches=label_only,
        typed_matches=typed_count,
        all_required_filled=(len(unfilled) == 0 and len(bindings) > 0),
    )


@dataclass(frozen=True)
class FeasibilityResult:
    feasible: bool
    reason: str
    witness: Optional[Dict[str, float]]
    exact_rational_verified: bool
    omitted_nonlinear_constraints: Tuple[str, ...]


def _verify_rational_witness(
    var_names: Sequence[str],
    bounds: Sequence[Tuple[Optional[float], Optional[float], bool, bool]],
    constraints: Sequence[Tuple[Dict[str, float], str, float]],
    candidate: Sequence[float],
) -> bool:
    """Verify candidate point in exact rational arithmetic (fractions.Fraction)."""
    vals: Dict[str, Fraction] = {}
    for name, val, (lo, hi, slo, shi) in zip(var_names, candidate, bounds):
        if not math.isfinite(val):
            return False
        fv = Fraction(val).limit_denominator(10**9)
        vals[name] = fv
        if lo is not None:
            flo = Fraction(lo).limit_denominator(10**9)
            if slo:
                if not (fv > flo):
                    return False
            elif fv < flo:
                return False
        if hi is not None:
            fhi = Fraction(hi).limit_denominator(10**9)
            if shi:
                if not (fv < fhi):
                    return False
            elif fv > fhi:
                return False

    for coeff_map, sense, rhs in constraints:
        lhs = sum(Fraction(c).limit_denominator(10**9) * vals[k] for k, c in coeff_map.items())
        frhs = Fraction(rhs).limit_denominator(10**9)
        if sense == "<=" and not (lhs <= frhs):
            return False
        if sense == ">=" and not (lhs >= frhs):
            return False
        if sense == "==" and lhs != frhs:
            return False
    return True


def check_joint_feasibility(
    donor: ObjectSpec,
    recipient: ObjectSpec,
    bindings: Sequence[Tuple[str, str]],
    strict_margin: float = 1e-6,
) -> FeasibilityResult:
    """Check whether donor and recipient admit a shared state satisfying both domains.

    Merges bound variables according to ``bindings`` (donor_field == recipient_field),
    checks separate bounds first, then solves joint linear constraints via HiGHS LP
    and confirms the witness in exact rational arithmetic.
    """
    if not donor.has_recorded_domain() or not recipient.has_recorded_domain():
        return FeasibilityResult(
            feasible=False,
            reason="missing_recorded_domain",
            witness=None,
            exact_rational_verified=False,
            omitted_nonlinear_constraints=(),
        )

    # Build unified variable table:
    # donor fields use key "d:<name>", recipient unbound fields use "r:<name>",
    # and bound recipient fields alias directly to their donor variable "d:<donor_name>".
    bind_r_to_d = {rname: dname for dname, rname in bindings}
    var_index: Dict[str, int] = {}
    var_names: List[str] = []
    # bounds[i] = [lo, hi, strict_lo, strict_hi]
    var_bounds: List[List[Any]] = []

    def _ensure_var(vkey: str, fspec: FieldSpec) -> int:
        if vkey not in var_index:
            idx = len(var_names)
            var_index[vkey] = idx
            var_names.append(vkey)
            var_bounds.append([fspec.lower, fspec.upper, fspec.strict_lower, fspec.strict_upper])
            return idx
        idx = var_index[vkey]
        cur_lo, cur_hi, cur_slo, cur_shi = var_bounds[idx]
        if fspec.lower is not None:
            if cur_lo is None or fspec.lower > cur_lo:
                cur_lo = fspec.lower
                cur_slo = fspec.strict_lower
            elif fspec.lower == cur_lo:
                cur_slo = cur_slo or fspec.strict_lower
        if fspec.upper is not None:
            if cur_hi is None or fspec.upper < cur_hi:
                cur_hi = fspec.upper
                cur_shi = fspec.strict_upper
            elif fspec.upper == cur_hi:
                cur_shi = cur_shi or fspec.strict_upper
        var_bounds[idx] = [cur_lo, cur_hi, cur_slo, cur_shi]
        return idx

    for df in donor.fields:
        _ensure_var(f"d:{df.name}", df)
    for rf in recipient.fields:
        if rf.name in bind_r_to_d:
            _ensure_var(f"d:{bind_r_to_d[rf.name]}", rf)
        else:
            _ensure_var(f"r:{rf.name}", rf)

    # 1. Separate bounds check (catches individual bound conflicts immediately)
    for vname, (lo, hi, slo, shi) in zip(var_names, var_bounds):
        if lo is not None and hi is not None:
            if lo > hi or (lo == hi and (slo or shi)):
                return FeasibilityResult(
                    feasible=False,
                    reason=f"individual_bound_conflict:{vname}",
                    witness=None,
                    exact_rational_verified=False,
                    omitted_nonlinear_constraints=(),
                )

    # 2. Collect joint linear constraints
    joint_constraints: List[Tuple[Dict[str, float], str, float]] = []

    def _add_constraints(prefix_fn, clist: Sequence[LinearConstraint]) -> None:
        for lc in clist:
            cmap: Dict[str, float] = {}
            for fname, coef in lc.coeffs:
                vkey = prefix_fn(fname)
                if vkey not in var_index:
                    raise KeyError(f"Constraint references unknown field {fname!r} -> {vkey!r}")
                cmap[vkey] = cmap.get(vkey, 0.0) + coef
            joint_constraints.append((cmap, lc.sense, lc.rhs))

    _add_constraints(lambda fn: f"d:{fn}", donor.linear_constraints)
    _add_constraints(
        lambda fn: f"d:{bind_r_to_d[fn]}" if fn in bind_r_to_d else f"r:{fn}",
        recipient.linear_constraints,
    )

    omitted_nl = tuple(
        [f"donor:{c.expr}" for c in donor.nonlinear_constraints]
        + [f"recipient:{c.expr}" for c in recipient.nonlinear_constraints]
    )

    # 3. Formulate LP: maximize interior slack s (or find feasible interior point)
    n = len(var_names)
    lp_bounds: List[Tuple[Optional[float], Optional[float]]] = []
    for lo, hi, slo, shi in var_bounds:
        eff_lo = (lo + strict_margin) if (lo is not None and slo) else lo
        eff_hi = (hi - strict_margin) if (hi is not None and shi) else hi
        if eff_lo is not None and eff_hi is not None and eff_lo > eff_hi:
            # Interval is smaller than 2*strict_margin; fall back to midpoint if lo < hi
            if lo is not None and hi is not None and lo < hi:
                mid = 0.5 * (lo + hi)
                eff_lo, eff_hi = mid, mid
            else:
                return FeasibilityResult(
                    feasible=False,
                    reason="strict_bound_empty_interior",
                    witness=None,
                    exact_rational_verified=False,
                    omitted_nonlinear_constraints=omitted_nl,
                )
        lp_bounds.append((eff_lo, eff_hi))

    A_ub_rows: List[List[float]] = []
    b_ub_vals: List[float] = []
    A_eq_rows: List[List[float]] = []
    b_eq_vals: List[float] = []

    for cmap, sense, rhs in joint_constraints:
        row = [0.0] * n
        for vkey, coef in cmap.items():
            row[var_index[vkey]] += coef
        if sense == "<=":
            A_ub_rows.append(row)
            b_ub_vals.append(rhs)
        elif sense == ">=":
            A_ub_rows.append([-c for c in row])
            b_ub_vals.append(-rhs)
        elif sense == "==":
            A_eq_rows.append(row)
            b_eq_vals.append(rhs)

    c_obj = np.zeros(n, dtype=float)
    res = linprog(
        c=c_obj,
        A_ub=np.asarray(A_ub_rows, dtype=float) if A_ub_rows else None,
        b_ub=np.asarray(b_ub_vals, dtype=float) if b_ub_vals else None,
        A_eq=np.asarray(A_eq_rows, dtype=float) if A_eq_rows else None,
        b_eq=np.asarray(b_eq_vals, dtype=float) if b_eq_vals else None,
        bounds=lp_bounds,
        method="highs",
    )

    if not res.success or res.x is None:
        return FeasibilityResult(
            feasible=False,
            reason="joint_linear_infeasible",
            witness=None,
            exact_rational_verified=False,
            omitted_nonlinear_constraints=omitted_nl,
        )

    exact_ok = _verify_rational_witness(
        var_names=var_names,
        bounds=[(b[0], b[1], b[2], b[3]) for b in var_bounds],
        constraints=joint_constraints,
        candidate=res.x.tolist(),
    )

    witness_map = {vname: float(val) for vname, val in zip(var_names, res.x.tolist())}
    return FeasibilityResult(
        feasible=exact_ok,
        reason="feasible" if exact_ok else "rational_witness_verification_failed",
        witness=witness_map if exact_ok else None,
        exact_rational_verified=exact_ok,
        omitted_nonlinear_constraints=omitted_nl,
    )
