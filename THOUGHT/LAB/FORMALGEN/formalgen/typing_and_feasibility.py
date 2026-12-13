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
from itertools import islice, product
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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

    donor_by_sig: Dict[FieldSignature, List[FieldSpec]] = {}
    choices = []
    donor_labels = set()
    for df in donor.fields:
        sig = field_signature(df, aliases)
        donor_by_sig.setdefault(sig, []).append(df)
        donor_labels.add(sig[0])

    for rf in recipient.fields:
        rsig = field_signature(rf, aliases)
        if rsig[0] in donor_labels:
            label_only += 1
        matched_df = donor_by_sig.get(rsig)
        if matched_df is not None:
            typed_count += 1
            choices.append([(df.name, rf.name) for df in sorted(matched_df, key=lambda f: f.name)])
        elif rf.required:
            unfilled.append(rf.name)

    bindings = [options[0] for options in choices]
    if not unfilled and any(len(options) > 1 for options in choices):
        # Duplicated signatures (including tensor factors) require a joint choice.
        # Never promote an untested alternative when the search budget expires.
        for candidate in islice(product(*choices), 256):
            if check_joint_feasibility(donor, recipient, candidate).feasible:
                bindings = list(candidate)
                break
        else:
            unfilled.extend(options[0][1] for options in choices if len(options) > 1)
            bindings = [options[0] for options in choices if len(options) == 1]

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
    exact_witness: Optional[Dict[str, str]] = None


def rational(value) -> Fraction:
    """Use the declared decimal, never a denominator-limited problem coefficient."""
    return Fraction(str(value))


def _verify_rational_witness(var_names, bounds, constraints, candidate) -> bool:
    """Compatibility entry point for the pinned FORMULA adversarial checks."""
    if len(set(var_names)) != len(var_names):
        return False
    try:
        fields = tuple(
            FieldSpec(key, key, DimensionVec(), "scalar", *bound)
            for key, bound in zip(var_names, bounds, strict=True)
        )
        linear = tuple(LinearConstraint(tuple(coeff.items()), op, rhs) for coeff, op, rhs in constraints)
        values = {k: rational(v) for k, v in zip(var_names, candidate, strict=True)}
        return point_in_domain(ObjectSpec("witness", fields, linear), values)
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return False


def point_in_domain(obj: ObjectSpec, values: Mapping[str, Fraction]) -> bool:
    """Exact bounds, discrete types and linear constraints on the original object."""
    if set(values) != set(obj.field_map()):
        return False
    for f in obj.fields:
        x = values[f.name]
        if f.math_type == "integer" and x.denominator != 1:
            return False
        if f.math_type == "boolean" and x not in (0, 1):
            return False
        if f.lower is not None:
            lo = rational(f.lower)
            if x < lo or (f.strict_lower and x == lo):
                return False
        if f.upper is not None:
            hi = rational(f.upper)
            if x > hi or (f.strict_upper and x == hi):
                return False
    for constraint in obj.linear_constraints:
        lhs = sum(rational(c) * values[k] for k, c in constraint.coeffs)
        rhs = rational(constraint.rhs)
        if not {"<=": lhs <= rhs, ">=": lhs >= rhs, "==": lhs == rhs}[constraint.sense]:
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
    if len(bind_r_to_d) != len(bindings) or any(
        d not in donor.field_map() or r not in recipient.field_map() for d, r in bindings
    ):
        raise ValueError("Invalid or duplicate field binding")
    discrete = set()
    var_index: Dict[str, int] = {}
    var_names: List[str] = []
    # bounds[i] = [lo, hi, strict_lo, strict_hi]
    var_bounds: List[List[Any]] = []

    def _ensure_var(vkey: str, fspec: FieldSpec) -> int:
        if fspec.math_type in ("boolean", "integer"):
            discrete.add(vkey)
        if fspec.math_type == "boolean":
            _ensure_var(vkey, FieldSpec(fspec.name, fspec.label, fspec.dim, "integer", 0, 1))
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

    # Maximize a common positive slack for strict endpoints. Its upper cap
    # guides the solver, but never excludes a smaller valid margin.
    has_open = any((lo is not None and slo) or (hi is not None and shi)
                   for lo, hi, slo, shi in var_bounds)
    n = len(var_names) + int(has_open)
    lp_bounds = [(lo, hi) for lo, hi, _, _ in var_bounds]
    integrality = [int(k in discrete) for k in var_names]
    objective = np.zeros(n)
    ub, rhs_ub, eq, rhs_eq = [], [], [], []
    if has_open:
        if strict_margin <= 0 or not math.isfinite(strict_margin):
            raise ValueError("strict_margin must be finite and positive")
        lp_bounds.append((0, strict_margin))
        integrality.append(0)
        objective[-1] = -1
        for i, (lo, hi, slo, shi) in enumerate(var_bounds):
            for value, strict, sign in ((lo, slo, -1), (hi, shi, 1)):
                if strict and value is not None:
                    row = [0.0] * n
                    row[i], row[-1] = sign, 1
                    ub.append(row)
                    rhs_ub.append(sign * value)
    for cmap, sense, rhs in joint_constraints:
        row = [0.0] * n
        sign = -1 if sense == ">=" else 1
        for vkey, coef in cmap.items():
            row[var_index[vkey]] = sign * coef
        if sense == "==":
            eq.append(row)
            rhs_eq.append(rhs)
        else:
            ub.append(row)
            rhs_ub.append(sign * rhs)

    # Preserve deterministic LP witnesses when integral already. Re-solve
    # as a mixed integer model only if the relaxation needs it.
    for mixed in ([False, True] if discrete else [False]):
        res = linprog(
            c=objective, A_ub=ub or None, b_ub=rhs_ub or None,
            A_eq=eq or None, b_eq=rhs_eq or None, bounds=lp_bounds,
            integrality=integrality if mixed else None, method="highs",
        )
        if not res.success or res.x is None:
            reason = "joint_linear_infeasible" if res.status == 2 else "solver_inconclusive"
            return FeasibilityResult(False, reason, None, False, omitted_nl)
        raw = {k: rational(v) for k, v in zip(var_names, res.x)}
        # Approximate only the solver proposal. A reconstructed 1/3, for
        # example, must still satisfy every original decimal constraint.
        for vals in (raw, {k: v.limit_denominator(10**9) for k, v in raw.items()}):
            d = {f.name: vals["d:" + f.name] for f in donor.fields}
            r = {f.name: d[bind_r_to_d[f.name]] if f.name in bind_r_to_d
                 else vals["r:" + f.name] for f in recipient.fields}
            if point_in_domain(donor, d) and point_in_domain(recipient, r):
                return FeasibilityResult(
                    True, "feasible", {k: float(v) for k, v in vals.items()}, True, omitted_nl,
                    {k: str(v) for k, v in vals.items()},
                )
    return FeasibilityResult(False, "rational_witness_verification_failed", None, False, omitted_nl)
