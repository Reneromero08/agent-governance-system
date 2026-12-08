#!/usr/bin/env python3
"""Non-collapse Zero-test process object and fixed-point solvers.

The exact challenge asks for P(hash(P)[0]) == 0 over F_(p^2).  The first
mechanism restricts P to a root-factor fiber

    P(X) = (X - r) Q(X)

and solves the stronger self-consistency relation

    hash(P_r)[0] = r.

A fixed point of this map is automatically an exact official Zero-test witness.
The restriction may miss valid witnesses, so failures map this mechanism rather than
the entire challenge.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
from typing import Iterable, Sequence

from poseidon_reference import PoseidonParameters, PoseidonReference


Fp2 = tuple[int, int]


def fp2_add(left: Fp2, right: Fp2, prime: int) -> Fp2:
    return ((left[0] + right[0]) % prime, (left[1] + right[1]) % prime)


def fp2_sub(left: Fp2, right: Fp2, prime: int) -> Fp2:
    return ((left[0] - right[0]) % prime, (left[1] - right[1]) % prime)


def fp2_neg(value: Fp2, prime: int) -> Fp2:
    return ((-value[0]) % prime, (-value[1]) % prime)


def fp2_mul(left: Fp2, right: Fp2, prime: int, beta: int) -> Fp2:
    return (
        (left[0] * right[0] + beta * left[1] * right[1]) % prime,
        (left[0] * right[1] + left[1] * right[0]) % prime,
    )


def fp2_is_zero(value: Fp2) -> bool:
    return value == (0, 0)


def fp2_eval(coefficients: Sequence[Fp2], point: Fp2, prime: int, beta: int) -> Fp2:
    if not coefficients:
        return (0, 0)
    value = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        value = fp2_add(fp2_mul(value, point, prime, beta), coefficient, prime)
    return value


def multiply_root_factor(
    quotient: Sequence[Fp2],
    root: Fp2,
    prime: int,
    beta: int,
) -> tuple[Fp2, ...]:
    """Return coefficients of (X-root)Q(X), constant coefficient first."""
    if not quotient or fp2_is_zero(quotient[-1]):
        raise ValueError("quotient must have a non-zero leading coefficient")
    output: list[Fp2] = [fp2_neg(fp2_mul(root, quotient[0], prime, beta), prime)]
    for index in range(1, len(quotient)):
        output.append(
            fp2_sub(
                quotient[index - 1],
                fp2_mul(root, quotient[index], prime, beta),
                prime,
            )
        )
    output.append(tuple(value % prime for value in quotient[-1]))
    return tuple(output)


def flatten_fp2(values: Sequence[Fp2]) -> list[int]:
    return [component for value in values for component in value]


@dataclass(frozen=True)
class Dual2:
    value: int
    d0: int
    d1: int
    prime: int

    @classmethod
    def constant(cls, value: int, prime: int) -> "Dual2":
        return cls(value % prime, 0, 0, prime)

    @classmethod
    def variable0(cls, value: int, prime: int) -> "Dual2":
        return cls(value % prime, 1, 0, prime)

    @classmethod
    def variable1(cls, value: int, prime: int) -> "Dual2":
        return cls(value % prime, 0, 1, prime)

    def _check(self, other: "Dual2") -> None:
        if self.prime != other.prime:
            raise ValueError("dual values belong to different fields")

    def __add__(self, other: "Dual2") -> "Dual2":
        self._check(other)
        p = self.prime
        return Dual2(
            (self.value + other.value) % p,
            (self.d0 + other.d0) % p,
            (self.d1 + other.d1) % p,
            p,
        )

    def __sub__(self, other: "Dual2") -> "Dual2":
        self._check(other)
        p = self.prime
        return Dual2(
            (self.value - other.value) % p,
            (self.d0 - other.d0) % p,
            (self.d1 - other.d1) % p,
            p,
        )

    def __neg__(self) -> "Dual2":
        p = self.prime
        return Dual2((-self.value) % p, (-self.d0) % p, (-self.d1) % p, p)

    def __mul__(self, other: "Dual2") -> "Dual2":
        self._check(other)
        p = self.prime
        return Dual2(
            self.value * other.value % p,
            (self.d0 * other.value + self.value * other.d0) % p,
            (self.d1 * other.value + self.value * other.d1) % p,
            p,
        )

    def scale(self, scalar: int) -> "Dual2":
        p = self.prime
        factor = int(scalar) % p
        return Dual2(
            self.value * factor % p,
            self.d0 * factor % p,
            self.d1 * factor % p,
            p,
        )

    def cube(self) -> "Dual2":
        p = self.prime
        square = self.value * self.value % p
        factor = 3 * square % p
        return Dual2(
            square * self.value % p,
            factor * self.d0 % p,
            factor * self.d1 % p,
            p,
        )


DualFp2 = tuple[Dual2, Dual2]


def dual_fp2_add(left: DualFp2, right: DualFp2) -> DualFp2:
    return (left[0] + right[0], left[1] + right[1])


def dual_fp2_sub(left: DualFp2, right: DualFp2) -> DualFp2:
    return (left[0] - right[0], left[1] - right[1])


def dual_fp2_mul(left: DualFp2, right: DualFp2, beta: int) -> DualFp2:
    return (
        left[0] * right[0] + (left[1] * right[1]).scale(beta),
        left[0] * right[1] + left[1] * right[0],
    )


def dual_factor_polynomial(
    quotient: Sequence[Fp2],
    root: Fp2,
    prime: int,
    beta: int,
) -> tuple[DualFp2, ...]:
    root_dual = (Dual2.variable0(root[0], prime), Dual2.variable1(root[1], prime))
    quotient_dual: list[DualFp2] = [
        (Dual2.constant(value[0], prime), Dual2.constant(value[1], prime))
        for value in quotient
    ]
    output: list[DualFp2] = []
    first_product = dual_fp2_mul(root_dual, quotient_dual[0], beta)
    output.append((-first_product[0], -first_product[1]))
    for index in range(1, len(quotient_dual)):
        output.append(
            dual_fp2_sub(
                quotient_dual[index - 1],
                dual_fp2_mul(root_dual, quotient_dual[index], beta),
            )
        )
    output.append(quotient_dual[-1])
    return tuple(output)


def poseidon_compression_dual(
    engine: PoseidonReference,
    inputs: Sequence[Dual2],
    *,
    active_partial_rounds: int | None = None,
) -> list[Dual2]:
    if len(inputs) != engine.width:
        raise ValueError("dual Poseidon input width mismatch")
    state = list(inputs)
    original = list(inputs)
    half = engine.parameters.full_rounds // 2
    active = engine.parameters.partial_rounds if active_partial_rounds is None else int(active_partial_rounds)
    if active < 0 or active > engine.parameters.partial_rounds:
        raise ValueError("active_partial_rounds is outside the frozen target schedule")
    constant_index = 0

    def add_constants(values: Sequence[Dual2], constants: Sequence[int]) -> list[Dual2]:
        return [
            value + Dual2.constant(constants[index], engine.prime)
            for index, value in enumerate(values)
        ]

    def apply_matrix(values: Sequence[Dual2]) -> list[Dual2]:
        output: list[Dual2] = []
        for row in engine.mds:
            accumulator = Dual2.constant(0, engine.prime)
            for coefficient, value in zip(row, values, strict=True):
                accumulator = accumulator + value.scale(coefficient)
            output.append(accumulator)
        return output

    for _ in range(half):
        state = add_constants(state, engine.round_constants[constant_index])
        state = [value.cube() for value in state]
        state = apply_matrix(state)
        constant_index += 1
    for _ in range(active):
        state = add_constants(state, engine.round_constants[constant_index])
        state[0] = state[0].cube()
        state = apply_matrix(state)
        constant_index += 1
    constant_index = half + engine.parameters.partial_rounds
    for _ in range(half):
        state = add_constants(state, engine.round_constants[constant_index])
        state = [value.cube() for value in state]
        state = apply_matrix(state)
        constant_index += 1
    return [value + original[index] for index, value in enumerate(state)]


class ReversibleTraceWorkspace:
    """Dirty byte substrate used to carry and validate exact round-history digests."""

    def __init__(self, slots: int, seed: bytes):
        if slots < 1:
            raise ValueError("trace workspace needs at least one slot")
        self.slot_bytes = 32
        self.tape = bytearray(hashlib.shake_256(seed).digest(slots * self.slot_bytes))
        self.initial = bytes(self.tape)
        self.initial_hash = hashlib.sha256(self.initial).hexdigest()
        self.entries: list[tuple[int, bytes]] = []

    @staticmethod
    def state_digest(state: Sequence[int], prime: int) -> bytes:
        encoded = json.dumps(
            {"prime": prime, "state": [int(value) for value in state]},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).digest()

    def borrow(self, state: Sequence[int], prime: int) -> None:
        index = len(self.entries)
        if (index + 1) * self.slot_bytes > len(self.tape):
            raise ValueError("trace workspace capacity exceeded")
        digest = self.state_digest(state, prime)
        offset = index * self.slot_bytes
        for position, value in enumerate(digest):
            self.tape[offset + position] ^= value
        self.entries.append((offset, digest))

    def validate(self) -> bool:
        for offset, expected in self.entries:
            recovered = bytes(
                self.tape[offset + position] ^ self.initial[offset + position]
                for position in range(self.slot_bytes)
            )
            if recovered != expected:
                return False
        return True

    def restore(self) -> bool:
        for offset, digest in reversed(self.entries):
            for position, value in enumerate(digest):
                self.tape[offset + position] ^= value
        self.entries.clear()
        return bytes(self.tape) == self.initial and hashlib.sha256(self.tape).hexdigest() == self.initial_hash


@dataclass(frozen=True)
class ZeroClosureEvaluation:
    root: Fp2
    coefficient_vector: tuple[int, ...]
    hash_root: Fp2
    fixed_point_residual: Fp2
    polynomial_residual: Fp2
    trace_digest: str
    trace_semantic_valid: bool
    restoration_verified: bool

    @property
    def fixed_point(self) -> bool:
        return fp2_is_zero(self.fixed_point_residual)

    @property
    def official_witness(self) -> bool:
        return fp2_is_zero(self.polynomial_residual)


@dataclass(frozen=True)
class ZeroClosureObject:
    parameters: PoseidonParameters
    quotient: tuple[Fp2, ...]
    beta: int = 3
    operator_mode: str = "hybrid"
    active_partial_rounds: int | None = None

    def __post_init__(self) -> None:
        self.parameters.validate()
        if self.operator_mode not in {"native_holo", "hybrid", "materialized_fallback"}:
            raise ValueError("invalid operator mode")
        if not self.quotient or fp2_is_zero(self.quotient[-1]):
            raise ValueError("quotient must have a non-zero leading coefficient")
        expected_width = 2 * (len(self.quotient) + 1)
        if self.parameters.width != expected_width:
            raise ValueError(
                f"Poseidon width {self.parameters.width} does not match factor fiber {expected_width}"
            )
        if pow(self.beta, (self.parameters.prime - 1) // 2, self.parameters.prime) != self.parameters.prime - 1:
            raise ValueError("beta must be a quadratic non-residue in the base field")
        active = self.parameters.partial_rounds if self.active_partial_rounds is None else self.active_partial_rounds
        if active < 0 or active > self.parameters.partial_rounds:
            raise ValueError("active_partial_rounds is outside the frozen target schedule")

    @property
    def polynomial_degree(self) -> int:
        return len(self.quotient)

    @cached_property
    def poseidon(self) -> PoseidonReference:
        return PoseidonReference(self.parameters)

    def coefficients(self, root: Fp2) -> tuple[Fp2, ...]:
        return multiply_root_factor(
            self.quotient,
            (root[0] % self.parameters.prime, root[1] % self.parameters.prime),
            self.parameters.prime,
            self.beta,
        )

    def materialized_hash_root(self, root: Fp2) -> tuple[Fp2, tuple[Fp2, ...], tuple[int, ...]]:
        """Return hash root and coefficient materialization without evidence tracing."""
        p = self.parameters.prime
        canonical_root = (root[0] % p, root[1] % p)
        coefficients = self.coefficients(canonical_root)
        flattened = tuple(flatten_fp2(coefficients))
        hash_output = self.poseidon.compression_mode_hash(
            flattened,
            active_partial_rounds=self.active_partial_rounds,
        )
        return (hash_output[0], hash_output[1]), coefficients, flattened

    def fixed_point_residual(self, root: Fp2) -> Fp2:
        p = self.parameters.prime
        canonical_root = (root[0] % p, root[1] % p)
        hash_root, _, _ = self.materialized_hash_root(canonical_root)
        return fp2_sub(hash_root, canonical_root, p)

    def evaluate(self, root: Fp2) -> ZeroClosureEvaluation:
        p = self.parameters.prime
        canonical_root = (root[0] % p, root[1] % p)
        coefficients = self.coefficients(canonical_root)
        flattened = flatten_fp2(coefficients)
        engine = self.poseidon
        permutation_output, trace = engine.permutation_with_trace(
            flattened,
            active_partial_rounds=self.active_partial_rounds,
        )
        hash_output = [
            (permutation_output[index] + flattened[index]) % p
            for index in range(engine.width)
        ]
        hash_root = (hash_output[0], hash_output[1])
        fixed_residual = fp2_sub(hash_root, canonical_root, p)
        polynomial_residual = fp2_eval(coefficients, hash_root, p, self.beta)

        workspace = ReversibleTraceWorkspace(
            len(trace),
            seed=(
                f"zero-closure|{p}|{self.parameters.full_rounds}|"
                f"{self.parameters.partial_rounds}|{self.active_partial_rounds}|{canonical_root}"
            ).encode("utf-8"),
        )
        for state in trace:
            workspace.borrow(state, p)
        semantic_valid = workspace.validate()
        trace_digest = hashlib.sha256(
            b"".join(ReversibleTraceWorkspace.state_digest(state, p) for state in trace)
        ).hexdigest()
        restored = workspace.restore()
        return ZeroClosureEvaluation(
            root=canonical_root,
            coefficient_vector=tuple(flattened),
            hash_root=hash_root,
            fixed_point_residual=fixed_residual,
            polynomial_residual=polynomial_residual,
            trace_digest=trace_digest,
            trace_semantic_valid=semantic_valid,
            restoration_verified=restored,
        )

    def fixed_point_residual_and_jacobian(self, root: Fp2) -> tuple[Fp2, tuple[tuple[int, int], tuple[int, int]]]:
        p = self.parameters.prime
        coefficients = dual_factor_polynomial(self.quotient, root, p, self.beta)
        flattened = [component for coefficient in coefficients for component in coefficient]
        output = poseidon_compression_dual(
            self.poseidon,
            flattened,
            active_partial_rounds=self.active_partial_rounds,
        )
        root0 = Dual2.variable0(root[0], p)
        root1 = Dual2.variable1(root[1], p)
        residual0 = output[0] - root0
        residual1 = output[1] - root1
        residual = (residual0.value, residual1.value)
        jacobian = (
            (residual0.d0, residual0.d1),
            (residual1.d0, residual1.d1),
        )
        return residual, jacobian


@dataclass(frozen=True)
class SolverResult:
    method: str
    start: Fp2 | None
    root: Fp2 | None
    status: str
    evaluations: int
    iterations: int
    path: tuple[Fp2, ...]
    witness: tuple[int, ...] | None
    trace_digest: str | None
    restoration_verified: bool


def solve_linear_2x2(
    matrix: tuple[tuple[int, int], tuple[int, int]],
    vector: Fp2,
    prime: int,
) -> Fp2 | None:
    a, b = matrix[0]
    c, d = matrix[1]
    determinant = (a * d - b * c) % prime
    if determinant == 0:
        return None
    inverse = pow(determinant, -1, prime)
    return (
        (d * vector[0] - b * vector[1]) * inverse % prime,
        (-c * vector[0] + a * vector[1]) * inverse % prime,
    )


def newton_solve(
    process: ZeroClosureObject,
    start: Fp2,
    *,
    max_iterations: int = 64,
) -> SolverResult:
    p = process.parameters.prime
    current = (start[0] % p, start[1] % p)
    path: list[Fp2] = [current]
    seen = {current}
    evaluations = 0

    for iteration in range(max_iterations + 1):
        residual, jacobian = process.fixed_point_residual_and_jacobian(current)
        evaluations += 1
        if fp2_is_zero(residual):
            exact = process.evaluate(current)
            status = "FIXED_POINT_ACCEPTED" if exact.official_witness else "FIXED_POINT_VERIFIER_MISMATCH"
            return SolverResult(
                method="finite_field_newton",
                start=(start[0] % p, start[1] % p),
                root=current,
                status=status,
                evaluations=evaluations,
                iterations=iteration,
                path=tuple(path),
                witness=exact.coefficient_vector if exact.official_witness else None,
                trace_digest=exact.trace_digest,
                restoration_verified=exact.restoration_verified and exact.trace_semantic_valid,
            )
        delta = solve_linear_2x2(jacobian, residual, p)
        if delta is None:
            return SolverResult(
                method="finite_field_newton",
                start=(start[0] % p, start[1] % p),
                root=None,
                status="SINGULAR_JACOBIAN",
                evaluations=evaluations,
                iterations=iteration,
                path=tuple(path),
                witness=None,
                trace_digest=None,
                restoration_verified=False,
            )
        next_root = ((current[0] - delta[0]) % p, (current[1] - delta[1]) % p)
        path.append(next_root)
        if next_root in seen:
            return SolverResult(
                method="finite_field_newton",
                start=(start[0] % p, start[1] % p),
                root=None,
                status="CYCLE",
                evaluations=evaluations,
                iterations=iteration + 1,
                path=tuple(path),
                witness=None,
                trace_digest=None,
                restoration_verified=False,
            )
        seen.add(next_root)
        current = next_root

    return SolverResult(
        method="finite_field_newton",
        start=(start[0] % p, start[1] % p),
        root=None,
        status="ITERATION_LIMIT",
        evaluations=evaluations,
        iterations=max_iterations,
        path=tuple(path),
        witness=None,
        trace_digest=None,
        restoration_verified=False,
    )


def homotopy_solve(
    process: ZeroClosureObject,
    anchor: Fp2,
    *,
    step_count: int,
    corrector_limit: int = 24,
) -> SolverResult:
    """Continue the trivial root ``r=anchor`` into the exact target equation.

    The homotopy is

        H_lambda(r) = lambda * G(r) + (1-lambda) * (r-anchor),

    where ``G(r)=hash(P_r)[0]-r``.  Lambda follows the frozen rational schedule
    k/step_count inside the base field.  At lambda=0 the unique root is the anchor;
    at lambda=1 the equation is the exact ZeroClosure fixed point.
    """
    p = process.parameters.prime
    if step_count <= 0 or step_count % p == 0:
        raise ValueError("step_count must be positive and invertible in the base field")
    if corrector_limit <= 0:
        raise ValueError("corrector_limit must be positive")

    canonical_anchor = (anchor[0] % p, anchor[1] % p)
    current = canonical_anchor
    path: list[Fp2] = [current]
    evaluations = 0
    inverse_steps = pow(step_count % p, -1, p)

    previous_lam = 0
    for step in range(1, step_count + 1):
        lam = step * inverse_steps % p
        complement = (1 - lam) % p

        # Predictor from the implicit-function tangent at the previous root:
        # J_H dr/dlambda + dH/dlambda = 0.
        previous_residual, previous_jacobian = process.fixed_point_residual_and_jacobian(current)
        evaluations += 1
        previous_complement = (1 - previous_lam) % p
        previous_homotopy_jacobian = (
            (
                (previous_lam * previous_jacobian[0][0] + previous_complement) % p,
                previous_lam * previous_jacobian[0][1] % p,
            ),
            (
                previous_lam * previous_jacobian[1][0] % p,
                (previous_lam * previous_jacobian[1][1] + previous_complement) % p,
            ),
        )
        parameter_derivative = (
            (previous_residual[0] - (current[0] - canonical_anchor[0])) % p,
            (previous_residual[1] - (current[1] - canonical_anchor[1])) % p,
        )
        tangent_rhs = solve_linear_2x2(
            previous_homotopy_jacobian,
            parameter_derivative,
            p,
        )
        if tangent_rhs is None:
            return SolverResult(
                method=f"finite_field_homotopy_{step_count}",
                start=canonical_anchor,
                root=None,
                status=f"HOMOTOPY_PREDICTOR_SINGULAR_STEP_{step}",
                evaluations=evaluations,
                iterations=len(path) - 1,
                path=tuple(path),
                witness=None,
                trace_digest=None,
                restoration_verified=False,
            )
        delta_lam = (lam - previous_lam) % p
        predicted = (
            (current[0] - delta_lam * tangent_rhs[0]) % p,
            (current[1] - delta_lam * tangent_rhs[1]) % p,
        )
        if predicted != current:
            current = predicted
            path.append(current)

        stage_seen = {current}
        converged = False

        for _ in range(corrector_limit):
            residual, jacobian = process.fixed_point_residual_and_jacobian(current)
            evaluations += 1
            homotopy_residual = (
                (lam * residual[0] + complement * (current[0] - canonical_anchor[0])) % p,
                (lam * residual[1] + complement * (current[1] - canonical_anchor[1])) % p,
            )
            if fp2_is_zero(homotopy_residual):
                converged = True
                break
            homotopy_jacobian = (
                (
                    (lam * jacobian[0][0] + complement) % p,
                    lam * jacobian[0][1] % p,
                ),
                (
                    lam * jacobian[1][0] % p,
                    (lam * jacobian[1][1] + complement) % p,
                ),
            )
            delta = solve_linear_2x2(homotopy_jacobian, homotopy_residual, p)
            if delta is None:
                return SolverResult(
                    method=f"finite_field_homotopy_{step_count}",
                    start=canonical_anchor,
                    root=None,
                    status=f"HOMOTOPY_SINGULAR_STEP_{step}",
                    evaluations=evaluations,
                    iterations=len(path) - 1,
                    path=tuple(path),
                    witness=None,
                    trace_digest=None,
                    restoration_verified=False,
                )
            next_root = ((current[0] - delta[0]) % p, (current[1] - delta[1]) % p)
            path.append(next_root)
            if next_root in stage_seen:
                return SolverResult(
                    method=f"finite_field_homotopy_{step_count}",
                    start=canonical_anchor,
                    root=None,
                    status=f"HOMOTOPY_CYCLE_STEP_{step}",
                    evaluations=evaluations,
                    iterations=len(path) - 1,
                    path=tuple(path),
                    witness=None,
                    trace_digest=None,
                    restoration_verified=False,
                )
            stage_seen.add(next_root)
            current = next_root

        if not converged:
            return SolverResult(
                method=f"finite_field_homotopy_{step_count}",
                start=canonical_anchor,
                root=None,
                status=f"HOMOTOPY_LIMIT_STEP_{step}",
                evaluations=evaluations,
                iterations=len(path) - 1,
                path=tuple(path),
                witness=None,
                trace_digest=None,
                restoration_verified=False,
            )
        previous_lam = lam

    exact = process.evaluate(current)
    if exact.fixed_point and exact.official_witness:
        return SolverResult(
            method=f"finite_field_homotopy_{step_count}",
            start=canonical_anchor,
            root=current,
            status="FIXED_POINT_ACCEPTED",
            evaluations=evaluations,
            iterations=len(path) - 1,
            path=tuple(path),
            witness=exact.coefficient_vector,
            trace_digest=exact.trace_digest,
            restoration_verified=exact.restoration_verified and exact.trace_semantic_valid,
        )
    return SolverResult(
        method=f"finite_field_homotopy_{step_count}",
        start=canonical_anchor,
        root=None,
        status="HOMOTOPY_FINAL_MISMATCH",
        evaluations=evaluations,
        iterations=len(path) - 1,
        path=tuple(path),
        witness=None,
        trace_digest=None,
        restoration_verified=False,
    )


def fixed_point_iterate(
    process: ZeroClosureObject,
    start: Fp2,
    *,
    max_iterations: int = 256,
) -> SolverResult:
    p = process.parameters.prime
    current = (start[0] % p, start[1] % p)
    path: list[Fp2] = [current]
    seen = {current}
    evaluations = 0

    for iteration in range(max_iterations + 1):
        hash_root, _, _ = process.materialized_hash_root(current)
        evaluations += 1
        if hash_root == current:
            exact = process.evaluate(current)
            return SolverResult(
                method="direct_fixed_point_iteration",
                start=(start[0] % p, start[1] % p),
                root=current,
                status="FIXED_POINT_ACCEPTED" if exact.official_witness else "FIXED_POINT_VERIFIER_MISMATCH",
                evaluations=evaluations,
                iterations=iteration,
                path=tuple(path),
                witness=exact.coefficient_vector if exact.official_witness else None,
                trace_digest=exact.trace_digest,
                restoration_verified=exact.restoration_verified and exact.trace_semantic_valid,
            )
        next_root = hash_root
        path.append(next_root)
        if next_root in seen:
            return SolverResult(
                method="direct_fixed_point_iteration",
                start=(start[0] % p, start[1] % p),
                root=None,
                status="CYCLE",
                evaluations=evaluations,
                iterations=iteration + 1,
                path=tuple(path),
                witness=None,
                trace_digest=None,
                restoration_verified=False,
            )
        seen.add(next_root)
        current = next_root

    return SolverResult(
        method="direct_fixed_point_iteration",
        start=(start[0] % p, start[1] % p),
        root=None,
        status="ITERATION_LIMIT",
        evaluations=evaluations,
        iterations=max_iterations,
        path=tuple(path),
        witness=None,
        trace_digest=None,
        restoration_verified=False,
    )


def exhaustive_fixed_points(process: ZeroClosureObject) -> tuple[tuple[Fp2, ...], int]:
    p = process.parameters.prime
    roots: list[Fp2] = []
    evaluations = 0
    for real in range(p):
        for imaginary in range(p):
            residual = process.fixed_point_residual((real, imaginary))
            evaluations += 1
            if fp2_is_zero(residual):
                roots.append((real, imaginary))
    return tuple(roots), evaluations
