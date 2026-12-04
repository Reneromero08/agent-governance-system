#!/usr/bin/env python3
"""Continuous torus lift of the ZeroClosure fixed-point relation.

A base-field value x is represented by the phase ``theta = 2*pi*x/p``.  Internally
we use the equivalent cycle coordinate x in R/pZ so exact lattice values remain
integers.  The lifted operations are exact on that lattice:

    add(x,y) = x+y mod p
    mul(x,y) = x*y mod p
    cube(x)  = x^3 mod p

Between lattice points they define a piecewise-smooth analog extension.  A classical
simulator may follow this geometry, but only a snapped lattice point accepted by the
exact verifier is a result.  Continuous fixed points that do not collapse to exact
field witnesses are explicitly rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from zero_closure import Fp2, ZeroClosureObject


TAU = 2.0 * math.pi


def wrap_cycle(value: float, period: float) -> float:
    return value % period


def signed_cycle(value: float, period: float) -> float:
    return (value + period / 2.0) % period - period / 2.0


def cycle_to_phase(value: float, prime: int) -> float:
    return TAU * wrap_cycle(value, float(prime)) / float(prime)


@dataclass(frozen=True)
class RealDual2:
    value: float
    d0: float
    d1: float
    period: float

    @classmethod
    def constant(cls, value: float, period: float) -> "RealDual2":
        return cls(wrap_cycle(value, period), 0.0, 0.0, period)

    @classmethod
    def variable0(cls, value: float, period: float) -> "RealDual2":
        return cls(wrap_cycle(value, period), 1.0, 0.0, period)

    @classmethod
    def variable1(cls, value: float, period: float) -> "RealDual2":
        return cls(wrap_cycle(value, period), 0.0, 1.0, period)

    def _check(self, other: "RealDual2") -> None:
        if self.period != other.period:
            raise ValueError("torus dual coordinates have different periods")

    def __add__(self, other: "RealDual2") -> "RealDual2":
        self._check(other)
        return RealDual2(
            wrap_cycle(self.value + other.value, self.period),
            self.d0 + other.d0,
            self.d1 + other.d1,
            self.period,
        )

    def __sub__(self, other: "RealDual2") -> "RealDual2":
        self._check(other)
        return RealDual2(
            wrap_cycle(self.value - other.value, self.period),
            self.d0 - other.d0,
            self.d1 - other.d1,
            self.period,
        )

    def __neg__(self) -> "RealDual2":
        return RealDual2(
            wrap_cycle(-self.value, self.period),
            -self.d0,
            -self.d1,
            self.period,
        )

    def __mul__(self, other: "RealDual2") -> "RealDual2":
        self._check(other)
        return RealDual2(
            wrap_cycle(self.value * other.value, self.period),
            self.d0 * other.value + self.value * other.d0,
            self.d1 * other.value + self.value * other.d1,
            self.period,
        )

    def scale(self, scalar: float) -> "RealDual2":
        return RealDual2(
            wrap_cycle(self.value * scalar, self.period),
            self.d0 * scalar,
            self.d1 * scalar,
            self.period,
        )

    def cube(self) -> "RealDual2":
        square = self.value * self.value
        factor = 3.0 * square
        return RealDual2(
            wrap_cycle(square * self.value, self.period),
            factor * self.d0,
            factor * self.d1,
            self.period,
        )


RealFp2 = tuple[RealDual2, RealDual2]


def real_fp2_add(left: RealFp2, right: RealFp2) -> RealFp2:
    return (left[0] + right[0], left[1] + right[1])


def real_fp2_sub(left: RealFp2, right: RealFp2) -> RealFp2:
    return (left[0] - right[0], left[1] - right[1])


def real_fp2_mul(left: RealFp2, right: RealFp2, beta: int) -> RealFp2:
    return (
        left[0] * right[0] + (left[1] * right[1]).scale(beta),
        left[0] * right[1] + left[1] * right[0],
    )


def lifted_factor_polynomial(process: ZeroClosureObject, root: tuple[float, float]) -> list[RealDual2]:
    period = float(process.parameters.prime)
    root_value = (
        RealDual2.variable0(root[0], period),
        RealDual2.variable1(root[1], period),
    )
    quotient: list[RealFp2] = [
        (
            RealDual2.constant(value[0], period),
            RealDual2.constant(value[1], period),
        )
        for value in process.quotient
    ]
    output: list[RealFp2] = []
    product = real_fp2_mul(root_value, quotient[0], process.beta)
    output.append((-product[0], -product[1]))
    for index in range(1, len(quotient)):
        output.append(
            real_fp2_sub(
                quotient[index - 1],
                real_fp2_mul(root_value, quotient[index], process.beta),
            )
        )
    output.append(quotient[-1])
    return [component for coefficient in output for component in coefficient]


def lifted_poseidon_compression(
    process: ZeroClosureObject,
    inputs: Sequence[RealDual2],
) -> list[RealDual2]:
    engine = process.poseidon
    if len(inputs) != engine.width:
        raise ValueError("lifted Poseidon width mismatch")
    state = list(inputs)
    original = list(inputs)
    half = engine.parameters.full_rounds // 2
    active = engine.parameters.partial_rounds if process.active_partial_rounds is None else process.active_partial_rounds
    constant_index = 0

    def add_constants(values: Sequence[RealDual2], constants: Sequence[int]) -> list[RealDual2]:
        return [
            value + RealDual2.constant(constants[index], value.period)
            for index, value in enumerate(values)
        ]

    def mix(values: Sequence[RealDual2]) -> list[RealDual2]:
        output: list[RealDual2] = []
        for row in engine.mds:
            accumulator = RealDual2.constant(0.0, float(engine.prime))
            for coefficient, value in zip(row, values, strict=True):
                accumulator = accumulator + value.scale(float(coefficient))
            output.append(accumulator)
        return output

    for _ in range(half):
        state = add_constants(state, engine.round_constants[constant_index])
        state = [value.cube() for value in state]
        state = mix(state)
        constant_index += 1
    for _ in range(active):
        state = add_constants(state, engine.round_constants[constant_index])
        state[0] = state[0].cube()
        state = mix(state)
        constant_index += 1
    constant_index = half + engine.parameters.partial_rounds
    for _ in range(half):
        state = add_constants(state, engine.round_constants[constant_index])
        state = [value.cube() for value in state]
        state = mix(state)
        constant_index += 1
    return [value + original[index] for index, value in enumerate(state)]


def torus_residual_and_jacobian(
    process: ZeroClosureObject,
    root: tuple[float, float],
) -> tuple[tuple[float, float], tuple[tuple[float, float], tuple[float, float]]]:
    period = float(process.parameters.prime)
    output = lifted_poseidon_compression(process, lifted_factor_polynomial(process, root))
    canonical_root = (
        RealDual2.variable0(root[0], period),
        RealDual2.variable1(root[1], period),
    )
    raw0 = output[0] - canonical_root[0]
    raw1 = output[1] - canonical_root[1]
    residual = (
        signed_cycle(raw0.value, period),
        signed_cycle(raw1.value, period),
    )
    jacobian = ((raw0.d0, raw0.d1), (raw1.d0, raw1.d1))
    return residual, jacobian


def solve_real_2x2(
    matrix: tuple[tuple[float, float], tuple[float, float]],
    vector: tuple[float, float],
    tolerance: float,
) -> tuple[float, float] | None:
    a, b = matrix[0]
    c, d = matrix[1]
    determinant = a * d - b * c
    if not math.isfinite(determinant) or abs(determinant) <= tolerance:
        return None
    return (
        (d * vector[0] - b * vector[1]) / determinant,
        (-c * vector[0] + a * vector[1]) / determinant,
    )


@dataclass(frozen=True)
class TorusSolverResult:
    start_cycle: tuple[float, float]
    final_cycle: tuple[float, float]
    final_phase: tuple[float, float]
    snapped_root: Fp2 | None
    status: str
    evaluations: int
    iterations: int
    residual_norm: float
    witness: tuple[int, ...] | None
    restoration_verified: bool


def torus_newton_solve(
    process: ZeroClosureObject,
    start: tuple[float, float],
    *,
    max_iterations: int = 64,
    residual_tolerance: float = 1e-8,
    jacobian_tolerance: float = 1e-12,
    damping_schedule: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125, 0.0625),
) -> TorusSolverResult:
    period = float(process.parameters.prime)
    current = (wrap_cycle(start[0], period), wrap_cycle(start[1], period))
    start_cycle = current
    evaluations = 0
    residual_norm = math.inf

    for iteration in range(max_iterations + 1):
        residual, jacobian = torus_residual_and_jacobian(process, current)
        evaluations += 1
        residual_norm = math.hypot(*residual)
        if residual_norm <= residual_tolerance:
            snapped = (int(round(current[0])) % process.parameters.prime, int(round(current[1])) % process.parameters.prime)
            exact = process.evaluate(snapped)
            accepted = exact.fixed_point and exact.official_witness
            return TorusSolverResult(
                start_cycle=start_cycle,
                final_cycle=current,
                final_phase=(cycle_to_phase(current[0], process.parameters.prime), cycle_to_phase(current[1], process.parameters.prime)),
                snapped_root=snapped if accepted else None,
                status="TORUS_FIXED_POINT_ACCEPTED" if accepted else "CONTINUOUS_ROOT_OFF_LATTICE",
                evaluations=evaluations,
                iterations=iteration,
                residual_norm=residual_norm,
                witness=exact.coefficient_vector if accepted else None,
                restoration_verified=(exact.restoration_verified and exact.trace_semantic_valid) if accepted else False,
            )

        delta = solve_real_2x2(jacobian, residual, jacobian_tolerance)
        if delta is None or not all(math.isfinite(value) for value in delta):
            return TorusSolverResult(
                start_cycle=start_cycle,
                final_cycle=current,
                final_phase=(cycle_to_phase(current[0], process.parameters.prime), cycle_to_phase(current[1], process.parameters.prime)),
                snapped_root=None,
                status="TORUS_SINGULAR_JACOBIAN",
                evaluations=evaluations,
                iterations=iteration,
                residual_norm=residual_norm,
                witness=None,
                restoration_verified=False,
            )

        moved = False
        for damping in damping_schedule:
            proposal = (
                wrap_cycle(current[0] - damping * delta[0], period),
                wrap_cycle(current[1] - damping * delta[1], period),
            )
            proposal_residual, _ = torus_residual_and_jacobian(process, proposal)
            evaluations += 1
            if math.hypot(*proposal_residual) < residual_norm:
                current = proposal
                moved = True
                break
        if not moved:
            return TorusSolverResult(
                start_cycle=start_cycle,
                final_cycle=current,
                final_phase=(cycle_to_phase(current[0], process.parameters.prime), cycle_to_phase(current[1], process.parameters.prime)),
                snapped_root=None,
                status="TORUS_NO_DESCENT",
                evaluations=evaluations,
                iterations=iteration,
                residual_norm=residual_norm,
                witness=None,
                restoration_verified=False,
            )

    return TorusSolverResult(
        start_cycle=start_cycle,
        final_cycle=current,
        final_phase=(cycle_to_phase(current[0], process.parameters.prime), cycle_to_phase(current[1], process.parameters.prime)),
        snapped_root=None,
        status="TORUS_ITERATION_LIMIT",
        evaluations=evaluations,
        iterations=max_iterations,
        residual_norm=residual_norm,
        witness=None,
        restoration_verified=False,
    )
