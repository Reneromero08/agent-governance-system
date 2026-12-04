#!/usr/bin/env python3
"""Independent exact Zero-test verifier and public fixed-point map.

The map

    T(P_hat) = P_hat                  if verify(P_hat)
             = lexicographic_next(P)  otherwise

is public, answer-free, and has fixed points exactly equal to accepted witnesses.
Forward execution still traverses coefficient vectors.  The map is the compact object
to transfer to a future fixed-point substrate; it is not itself a speedup.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Sequence

from poseidon_reference import PoseidonParameters, PoseidonReference
from zero_closure import Fp2, ReversibleTraceWorkspace, fp2_eval


@dataclass(frozen=True)
class ZeroTestParameters:
    prime: int
    beta: int
    max_degree: int
    ell: int
    full_rounds: int
    partial_rounds: int
    alpha: int = 3

    @property
    def extension_degree(self) -> int:
        return 2

    @property
    def width(self) -> int:
        return self.ell * self.extension_degree

    @property
    def coefficient_length(self) -> int:
        return (self.max_degree + 1) * self.extension_degree

    def validate(self) -> None:
        if self.max_degree < 1:
            raise ValueError("max_degree must be at least one")
        if self.width != self.coefficient_length:
            raise ValueError("current compression-mode verifier requires width == coefficient length")
        PoseidonParameters(
            self.prime,
            self.alpha,
            self.width,
            self.full_rounds,
            self.partial_rounds,
        ).validate()
        if pow(self.beta, (self.prime - 1) // 2, self.prime) != self.prime - 1:
            raise ValueError("beta must be a quadratic non-residue")


@dataclass(frozen=True)
class ZeroTestEvaluation:
    coefficient_vector: tuple[int, ...]
    polynomial_degree: int
    hash_output: tuple[int, ...]
    hash_root: Fp2
    polynomial_residual: Fp2
    accepted: bool
    trace_digest: str | None
    trace_semantic_valid: bool
    restoration_verified: bool


class IndependentZeroTestVerifier:
    def __init__(self, parameters: ZeroTestParameters):
        parameters.validate()
        self.parameters = parameters
        self.poseidon = PoseidonReference(
            PoseidonParameters(
                parameters.prime,
                parameters.alpha,
                parameters.width,
                parameters.full_rounds,
                parameters.partial_rounds,
            )
        )

    def normalize(self, coefficient_vector: Iterable[int]) -> tuple[int, ...]:
        values = tuple(int(value) for value in coefficient_vector)
        if len(values) != self.parameters.coefficient_length:
            raise ValueError(
                f"coefficient vector must contain {self.parameters.coefficient_length} elements"
            )
        if any(value < 0 or value >= self.parameters.prime for value in values):
            raise ValueError("coefficient vector must already contain canonical field values")
        return values

    def coefficients(self, coefficient_vector: Sequence[int]) -> tuple[Fp2, ...]:
        values = self.normalize(coefficient_vector)
        return tuple(
            (values[index], values[index + 1])
            for index in range(0, len(values), 2)
        )

    @staticmethod
    def degree(coefficients: Sequence[Fp2]) -> int:
        for index in range(len(coefficients) - 1, -1, -1):
            if coefficients[index] != (0, 0):
                return index
        return -1

    def evaluate_fast(self, coefficient_vector: Iterable[int]) -> ZeroTestEvaluation:
        values = self.normalize(coefficient_vector)
        coefficients = self.coefficients(values)
        degree = self.degree(coefficients)
        hash_output = tuple(self.poseidon.compression_mode_hash(values))
        hash_root = (hash_output[0], hash_output[1])
        residual = fp2_eval(
            coefficients,
            hash_root,
            self.parameters.prime,
            self.parameters.beta,
        )
        accepted = 1 <= degree <= self.parameters.max_degree and residual == (0, 0)
        return ZeroTestEvaluation(
            coefficient_vector=values,
            polynomial_degree=degree,
            hash_output=hash_output,
            hash_root=hash_root,
            polynomial_residual=residual,
            accepted=accepted,
            trace_digest=None,
            trace_semantic_valid=False,
            restoration_verified=False,
        )

    def evaluate_with_evidence(self, coefficient_vector: Iterable[int]) -> ZeroTestEvaluation:
        values = self.normalize(coefficient_vector)
        coefficients = self.coefficients(values)
        degree = self.degree(coefficients)
        permutation, trace = self.poseidon.permutation_with_trace(values)
        hash_output = tuple(
            (permutation[index] + values[index]) % self.parameters.prime
            for index in range(self.parameters.width)
        )
        hash_root = (hash_output[0], hash_output[1])
        residual = fp2_eval(
            coefficients,
            hash_root,
            self.parameters.prime,
            self.parameters.beta,
        )
        accepted = 1 <= degree <= self.parameters.max_degree and residual == (0, 0)

        workspace = ReversibleTraceWorkspace(
            len(trace),
            seed=(
                f"independent-zero-test|{self.parameters.prime}|"
                f"{self.parameters.full_rounds}|{self.parameters.partial_rounds}|{values}"
            ).encode("utf-8"),
        )
        for state in trace:
            workspace.borrow(state, self.parameters.prime)
        semantic = workspace.validate()
        trace_digest = hashlib.sha256(
            b"".join(
                ReversibleTraceWorkspace.state_digest(state, self.parameters.prime)
                for state in trace
            )
        ).hexdigest()
        restored = workspace.restore()
        return ZeroTestEvaluation(
            coefficient_vector=values,
            polynomial_degree=degree,
            hash_output=hash_output,
            hash_root=hash_root,
            polynomial_residual=residual,
            accepted=accepted,
            trace_digest=trace_digest,
            trace_semantic_valid=semantic,
            restoration_verified=restored,
        )

    def verify(self, coefficient_vector: Iterable[int]) -> bool:
        return self.evaluate_fast(coefficient_vector).accepted


@dataclass(frozen=True)
class ForwardMapResult:
    start: tuple[int, ...]
    fixed_point: tuple[int, ...] | None
    steps: int
    evaluations: int
    status: str
    restoration_verified: bool


class PublicZeroTestFixedPointMap:
    """Answer-free successor map with exact-witness fixed points only."""

    def __init__(self, verifier: IndependentZeroTestVerifier):
        self.verifier = verifier
        self.prime = verifier.parameters.prime
        self.width = verifier.parameters.coefficient_length

    def increment(self, coefficient_vector: Sequence[int]) -> tuple[int, ...]:
        values = list(self.verifier.normalize(coefficient_vector))
        for index in range(self.width):
            values[index] += 1
            if values[index] < self.prime:
                return tuple(values)
            values[index] = 0
        return tuple(values)

    def step(self, coefficient_vector: Sequence[int]) -> tuple[int, ...]:
        values = self.verifier.normalize(coefficient_vector)
        return values if self.verifier.verify(values) else self.increment(values)

    def is_fixed_point(self, coefficient_vector: Sequence[int]) -> bool:
        values = self.verifier.normalize(coefficient_vector)
        return self.step(values) == values

    def forward_to_fixed_point(
        self,
        start: Sequence[int],
        *,
        max_steps: int,
    ) -> ForwardMapResult:
        current = self.verifier.normalize(start)
        initial = current
        evaluations = 0
        for steps in range(max_steps + 1):
            evaluation = self.verifier.evaluate_fast(current)
            evaluations += 1
            if evaluation.accepted:
                evidence = self.verifier.evaluate_with_evidence(current)
                return ForwardMapResult(
                    start=initial,
                    fixed_point=current,
                    steps=steps,
                    evaluations=evaluations,
                    status="PUBLIC_MAP_FIXED_POINT_ACCEPTED",
                    restoration_verified=evidence.trace_semantic_valid and evidence.restoration_verified,
                )
            current = self.increment(current)
        return ForwardMapResult(
            start=initial,
            fixed_point=None,
            steps=max_steps,
            evaluations=evaluations,
            status="PUBLIC_MAP_STEP_LIMIT",
            restoration_verified=False,
        )

    def compact_description(self) -> dict[str, object]:
        params = self.verifier.parameters
        return {
            "map": "identity_if_exact_zero_test_else_base_p_successor",
            "prime": params.prime,
            "beta": params.beta,
            "max_degree": params.max_degree,
            "ell": params.ell,
            "width": params.width,
            "full_rounds": params.full_rounds,
            "partial_rounds": params.partial_rounds,
            "alpha": params.alpha,
        }

    def description_digest(self) -> str:
        encoded = json.dumps(
            self.compact_description(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
