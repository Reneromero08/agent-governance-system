#!/usr/bin/env python3
"""Frozen independent exact Poseidon1 & Zero-Test reference over KoalaBear F_p.

Extracted cleanly from the frozen Exp 51 reference specification
(`khovratovich/poseidon-tools` commit 60075da7c0521d9493749a035b1f30d4eda37138,
canonical specification digest:
d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648).

Zero relaxations, exact integer arithmetic modulo p = 2^31 - 2^24 + 1 = 2130706433.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable, Sequence


KOALABEAR_P = 2**31 - 2**24 + 1  # 2130706433
KOALABEAR_BETA = 3               # quadratic non-residue: F_{p^2} = F_p[u]/(u^2 - 3)
KOALABEAR_INV3 = (2 * KOALABEAR_P - 1) // 3  # 1420470955, since 3 * INV3 == 1 mod (p - 1)
SPECIFICATION_DIGEST = "d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648"

Fp2 = tuple[int, int]


@dataclass(frozen=True)
class PoseidonParameters:
    prime: int
    alpha: int
    width: int
    full_rounds: int
    partial_rounds: int

    def validate(self) -> None:
        if self.prime <= 2:
            raise ValueError("prime must be greater than two")
        if self.width <= 1:
            raise ValueError("width must be greater than one")
        if self.full_rounds <= 0 or self.full_rounds % 2:
            raise ValueError("full_rounds must be positive and even")
        if self.partial_rounds < 0:
            raise ValueError("partial_rounds must be non-negative")
        if self.alpha != 3:
            raise ValueError("Frozen specification uses cubic Poseidon1 S-box (alpha=3)")
        if self.prime <= 2 * self.width:
            raise ValueError("Cauchy MDS construction requires prime > 2*width")


class GrainLFSR:
    """80-bit Grain LFSR used by the frozen Poseidon parameter generator."""

    def __init__(self, parameters: PoseidonParameters):
        parameters.validate()
        self.parameters = parameters
        self.state = [0] * 80
        self._initialize()
        for _ in range(160):
            self._clock()

    def _put_msb(self, offset: int, value: int, bits: int) -> None:
        for index in range(bits):
            self.state[offset + index] = (value >> (bits - 1 - index)) & 1

    def _initialize(self) -> None:
        params = self.parameters
        self.state[0:3] = [1, 0, 0]  # prime field, direct x^alpha S-box
        self._put_msb(3, params.alpha, 5)
        self._put_msb(8, params.prime.bit_length(), 10)
        self._put_msb(18, params.width, 10)
        self._put_msb(28, params.full_rounds, 10)
        self._put_msb(38, params.partial_rounds, 10)
        for index in range(48, 80):
            self.state[index] = 1

    def _clock(self) -> int:
        output = self.state[0]
        feedback = (
            self.state[0]
            ^ self.state[13]
            ^ self.state[23]
            ^ self.state[38]
            ^ self.state[51]
            ^ self.state[62]
        )
        self.state = self.state[1:] + [feedback]
        return output

    def field_element(self) -> int:
        prime = self.parameters.prime
        bit_length = prime.bit_length()
        while True:
            value = 0
            for _ in range(bit_length):
                value = (value << 1) | self._clock()
            if value < prime:
                return value


def cauchy_mds(width: int, prime: int) -> tuple[tuple[int, ...], ...]:
    if width <= 1 or prime <= 2 * width:
        raise ValueError("invalid Cauchy MDS dimensions")
    return tuple(
        tuple(pow((row - width - column) % prime, -1, prime) for column in range(width))
        for row in range(width)
    )


def apply_mds(
    state: Sequence[int],
    matrix: Sequence[Sequence[int]],
    prime: int,
) -> list[int]:
    width = len(state)
    if len(matrix) != width or any(len(row) != width for row in matrix):
        raise ValueError("MDS matrix shape does not match state")
    return [
        sum(int(matrix[row][column]) * int(state[column]) for column in range(width)) % prime
        for row in range(width)
    ]


class PoseidonReference:
    """Exact integer-field Poseidon1 permutation and compression-mode hash."""

    def __init__(
        self,
        parameters: PoseidonParameters,
        *,
        mds: Sequence[Sequence[int]] | None = None,
        round_constants: Sequence[int] | None = None,
    ):
        parameters.validate()
        self.parameters = parameters
        self.prime = parameters.prime
        self.width = parameters.width
        self.mds = tuple(
            tuple(int(value) % self.prime for value in row)
            for row in (mds if mds is not None else cauchy_mds(self.width, self.prime))
        )
        if len(self.mds) != self.width or any(len(row) != self.width for row in self.mds):
            raise ValueError("MDS matrix has the wrong shape")

        total = (parameters.full_rounds + parameters.partial_rounds) * self.width
        if round_constants is None:
            generator = GrainLFSR(parameters)
            constants = [generator.field_element() for _ in range(total)]
        else:
            constants = [int(value) % self.prime for value in round_constants]
            if len(constants) != total:
                raise ValueError(f"expected {total} round constants, got {len(constants)}")
        self.round_constants = tuple(
            tuple(constants[index * self.width : (index + 1) * self.width])
            for index in range(parameters.full_rounds + parameters.partial_rounds)
        )

    def _normalize_state(self, state: Iterable[int]) -> list[int]:
        values = [int(value) for value in state]
        if len(values) != self.width:
            raise ValueError(f"state must contain exactly {self.width} elements")
        if any(value < 0 or value >= self.prime for value in values):
            raise ValueError("state elements must already be canonical field values")
        return values

    def _add_constants(self, state: Sequence[int], constants: Sequence[int]) -> list[int]:
        return [
            (int(state[index]) + int(constants[index])) % self.prime
            for index in range(self.width)
        ]

    def _full_round(self, state: Sequence[int], constants: Sequence[int]) -> list[int]:
        values = self._add_constants(state, constants)
        values = [pow(value, self.parameters.alpha, self.prime) for value in values]
        return apply_mds(values, self.mds, self.prime)

    def _partial_round(self, state: Sequence[int], constants: Sequence[int]) -> list[int]:
        values = self._add_constants(state, constants)
        values[0] = pow(values[0], self.parameters.alpha, self.prime)
        return apply_mds(values, self.mds, self.prime)

    def permutation(self, state: Iterable[int]) -> list[int]:
        values = self._normalize_state(state)
        half = self.parameters.full_rounds // 2
        idx = 0
        for _ in range(half):
            values = self._full_round(values, self.round_constants[idx])
            idx += 1
        for _ in range(self.parameters.partial_rounds):
            values = self._partial_round(values, self.round_constants[idx])
            idx += 1
        for _ in range(half):
            values = self._full_round(values, self.round_constants[idx])
            idx += 1
        return values

    def compression_mode_hash(
        self,
        inputs: Iterable[int],
        out_length: int | None = None,
    ) -> list[int]:
        values = self._normalize_state(inputs)
        output = self.permutation(values)
        output = [
            (output[index] + values[index]) % self.prime
            for index in range(self.width)
        ]
        length = self.width if out_length is None else int(out_length)
        if length < 1 or length > self.width:
            raise ValueError("out_length must be between one and the state width")
        return output[:length]


def fp2_add(left: Fp2, right: Fp2, prime: int) -> Fp2:
    return ((left[0] + right[0]) % prime, (left[1] + right[1]) % prime)


def fp2_mul(left: Fp2, right: Fp2, prime: int, beta: int) -> Fp2:
    return (
        (left[0] * right[0] + beta * left[1] * right[1]) % prime,
        (left[0] * right[1] + left[1] * right[0]) % prime,
    )


def fp2_eval(coefficients: Sequence[Fp2], point: Fp2, prime: int, beta: int) -> Fp2:
    if not coefficients:
        return (0, 0)
    value = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        value = fp2_add(fp2_mul(value, point, prime, beta), coefficient, prime)
    return value


@dataclass(frozen=True)
class ZeroTestParameters:
    prime: int = KOALABEAR_P
    beta: int = KOALABEAR_BETA
    max_degree: int = 7
    ell: int = 8
    full_rounds: int = 6
    partial_rounds: int = 9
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
            raise ValueError("compression-mode verifier requires width == coefficient length")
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

    def evaluate(self, coefficient_vector: Iterable[int]) -> ZeroTestEvaluation:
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
        )

    def verify(self, coefficient_vector: Iterable[int]) -> bool:
        return self.evaluate(coefficient_vector).accepted


# Frozen official test vectors from Exp 51 / khovratovich/poseidon-tools
FROZEN_VECTORS = {
    "zero_state_rf8_rp20_perm0": 1393439926,
    "range16_rf6_rp6_comp": [
        1377421126, 1952047813, 789669138, 879083513,
        577566293, 1650756940, 1935679649, 1034281611,
        653106434, 1565472062, 1954549277, 358969159,
        1462377036, 1445307390, 440619893, 1954271645,
    ],
    "range16_rf6_rp8_comp": [
        215111973, 143224140, 2054179868, 719497755,
        1069770500, 607567985, 2117344797, 3961705,
        302125361, 1534654880, 104502070, 1691733937,
        7090664, 207166221, 1190195936, 258334384,
    ],
    "smoke0_rf6_rp9_comp": [
        1899237966, 1335271701, 1839093983, 1855585592,
        1736019392, 475121532, 936450284, 990897017,
        1410163336, 1816726072, 1348036539, 532149458,
        1663358376, 1204137011, 2007324034, 18224848,
    ],
    "smoke0_rf6_rp9_residual": (1559729859, 2128645459),
}


def exp51_smoke_vector_0() -> tuple[int, ...]:
    seed = "exp51-production-rp9-smoke-v1-20260718"
    values = []
    for pos in range(16):
        raw = hashlib.sha256(f"{seed}|vector|0|position|{pos}".encode("utf-8")).digest()
        values.append(int.from_bytes(raw, "big") % KOALABEAR_P)
    if values[-2:] == [0, 0]:
        values[-2] = 1
    return tuple(values)


def run_frozen_vector_checks() -> dict[str, bool]:
    # 1. Zero-state permutation RF=8, RP=20
    eng8_20 = PoseidonReference(PoseidonParameters(KOALABEAR_P, 3, 16, 8, 20))
    ok1 = eng8_20.permutation([0] * 16)[0] == FROZEN_VECTORS["zero_state_rf8_rp20_perm0"]

    # 2. RF=6, RP=6 range(16)
    v6 = IndependentZeroTestVerifier(ZeroTestParameters(full_rounds=6, partial_rounds=6))
    ok2 = list(v6.evaluate(range(16)).hash_output) == FROZEN_VECTORS["range16_rf6_rp6_comp"]

    # 3. RF=6, RP=8 range(16)
    v8 = IndependentZeroTestVerifier(ZeroTestParameters(full_rounds=6, partial_rounds=8))
    ok3 = list(v8.evaluate(range(16)).hash_output) == FROZEN_VECTORS["range16_rf6_rp8_comp"]

    # 4. RF=6, RP=9 Exp 51 smoke vector 0
    v9 = IndependentZeroTestVerifier(ZeroTestParameters(full_rounds=6, partial_rounds=9))
    ev9 = v9.evaluate(exp51_smoke_vector_0())
    ok4 = (
        list(ev9.hash_output) == FROZEN_VECTORS["smoke0_rf6_rp9_comp"]
        and ev9.polynomial_residual == FROZEN_VECTORS["smoke0_rf6_rp9_residual"]
    )
    return {
        "zero_state_rf8_rp20": ok1,
        "range16_rf6_rp6": ok2,
        "range16_rf6_rp8": ok3,
        "smoke0_rf6_rp9": ok4,
    }


if __name__ == "__main__":
    results = run_frozen_vector_checks()
    for name, passed in results.items():
        print(f"TEST_VECTOR {name}: {'PASS' if passed else 'FAIL'}")
    assert all(results.values()), f"Frozen vector check failed: {results}"
    print("ALL_FROZEN_VECTORS_PASS=True")
