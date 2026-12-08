#!/usr/bin/env python3
"""Independent exact Poseidon1 reference used by Exp 51.

This implementation was written from the frozen specification and verifier behavior.
It deliberately does not import the official ``poseidon-tools`` package.  The official
implementation remains the external comparison boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


KOALABEAR_P = 2**31 - 2**24 + 1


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
            raise ValueError("Exp 51 currently freezes the cubic Poseidon1 S-box")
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
        self.mds = tuple(tuple(int(value) % self.prime for value in row) for row in (
            mds if mds is not None else cauchy_mds(self.width, self.prime)
        ))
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

    def permutation_with_trace(
        self,
        state: Iterable[int],
        *,
        active_partial_rounds: int | None = None,
    ) -> tuple[list[int], list[tuple[int, ...]]]:
        values = self._normalize_state(state)
        trace: list[tuple[int, ...]] = [tuple(values)]
        half = self.parameters.full_rounds // 2
        active = self.parameters.partial_rounds if active_partial_rounds is None else int(active_partial_rounds)
        if active < 0 or active > self.parameters.partial_rounds:
            raise ValueError("active_partial_rounds is outside the frozen target schedule")
        constant_index = 0

        for _ in range(half):
            values = self._full_round(values, self.round_constants[constant_index])
            constant_index += 1
            trace.append(tuple(values))
        for _ in range(active):
            values = self._partial_round(values, self.round_constants[constant_index])
            constant_index += 1
            trace.append(tuple(values))

        # Continuation stages retain the target's terminal full-round constants.
        constant_index = half + self.parameters.partial_rounds
        for _ in range(half):
            values = self._full_round(values, self.round_constants[constant_index])
            constant_index += 1
            trace.append(tuple(values))
        return values, trace

    def permutation(
        self,
        state: Iterable[int],
        *,
        active_partial_rounds: int | None = None,
    ) -> list[int]:
        output, _ = self.permutation_with_trace(
            state,
            active_partial_rounds=active_partial_rounds,
        )
        return output

    def compression_mode_hash(
        self,
        inputs: Iterable[int],
        out_length: int | None = None,
        *,
        active_partial_rounds: int | None = None,
    ) -> list[int]:
        values = self._normalize_state(inputs)
        output = self.permutation(values, active_partial_rounds=active_partial_rounds)
        output = [
            (output[index] + values[index]) % self.prime
            for index in range(self.width)
        ]
        length = self.width if out_length is None else int(out_length)
        if length < 1 or length > self.width:
            raise ValueError("out_length must be between one and the state width")
        return output[:length]

    def sponge_hash(self, inputs: Iterable[int], out_length: int = 1) -> list[int]:
        values = [int(value) for value in inputs]
        if not values:
            raise ValueError("sponge input must be non-empty")
        if any(value < 0 or value >= self.prime for value in values):
            raise ValueError("sponge input elements must be canonical field values")
        rate = self.width - 1
        if out_length < 1 or out_length > rate:
            raise ValueError("out_length exceeds the sponge rate")
        state = [0] * self.width
        state[rate] = len(values) % self.prime
        for start in range(0, len(values), rate):
            block = values[start : start + rate]
            for index, value in enumerate(block):
                state[index] = (state[index] + value) % self.prime
            state = self.permutation(state)
        return state[:out_length]
