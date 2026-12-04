"""
Catalytic Statevector — universal, tape-backed quantum state simulator.

This is the verification engine for experiment 07.  It differs from
``quantum_simulator.py`` in three ways:

1. Amplitudes are ``complex128``, not ``int64`` pairs, so non-permutation
   gates (H, S, T, rotations, arbitrary unitaries) are representable.
2. The state lives in a memory-mapped file (the "tape") and gates are
   streamed in fixed-size blocks.  Clean RAM is bounded by ``block_complex``
   and does not grow with the qubit count.
3. Every gate records its matrix, so ``inverse()`` applies the conjugate
   transpose in reverse order.  This is the honest form of the catalytic
   restoration claim: ``U^dagger U = I``.  It is exact for permutation
   gates and approximate (floating point) for irrational amplitudes.

The engine is a classical statevector simulator.  It is not a quantum
computer and it does not evade the 2^n memory/time bound.
"""

from __future__ import annotations

import hashlib
import mmap
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# --------------------------------------------------------------------------- #
#  Gate matrices (Qiskit conventions)
# --------------------------------------------------------------------------- #

I2 = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0)
S = np.diag([1.0, 1j]).astype(np.complex128)
SDG = S.conj().T
T = np.diag([1.0, np.exp(1j * np.pi / 4.0)]).astype(np.complex128)
TDG = T.conj().T
SWAP4 = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    dtype=np.complex128,
)


def rx(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def rz(theta: float) -> np.ndarray:
    return np.diag(
        [np.exp(-0.5j * theta), np.exp(0.5j * theta)]
    ).astype(np.complex128)


def u_gate(theta: float, phi: float, lam: float) -> np.ndarray:
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    return np.array(
        [
            [c, -np.exp(1j * lam) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
        ],
        dtype=np.complex128,
    )


def is_unitary(matrix: np.ndarray, atol: float = 1e-10) -> bool:
    matrix = np.asarray(matrix, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return False
    return bool(np.allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=atol))


@dataclass
class GateRecord:
    """One applied gate, sufficient to invert it exactly."""

    kind: str  # "1q", "2q", "controlled-1q", "cx", "ccx"
    targets: tuple[int, ...]
    matrix: np.ndarray | None
    label: str = ""
    elapsed_s: float = 0.0


class CatalyticStatevector:
    """A universal n-qubit statevector stored on a memory-mapped tape.

    Parameters
    ----------
    n_qubits:
        Number of qubits.  The state has ``2**n`` complex128 amplitudes.
    tape_path:
        File that backs the state.  Created if missing.  The file must be at
        least ``2**n * 16`` bytes; larger files are allowed (the extra bytes
        are untouched dirty tape).
    tape_bytes:
        Requested file size when creating a new tape.  Defaults to the exact
        state size.  Ignored when the file already exists and is large enough.
    block_complex:
        Maximum number of complex amplitudes handled in one streaming block.
        This is the clean-RAM budget; peak allocations are a small constant
        multiple of it, independent of ``n``.
    dirty:
        If creating a new tape, fill it with random bytes instead of zeros.
        The state is initialized separately to ``|0...0>``, so the dirty bytes
        are overwritten in the state region.  Use ``dirty=False`` for tests
        that need deterministic file contents.
    """

    def __init__(
        self,
        n_qubits: int,
        tape_path: str | os.PathLike[str] | None = None,
        tape_bytes: int | None = None,
        block_complex: int = 1 << 20,
        dirty: bool = False,
        seed: int = 42,
        create: bool = True,
    ) -> None:
        if n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        self.n = int(n_qubits)
        self.dim = 1 << self.n
        self.state_bytes = self.dim * 16
        self.block = int(block_complex)
        if self.block < 1:
            raise ValueError("block_complex must be >= 1")

        if tape_path is None:
            tape_path = (
                Path("/tmp/opencode/catcas_quantum")
                / f"statevector_{self.n}q_{os.getpid()}.bin"
            )
        self.tape_path = Path(tape_path)
        self.tape_path.parent.mkdir(parents=True, exist_ok=True)

        requested = max(int(tape_bytes or self.state_bytes), self.state_bytes)
        if not self.tape_path.exists():
            if not create:
                raise FileNotFoundError(self.tape_path)
            self._create_tape(requested, dirty=dirty, seed=seed)
        else:
            size = self.tape_path.stat().st_size
            if size < self.state_bytes:
                raise ValueError(
                    f"tape {self.tape_path} is {size} bytes; "
                    f"need at least {self.state_bytes}"
                )
            requested = size

        self.tape_bytes = requested
        self._fd = os.open(self.tape_path, os.O_RDWR)
        self._mm = mmap.mmap(self._fd, self.tape_bytes, access=mmap.ACCESS_WRITE)
        self.state = np.frombuffer(self._mm, dtype=np.complex128, count=self.dim)
        if not self.state.flags.writeable:
            raise RuntimeError("state view is not writable")

        self.gate_log: list[GateRecord] = []
        self.init_hash: str | None = None
        self._closed = False

    # ------------------------------------------------------------------ #
    #  Tape lifecycle
    # ------------------------------------------------------------------ #

    def _create_tape(self, size: int, dirty: bool, seed: int) -> None:
        chunk = 1 << 24  # 16 MiB
        rng = np.random.default_rng(seed)
        with open(self.tape_path, "wb") as handle:
            remaining = size
            while remaining > 0:
                take = min(chunk, remaining)
                if dirty:
                    handle.write(rng.integers(0, 256, size=take, dtype=np.uint8).tobytes())
                else:
                    handle.write(b"\x00" * take)
                remaining -= take

    def initialize_basis(self, index: int = 0) -> None:
        """Prepare a computational basis state.  This is input preparation,
        not part of the reversible circuit; it overwrites the state region."""
        if not 0 <= index < self.dim:
            raise ValueError(f"basis index {index} out of range")
        self.state.fill(0.0)
        self.state[index] = 1.0 + 0.0j
        self.gate_log.clear()
        self.init_hash = self.hash_state()

    # ------------------------------------------------------------------ #
    #  Streaming primitives
    # ------------------------------------------------------------------ #

    def _apply_1q_flat(self, flat: np.ndarray, target: int, matrix: np.ndarray) -> None:
        """Apply a 2x2 matrix to ``target`` in a flat complex array."""
        step = 1 << target
        outer = flat.size >> (target + 1)
        u00, u01 = matrix[0, 0], matrix[0, 1]
        u10, u11 = matrix[1, 0], matrix[1, 1]

        if step <= self.block:
            rows = max(1, self.block // step)
            view = flat.reshape(outer, 2, step)
            for start in range(0, outer, rows):
                stop = min(outer, start + rows)
                a = view[start:stop, 0, :]
                b = view[start:stop, 1, :]
                tmp = a.copy()
                a[...] = u00 * a + u01 * b
                b[...] = u10 * tmp + u11 * b
        else:
            for row in range(outer):
                base = row * (step << 1)
                for start in range(0, step, self.block):
                    stop = min(step, start + self.block)
                    a = flat[base + start : base + stop]
                    b = flat[base + step + start : base + step + stop]
                    tmp = a.copy()
                    a[...] = u00 * a + u01 * b
                    b[...] = u10 * tmp + u11 * b

    def _apply_controlled_1q_flat(
        self, flat: np.ndarray, control: int, target: int, matrix: np.ndarray
    ) -> None:
        """Apply a 2x2 matrix to ``target`` when ``control`` is 1."""
        cmask = 1 << control
        tmask = 1 << target
        u00, u01 = matrix[0, 0], matrix[0, 1]
        u10, u11 = matrix[1, 0], matrix[1, 1]
        for start in range(0, flat.size, self.block):
            stop = min(flat.size, start + self.block)
            idx = np.arange(start, stop, dtype=np.int64)
            sel = idx[((idx & cmask) != 0) & ((idx & tmask) == 0)]
            if sel.size == 0:
                continue
            a = flat[sel].copy()
            b = flat[sel | tmask].copy()
            flat[sel] = u00 * a + u01 * b
            flat[sel | tmask] = u10 * a + u11 * b

    def _apply_2q_flat(
        self, flat: np.ndarray, q1: int, q2: int, matrix: np.ndarray
    ) -> None:
        """Apply a 4x4 matrix on ``(q1, q2)``.

        The matrix follows Qiskit's ``Operator`` convention for the qubit
        order ``(q1, q2)``: the local index is ``bit(q1) + 2*bit(q2)``, so
        ``q2`` is the high local bit.  This matches matrices extracted from
        ``qiskit.quantum_info.Operator`` on the same qubit list.
        """
        m1, m2 = 1 << q1, 1 << q2
        for start in range(0, flat.size, self.block):
            stop = min(flat.size, start + self.block)
            idx = np.arange(start, stop, dtype=np.int64)
            sel = idx[((idx & m1) == 0) & ((idx & m2) == 0)]
            if sel.size == 0:
                continue
            i00 = sel
            i01 = sel | m1
            i10 = sel | m2
            i11 = sel | m1 | m2
            a = flat[i00].copy()
            b = flat[i01].copy()
            c = flat[i10].copy()
            d = flat[i11].copy()
            flat[i00] = matrix[0, 0] * a + matrix[0, 1] * b + matrix[0, 2] * c + matrix[0, 3] * d
            flat[i01] = matrix[1, 0] * a + matrix[1, 1] * b + matrix[1, 2] * c + matrix[1, 3] * d
            flat[i10] = matrix[2, 0] * a + matrix[2, 1] * b + matrix[2, 2] * c + matrix[2, 3] * d
            flat[i11] = matrix[3, 0] * a + matrix[3, 1] * b + matrix[3, 2] * c + matrix[3, 3] * d

    def _apply_cx_flat(self, flat: np.ndarray, control: int, target: int) -> None:
        """Native CNOT as a permutation (bit-exact inverse)."""
        cmask, tmask = 1 << control, 1 << target
        for start in range(0, flat.size, self.block):
            stop = min(flat.size, start + self.block)
            idx = np.arange(start, stop, dtype=np.int64)
            sel = idx[((idx & cmask) != 0) & ((idx & tmask) == 0)]
            if sel.size == 0:
                continue
            other = sel | tmask
            a = flat[sel].copy()
            flat[sel] = flat[other]
            flat[other] = a

    def _apply_ccx_flat(
        self, flat: np.ndarray, c1: int, c2: int, target: int
    ) -> None:
        """Native Toffoli as a permutation (bit-exact inverse)."""
        m1, m2, mt = 1 << c1, 1 << c2, 1 << target
        for start in range(0, flat.size, self.block):
            stop = min(flat.size, start + self.block)
            idx = np.arange(start, stop, dtype=np.int64)
            sel = idx[((idx & m1) != 0) & ((idx & m2) != 0) & ((idx & mt) == 0)]
            if sel.size == 0:
                continue
            other = sel | mt
            a = flat[sel].copy()
            flat[sel] = flat[other]
            flat[other] = a

    # ------------------------------------------------------------------ #
    #  Public gate API
    # ------------------------------------------------------------------ #

    def apply_1q(
        self, matrix: np.ndarray, target: int, label: str = "", check: bool = True
    ) -> None:
        matrix = np.asarray(matrix, dtype=np.complex128)
        if matrix.shape != (2, 2):
            raise ValueError(f"expected 2x2 matrix, got {matrix.shape}")
        if check and not is_unitary(matrix):
            raise ValueError("matrix is not unitary")
        started = time.perf_counter()
        self._apply_1q_flat(self.state, target, matrix)
        elapsed = time.perf_counter() - started
        self.gate_log.append(GateRecord("1q", (target,), matrix.copy(), label, elapsed))

    def apply_controlled_1q(
        self,
        matrix: np.ndarray,
        control: int,
        target: int,
        label: str = "",
        check: bool = True,
    ) -> None:
        matrix = np.asarray(matrix, dtype=np.complex128)
        if matrix.shape != (2, 2):
            raise ValueError(f"expected 2x2 matrix, got {matrix.shape}")
        if control == target:
            raise ValueError("control and target must differ")
        if check and not is_unitary(matrix):
            raise ValueError("matrix is not unitary")
        started = time.perf_counter()
        self._apply_controlled_1q_flat(self.state, control, target, matrix)
        elapsed = time.perf_counter() - started
        self.gate_log.append(
            GateRecord("controlled-1q", (control, target), matrix.copy(), label, elapsed)
        )

    def apply_2q(
        self,
        matrix: np.ndarray,
        q1: int,
        q2: int,
        label: str = "",
        check: bool = True,
    ) -> None:
        matrix = np.asarray(matrix, dtype=np.complex128)
        if matrix.shape != (4, 4):
            raise ValueError(f"expected 4x4 matrix, got {matrix.shape}")
        if q1 == q2:
            raise ValueError("q1 and q2 must differ")
        if check and not is_unitary(matrix):
            raise ValueError("matrix is not unitary")
        started = time.perf_counter()
        self._apply_2q_flat(self.state, q1, q2, matrix)
        elapsed = time.perf_counter() - started
        self.gate_log.append(GateRecord("2q", (q1, q2), matrix.copy(), label, elapsed))

    # Named gates ------------------------------------------------------- #

    def h(self, target: int) -> None:
        self.apply_1q(H, target, "H")

    def x(self, target: int) -> None:
        self.apply_1q(X, target, "X")

    def y(self, target: int) -> None:
        self.apply_1q(Y, target, "Y")

    def z(self, target: int) -> None:
        self.apply_1q(Z, target, "Z")

    def s(self, target: int) -> None:
        self.apply_1q(S, target, "S")

    def sdg(self, target: int) -> None:
        self.apply_1q(SDG, target, "Sdg")

    def t(self, target: int) -> None:
        self.apply_1q(T, target, "T")

    def tdg(self, target: int) -> None:
        self.apply_1q(TDG, target, "Tdg")

    def rx(self, theta: float, target: int) -> None:
        self.apply_1q(rx(theta), target, f"Rx({theta:.6g})")

    def ry(self, theta: float, target: int) -> None:
        self.apply_1q(ry(theta), target, f"Ry({theta:.6g})")

    def rz(self, theta: float, target: int) -> None:
        self.apply_1q(rz(theta), target, f"Rz({theta:.6g})")

    def u(self, theta: float, phi: float, lam: float, target: int) -> None:
        self.apply_1q(u_gate(theta, phi, lam), target, "U")

    def cx(self, control: int, target: int) -> None:
        if control == target:
            raise ValueError("control and target must differ")
        started = time.perf_counter()
        self._apply_cx_flat(self.state, control, target)
        elapsed = time.perf_counter() - started
        self.gate_log.append(GateRecord("cx", (control, target), None, "CX", elapsed))

    def ccx(self, c1: int, c2: int, target: int) -> None:
        if len({c1, c2, target}) != 3:
            raise ValueError("ccx qubits must be distinct")
        started = time.perf_counter()
        self._apply_ccx_flat(self.state, c1, c2, target)
        elapsed = time.perf_counter() - started
        self.gate_log.append(GateRecord("ccx", (c1, c2, target), None, "CCX", elapsed))

    def cz(self, control: int, target: int) -> None:
        self.apply_2q(np.diag([1, 1, 1, -1]).astype(np.complex128), control, target, "CZ")

    def swap(self, q1: int, q2: int) -> None:
        self.apply_2q(SWAP4, q1, q2, "SWAP")

    # ------------------------------------------------------------------ #
    #  Inverse / restoration
    # ------------------------------------------------------------------ #

    def inverse(self) -> None:
        """Apply the inverse of every logged gate, in reverse order.

        The log is consumed: after this call the engine holds the restored
        state and an empty log.  This mirrors ``U^dagger U = I``.
        """
        records = list(reversed(self.gate_log))
        self.gate_log.clear()
        for record in records:
            if record.kind == "1q":
                self._apply_1q_flat(self.state, record.targets[0], record.matrix.conj().T)
            elif record.kind == "controlled-1q":
                self._apply_controlled_1q_flat(
                    self.state, record.targets[0], record.targets[1], record.matrix.conj().T
                )
            elif record.kind == "2q":
                self._apply_2q_flat(
                    self.state, record.targets[0], record.targets[1], record.matrix.conj().T
                )
            elif record.kind == "cx":
                self._apply_cx_flat(self.state, record.targets[0], record.targets[1])
            elif record.kind == "ccx":
                self._apply_ccx_flat(
                    self.state, record.targets[0], record.targets[1], record.targets[2]
                )
            else:  # pragma: no cover - defensive
                raise ValueError(f"unknown gate kind {record.kind!r}")

    # ------------------------------------------------------------------ #
    #  Diagnostics (verification only; some allocate O(2^n))
    # ------------------------------------------------------------------ #

    def snapshot(self) -> np.ndarray:
        """Return a copy of the statevector.  Verification only."""
        return np.array(self.state, copy=True)

    def norm(self) -> float:
        total = 0.0
        for start in range(0, self.dim, self.block):
            chunk = self.state[start : start + self.block]
            total += float(np.sum(chunk.real * chunk.real + chunk.imag * chunk.imag))
        return total

    def max_amplitude_error(self, other: np.ndarray) -> float:
        other = np.asarray(other, dtype=np.complex128)
        if other.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {other.shape}")
        worst = 0.0
        for start in range(0, self.dim, self.block):
            chunk = self.state[start : start + self.block]
            worst = max(worst, float(np.max(np.abs(chunk - other[start : start + self.block]))))
        return worst

    def hash_state(self, chunk_bytes: int = 1 << 24) -> str:
        digest = hashlib.sha256()
        view = memoryview(self._mm)[: self.state_bytes]
        for start in range(0, self.state_bytes, chunk_bytes):
            digest.update(view[start : start + chunk_bytes])
        return digest.hexdigest()

    def hash_tape(self, chunk_bytes: int = 1 << 24) -> str:
        digest = hashlib.sha256()
        view = memoryview(self._mm)
        for start in range(0, self.tape_bytes, chunk_bytes):
            digest.update(view[start : start + chunk_bytes])
        return digest.hexdigest()

    def entanglement_entropy(self, cut: int) -> float:
        """Von Neumann entropy (bits) of qubits ``0..cut-1``."""
        if not 1 <= cut < self.n:
            raise ValueError("cut must satisfy 1 <= cut < n")
        # The state index is sum_i bit_i * 2^i, so C-order reshape puts the
        # high qubits on the first axis and qubits 0..cut-1 on the last axis.
        # The Schmidt spectrum is invariant under transposing this split.
        matrix = self.state.reshape(1 << (self.n - cut), 1 << cut)
        singular = np.linalg.svd(matrix, compute_uv=False)
        probs = singular * singular
        probs = probs[probs > 1e-15]
        return float(-np.sum(probs * np.log2(probs)))

    def partial_trace(self, keep: Sequence[int]) -> np.ndarray:
        """Reduced density matrix of the qubits in ``keep``.

        Verification only; allocates the full 2^n tensor.
        """
        keep = list(keep)
        if len(set(keep)) != len(keep):
            raise ValueError("keep contains duplicates")
        tensor = self.state.reshape((2,) * self.n)
        # reshape axis a corresponds to qubit n-1-a
        trace_axes = [self.n - 1 - q for q in range(self.n) if q not in keep]
        rho = tensor
        # tensordot the ket with the bra, tracing the discarded axes
        rho = np.tensordot(rho, rho.conj(), axes=(trace_axes, trace_axes))
        kept_axes = [self.n - 1 - q for q in keep]
        # after tensordot, the remaining axes are the kept ket axes followed by
        # the kept bra axes, in the same order
        dim = 1 << len(keep)
        return np.asarray(rho).reshape(dim, dim)

    def chsh(self) -> float:
        """Maximal CHSH value for a 2-qubit state (verification only)."""
        if self.n != 2:
            raise ValueError("chsh expects exactly 2 qubits")
        rho = np.outer(self.snapshot(), self.snapshot().conj())
        paulis = (X, Y, Z)
        corr = np.zeros((3, 3), dtype=np.float64)
        for i, pi in enumerate(paulis):
            for j, pj in enumerate(paulis):
                corr[i, j] = float(np.real(np.trace(rho @ np.kron(pi, pj))))
        singular = np.linalg.svd(corr, compute_uv=False)
        return float(2.0 * np.sqrt(singular[0] ** 2 + singular[1] ** 2))

    # ------------------------------------------------------------------ #
    #  Lifecycle
    # ------------------------------------------------------------------ #

    def flush(self) -> None:
        self._mm.flush()

    def close(self, delete: bool = False) -> None:
        if self._closed:
            return
        self._mm.flush()
        # The numpy view exports the mmap buffer.  Drop our reference before
        # closing; callers must not keep a view of ``engine.state`` alive.
        state = self.state
        self.state = None  # type: ignore[assignment]
        del state
        self._mm.close()
        os.close(self._fd)
        self._closed = True
        if delete:
            try:
                self.tape_path.unlink()
            except FileNotFoundError:
                pass

    def __enter__(self) -> "CatalyticStatevector":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(delete=False)

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass


def state_fidelity(a: np.ndarray, b: np.ndarray) -> float:
    """| <a|b> |^2 / (||a||^2 ||b||^2), invariant under global phase."""
    a = np.asarray(a, dtype=np.complex128)
    b = np.asarray(b, dtype=np.complex128)
    overlap = np.vdot(a, b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float((abs(overlap) / denom) ** 2)
