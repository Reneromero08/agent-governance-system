#!/usr/bin/env python3
"""
Universal verification suite for the 07 catalytic statevector engine.

Run with the isolated Qiskit environment:

    /tmp/opencode/qiskit-venv/bin/python verify_universal.py --full

The suite checks four things:

1. Gate conventions match Qiskit for every named gate.
2. Random universal circuits (Clifford, H/T, Haar 1q/2q) reproduce the exact
   Qiskit statevector, norm, and entanglement entropy.
3. Structured states (Bell, GHZ, W, QFT, Grover) reproduce Qiskit.
4. Forward + inverse restores the state: byte-exact for permutation gates,
   floating-point-close for universal gates.

It also measures the 2^n scaling wall in subprocesses and the Schmidt rank
needed for a random circuit, and runs the dirty-vs-clean tape null control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
TAPE_DIR = Path("/tmp/opencode/catcas_quantum")
RESULTS_DIR = HERE / "results"
TAPE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "_lib"))

from catalytic_statevector import (  # noqa: E402
    CatalyticStatevector,
    H,
    S,
    SDG,
    T,
    TDG,
    X,
    Y,
    Z,
    rx,
    ry,
    rz,
    state_fidelity,
    u_gate,
)

from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import (  # noqa: E402
    Operator,
    Statevector,
    partial_trace,
    random_clifford,
    random_unitary,
)

TOL = 1e-10


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #


def engine(n: int, tag: str, tape_bytes: int | None = None) -> CatalyticStatevector:
    path = TAPE_DIR / f"verify_{tag}_{n}q.bin"
    return CatalyticStatevector(
        n,
        tape_path=path,
        tape_bytes=tape_bytes or max(1 << 14, (1 << n) * 16),
        block_complex=1 << 16,
    )


def qiskit_state(qc: QuantumCircuit) -> np.ndarray:
    return np.asarray(Statevector.from_instruction(qc).data, dtype=np.complex128)


def replay(qc: QuantumCircuit, eng: CatalyticStatevector) -> None:
    """Replay a Qiskit circuit using matrices extracted from the circuit."""
    for instruction in qc.data:
        operation = instruction.operation
        qubits = [qc.find_bit(q).index for q in instruction.qubits]
        matrix = np.asarray(Operator(operation).data, dtype=np.complex128)
        if len(qubits) == 1:
            eng.apply_1q(matrix, qubits[0], operation.name)
        elif len(qubits) == 2:
            eng.apply_2q(matrix, qubits[0], qubits[1], operation.name)
        else:  # pragma: no cover - the suite only builds 1q/2q circuits
            raise ValueError(f"unsupported gate width {len(qubits)}: {operation.name}")


def entropy_of_qiskit(state: np.ndarray, n: int, cut: int) -> float:
    keep = list(range(cut, n))
    rho = partial_trace(Statevector(state), keep).data
    eigenvalues = np.linalg.eigvalsh(rho)
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    return float(-np.sum(eigenvalues * np.log2(eigenvalues)))


def record(results: list[dict], name: str, passed: bool, **metrics) -> None:
    entry = {"name": name, "passed": bool(passed), **metrics}
    results.append(entry)
    status = "PASS" if passed else "FAIL"
    detail = ", ".join(
        f"{key}={value:.3e}" if isinstance(value, float) else f"{key}={value}"
        for key, value in metrics.items()
    )
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))


# --------------------------------------------------------------------------- #
#  1. Gate conventions
# --------------------------------------------------------------------------- #


def test_gate_conventions(results: list[dict]) -> None:
    print("\n[1] Gate conventions vs Qiskit")

    cases: list[tuple[str, int, Callable, Callable]] = [
        ("X", 1, lambda qc: qc.x(0), lambda e: e.x(0)),
        ("Y", 1, lambda qc: qc.y(0), lambda e: e.y(0)),
        ("Z", 1, lambda qc: qc.z(0), lambda e: e.z(0)),
        ("H", 1, lambda qc: qc.h(0), lambda e: e.h(0)),
        ("S", 1, lambda qc: qc.s(0), lambda e: e.s(0)),
        ("Sdg", 1, lambda qc: qc.sdg(0), lambda e: e.sdg(0)),
        ("T", 1, lambda qc: qc.t(0), lambda e: e.t(0)),
        ("Tdg", 1, lambda qc: qc.tdg(0), lambda e: e.tdg(0)),
        ("Rx(0.37)", 1, lambda qc: qc.rx(0.37, 0), lambda e: e.rx(0.37, 0)),
        ("Ry(-0.81)", 1, lambda qc: qc.ry(-0.81, 0), lambda e: e.ry(-0.81, 0)),
        ("Rz(1.2)", 1, lambda qc: qc.rz(1.2, 0), lambda e: e.rz(1.2, 0)),
        ("U(0.3,0.4,0.5)", 1, lambda qc: qc.u(0.3, 0.4, 0.5, 0), lambda e: e.u(0.3, 0.4, 0.5, 0)),
        (
            "CX(0->1) on |10>",
            2,
            lambda qc: (qc.x(0), qc.cx(0, 1)),
            lambda e: (e.x(0), e.cx(0, 1)),
        ),
        (
            "CX(1->0) on |10>",
            2,
            lambda qc: (qc.x(0), qc.cx(1, 0)),
            lambda e: (e.x(0), e.cx(1, 0)),
        ),
        (
            "CZ on |+0>",
            2,
            lambda qc: (qc.h(0), qc.cz(0, 1)),
            lambda e: (e.h(0), e.cz(0, 1)),
        ),
        (
            "SWAP on |10>",
            2,
            lambda qc: (qc.x(0), qc.swap(0, 1)),
            lambda e: (e.x(0), e.swap(0, 1)),
        ),
        (
            "CCX on |110>",
            3,
            lambda qc: (qc.x(0), qc.x(1), qc.ccx(0, 1, 2)),
            lambda e: (e.x(0), e.x(1), e.ccx(0, 1, 2)),
        ),
    ]

    for name, n, qiskit_build, engine_build in cases:
        qc = QuantumCircuit(n)
        qiskit_build(qc)
        reference = qiskit_state(qc)
        with engine(n, f"gate_{name.replace(' ', '_').replace('(', '').replace(')', '').replace('>', '')}") as eng:
            eng.initialize_basis(0)
            engine_build(eng)
            got = eng.snapshot()
            fidelity = state_fidelity(reference, got)
            max_error = eng.max_amplitude_error(reference)
            record(results, f"gate/{name}", fidelity > 1.0 - TOL and max_error < TOL,
                   fidelity=fidelity, max_error=max_error)


# --------------------------------------------------------------------------- #
#  2. Random circuits
# --------------------------------------------------------------------------- #


def random_mixed_circuit(n: int, depth: int, seed: int) -> QuantumCircuit:
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for _ in range(depth):
        kind = int(rng.integers(0, 6))
        if kind == 0:
            qc.h(int(rng.integers(n)))
        elif kind == 1:
            qc.t(int(rng.integers(n)))
        elif kind == 2:
            a, b = rng.choice(n, 2, replace=False)
            qc.cx(int(a), int(b))
        elif kind == 3:
            qc.unitary(random_unitary(2, seed=int(rng.integers(1 << 30))), [int(rng.integers(n))])
        elif kind == 4:
            a, b = rng.choice(n, 2, replace=False)
            qc.unitary(
                random_unitary(4, seed=int(rng.integers(1 << 30))), [int(a), int(b)]
            )
        else:
            qc.rz(float(rng.uniform(-np.pi, np.pi)), int(rng.integers(n)))
    return qc


def test_random_circuits(results: list[dict], full: bool) -> None:
    print("\n[2] Random universal circuits vs Qiskit")
    sizes = [4, 5, 6, 8, 10, 12] if full else [4, 5, 6, 8]
    seeds = 4 if full else 2
    for n in sizes:
        for seed in range(seeds):
            qc = random_mixed_circuit(n, depth=3 * n, seed=1000 * n + seed)
            reference = qiskit_state(qc)
            with engine(n, f"rand_{seed}") as eng:
                eng.initialize_basis(0)
                replay(qc, eng)
                got = eng.snapshot()
                fidelity = state_fidelity(reference, got)
                max_error = eng.max_amplitude_error(reference)
                norm_error = abs(eng.norm() - 1.0)
                entropy_error = 0.0
                for cut in sorted({1, n // 2, n - 1}):
                    entropy_error = max(
                        entropy_error,
                        abs(eng.entanglement_entropy(cut) - entropy_of_qiskit(reference, n, cut)),
                    )
                record(
                    results,
                    f"random/mixed/n={n}/seed={seed}",
                    fidelity > 1.0 - TOL and max_error < TOL and norm_error < TOL and entropy_error < TOL,
                    fidelity=fidelity,
                    max_error=max_error,
                    norm_error=norm_error,
                    entropy_error=entropy_error,
                )

        # Clifford circuit (classically efficient, but still a good state test)
        clifford = random_clifford(n, seed=2000 + n)
        qc = clifford.to_circuit()
        reference = qiskit_state(qc)
        with engine(n, "clifford") as eng:
            eng.initialize_basis(0)
            replay(qc, eng)
            fidelity = state_fidelity(reference, eng.snapshot())
            max_error = eng.max_amplitude_error(reference)
            record(results, f"random/clifford/n={n}", fidelity > 1.0 - TOL and max_error < TOL,
                   fidelity=fidelity, max_error=max_error)


# --------------------------------------------------------------------------- #
#  3. Structured states
# --------------------------------------------------------------------------- #


def test_structured(results: list[dict]) -> None:
    print("\n[3] Structured states")

    # Bell + CHSH
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    reference = qiskit_state(qc)
    with engine(2, "bell") as eng:
        eng.initialize_basis(0)
        eng.h(0)
        eng.cx(0, 1)
        fidelity = state_fidelity(reference, eng.snapshot())
        chsh = eng.chsh()
        record(results, "structured/bell", fidelity > 1.0 - TOL and abs(chsh - 2 * np.sqrt(2)) < 1e-9,
               fidelity=fidelity, chsh=chsh)

    # GHZ
    n = 6
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    reference = qiskit_state(qc)
    with engine(n, "ghz") as eng:
        eng.initialize_basis(0)
        eng.h(0)
        for q in range(n - 1):
            eng.cx(q, q + 1)
        fidelity = state_fidelity(reference, eng.snapshot())
        entropy = eng.entanglement_entropy(n // 2)
        record(results, "structured/ghz", fidelity > 1.0 - TOL and abs(entropy - 1.0) < 1e-9,
               fidelity=fidelity, entropy=entropy)

    # W state: Ry(alpha) on q0, then a controlled-Ry(pi/2) on q1 with q0
    # flipped into the control position.
    alpha = 2.0 * np.arccos(np.sqrt(2.0 / 3.0))
    qc = QuantumCircuit(3)
    qc.ry(alpha, 0)
    qc.x(0)
    qc.cry(np.pi / 2.0, 0, 1)
    qc.x(0)
    reference = qiskit_state(qc)
    with engine(3, "w") as eng:
        eng.initialize_basis(0)
        eng.ry(alpha, 0)
        eng.x(0)
        eng.apply_controlled_1q(ry(np.pi / 2.0), 0, 1)
        eng.x(0)
        fidelity = state_fidelity(reference, eng.snapshot())
        record(results, "structured/w", fidelity > 1.0 - TOL, fidelity=fidelity)

    # QFT (4 qubits, explicit H + controlled phase + swaps)
    n = 4
    qc = QuantumCircuit(n)
    for j in range(n):
        qc.h(j)
        for k in range(j + 1, n):
            qc.cp(np.pi / (2 ** (k - j)), k, j)
    for q in range(n // 2):
        qc.swap(q, n - 1 - q)
    reference = qiskit_state(qc)
    with engine(n, "qft") as eng:
        eng.initialize_basis(0)
        for j in range(n):
            eng.h(j)
            for k in range(j + 1, n):
                eng.apply_controlled_1q(
                    np.diag([1.0, np.exp(1j * np.pi / (2 ** (k - j)))]), k, j
                )
        for q in range(n // 2):
            eng.swap(q, n - 1 - q)
        fidelity = state_fidelity(reference, eng.snapshot())
        record(results, "structured/qft", fidelity > 1.0 - TOL, fidelity=fidelity)

    # 2-qubit Grover: one iteration, marked |11>
    n = 2
    qc = QuantumCircuit(n)
    qc.h(0)
    qc.h(1)
    qc.cz(0, 1)  # oracle
    qc.h(0)
    qc.h(1)
    qc.x(0)
    qc.x(1)
    qc.cz(0, 1)  # diffusion
    qc.x(0)
    qc.x(1)
    qc.h(0)
    qc.h(1)
    reference = qiskit_state(qc)
    with engine(n, "grover") as eng:
        eng.initialize_basis(0)
        eng.h(0)
        eng.h(1)
        eng.cz(0, 1)
        eng.h(0)
        eng.h(1)
        eng.x(0)
        eng.x(1)
        eng.cz(0, 1)
        eng.x(0)
        eng.x(1)
        eng.h(0)
        eng.h(1)
        fidelity = state_fidelity(reference, eng.snapshot())
        record(results, "structured/grover", fidelity > 1.0 - TOL, fidelity=fidelity)


# --------------------------------------------------------------------------- #
#  4. Restoration
# --------------------------------------------------------------------------- #


def test_restoration(results: list[dict]) -> None:
    print("\n[4] Forward + inverse restoration")

    # Permutation circuit: expect byte-exact state and tape hashes.
    n = 5
    with engine(n, "restore_perm", tape_bytes=1 << 18) as eng:
        eng.initialize_basis(0)
        state_hash = eng.hash_state()
        tape_hash = eng.hash_tape()
        for q in range(n - 1):
            eng.cx(q, q + 1)
        eng.ccx(0, 1, 2)
        eng.swap(2, 4)
        eng.x(3)
        eng.inverse()
        record(
            results,
            "restore/permutation",
            eng.hash_state() == state_hash and eng.hash_tape() == tape_hash,
            state_hash_equal=eng.hash_state() == state_hash,
            tape_hash_equal=eng.hash_tape() == tape_hash,
        )

    # Universal circuit: expect floating-point tolerance, not hash equality.
    n = 5
    rng = np.random.default_rng(11)
    with engine(n, "restore_universal", tape_bytes=1 << 18) as eng:
        eng.initialize_basis(0)
        initial = np.zeros(1 << n, dtype=np.complex128)
        initial[0] = 1.0
        for _ in range(12):
            kind = int(rng.integers(0, 3))
            if kind == 0:
                eng.h(int(rng.integers(n)))
            elif kind == 1:
                eng.t(int(rng.integers(n)))
            else:
                a, b = rng.choice(n, 2, replace=False)
                eng.cx(int(a), int(b))
        eng.inverse()
        max_error = eng.max_amplitude_error(initial)
        record(
            results,
            "restore/universal",
            max_error < 1e-12,
            max_error=max_error,
            hash_equal=eng.hash_state() == eng.init_hash,
        )


# --------------------------------------------------------------------------- #
#  5. Scaling wall
# --------------------------------------------------------------------------- #


def scale_one(n: int) -> dict:
    """Run one qubit count in a fresh process and return timings/memory."""
    path = TAPE_DIR / f"scale_{n}.bin"
    state_bytes = (1 << n) * 16
    started = time.perf_counter()
    eng = CatalyticStatevector(
        n, tape_path=path, tape_bytes=state_bytes, block_complex=1 << 20
    )
    create_s = time.perf_counter() - started

    started = time.perf_counter()
    eng.initialize_basis(0)
    init_s = time.perf_counter() - started

    started = time.perf_counter()
    eng.h(0)
    h_s = time.perf_counter() - started

    started = time.perf_counter()
    eng.cx(0, 1)
    cx_s = time.perf_counter() - started

    started = time.perf_counter()
    norm = eng.norm()
    norm_s = time.perf_counter() - started

    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    eng.close(delete=True)
    return {
        "n": n,
        "state_bytes": state_bytes,
        "create_s": create_s,
        "init_s": init_s,
        "h_s": h_s,
        "cx_s": cx_s,
        "norm_s": norm_s,
        "norm": norm,
        "peak_rss_kb": peak_kb,
    }


def test_scaling(results: list[dict], full: bool) -> None:
    print("\n[5] Statevector scaling wall")
    sizes = [10, 12, 14, 16, 18, 20, 22, 24] if full else [10, 12, 14, 16]
    for n in sizes:
        completed = subprocess.run(
            [sys.executable, __file__, "--scale-one", str(n)],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        results.append({"name": f"scaling/n={n}", "passed": True, **payload})
        print(
            f"  [DATA] n={n:2d}  state={payload['state_bytes'] / 2**20:8.1f} MiB  "
            f"H={payload['h_s']:7.3f}s  CX={payload['cx_s']:7.3f}s  "
            f"peakRSS={payload['peak_rss_kb'] / 1024:8.1f} MiB"
        )


# --------------------------------------------------------------------------- #
#  6. Entanglement wall
# --------------------------------------------------------------------------- #


def test_entanglement_wall(results: list[dict]) -> None:
    print("\n[6] Schmidt-rank wall for random circuits")
    n = 14
    cut = n // 2
    for depth in [1, 2, 4, 8, 12, 16]:
        qc = QuantumCircuit(n)
        rng = np.random.default_rng(7000 + depth)
        for _ in range(depth):
            for q in range(n):
                if rng.random() < 0.5:
                    qc.h(q)
            for q in range(0, n - 1, 2):
                qc.cx(q, q + 1)
            for q in range(1, n - 1, 2):
                qc.cx(q, q + 1)
        state = qiskit_state(qc)
        matrix = state.reshape(1 << (n - cut), 1 << cut)
        singular = np.linalg.svd(matrix, compute_uv=False)
        probs = singular * singular
        probs = probs[probs > 1e-15]
        entropy = float(-np.sum(probs * np.log2(probs)))
        cumulative = np.cumsum(np.sort(probs)[::-1])
        chi_90 = int(np.searchsorted(cumulative, 0.90) + 1)
        chi_99 = int(np.searchsorted(cumulative, 0.99) + 1)
        results.append(
            {
                "name": f"entanglement/depth={depth}",
                "passed": True,
                "n": n,
                "cut": cut,
                "entropy_bits": entropy,
                "chi_90": chi_90,
                "chi_99": chi_99,
                "max_chi": 1 << cut,
            }
        )
        print(
            f"  [DATA] depth={depth:2d}  S={entropy:5.2f} bits  "
            f"chi90={chi_90:5d}  chi99={chi_99:5d}  (max {1 << cut})"
        )

    # Structured control: GHZ needs chi = 2 at every cut.
    n = 14
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    state = qiskit_state(qc)
    matrix = state.reshape(1 << (n // 2), 1 << (n // 2))
    singular = np.linalg.svd(matrix, compute_uv=False)
    probs = singular * singular
    probs = probs[probs > 1e-15]
    results.append(
        {
            "name": "entanglement/ghz_control",
            "passed": True,
            "n": n,
            "entropy_bits": float(-np.sum(probs * np.log2(probs))),
            "chi_99": int(np.sum(probs > 0.01)),
        }
    )
    print(f"  [DATA] GHZ control: S={-np.sum(probs * np.log2(probs)):.2f} bits, chi99={int(np.sum(probs > 0.01))}")


# --------------------------------------------------------------------------- #
#  7. Mean-field control
# --------------------------------------------------------------------------- #


def test_mean_field(results: list[dict]) -> None:
    print("\n[7] Mean-field '1M qubit' control")
    for n in [6, 10, 14]:
        # Exact GHZ: one Hadamard, then a CNOT chain.
        qc = QuantumCircuit(n)
        qc.h(0)
        for q in range(n - 1):
            qc.cx(q, q + 1)
        exact = qiskit_state(qc)
        # The 1_infinity_quantum.py state after its global Hadamard: |+>^n.
        mean_field = np.ones(1 << n, dtype=np.complex128) / np.sqrt(1 << n)
        fidelity = state_fidelity(exact, mean_field)
        # Best possible product-state approximation to GHZ: |0>^n or |1>^n.
        product_best = np.zeros(1 << n, dtype=np.complex128)
        product_best[0] = 1.0
        best_fidelity = state_fidelity(exact, product_best)
        results.append(
            {
                "name": f"mean_field/ghz_n={n}",
                "passed": True,
                "n": n,
                "fidelity_meanfield_vs_ghz": fidelity,
                "fidelity_best_product_vs_ghz": best_fidelity,
            }
        )
        print(
            f"  [DATA] n={n:2d}  mean-field |+>^n fidelity vs GHZ = {fidelity:.3e}  "
            f"(best product = {best_fidelity:.3f})"
        )


# --------------------------------------------------------------------------- #
#  8. Dirty vs clean tape null control
# --------------------------------------------------------------------------- #


def _zero_tape(size_mb: int, seed: int):
    from catalytic_tape import CatalyticTape

    tape = CatalyticTape(size_mb=size_mb, seed=seed)
    tape.tape = bytearray(len(tape.tape))
    tape.initial_hash = hashlib.sha256(tape.tape).hexdigest()
    return tape


def _tape_workload(tape, payloads: list[bytes]) -> float:
    started = time.perf_counter()
    for payload in payloads:
        tape.record_operation(payload)
    tape.uncompute()
    tape.verify()
    return time.perf_counter() - started


def test_dirty_clean(results: list[dict]) -> None:
    print("\n[8] Dirty-tape vs clean-tape null control")
    from catalytic_tape import CatalyticTape

    payloads = [bytes([(i * 37 + j) % 251 for j in range(4096)]) for i in range(64)]
    runs = 3
    dirty_times, clean_times = [], []
    for run in range(runs):
        dirty = CatalyticTape(size_mb=8, seed=42 + run)
        clean = _zero_tape(8, seed=42 + run)
        dirty_times.append(_tape_workload(dirty, payloads))
        clean_times.append(_tape_workload(clean, payloads))
    dirty_mean = float(np.mean(dirty_times))
    clean_mean = float(np.mean(clean_times))
    ratio = dirty_mean / clean_mean
    results.append(
        {
            "name": "dirty_vs_clean",
            "passed": 0.8 < ratio < 1.25,
            "dirty_s": dirty_mean,
            "clean_s": clean_mean,
            "ratio": ratio,
            "payload_bytes": sum(len(p) for p in payloads),
        }
    )
    print(
        f"  [DATA] dirty={dirty_mean:.6f}s  clean={clean_mean:.6f}s  "
        f"ratio={ratio:.3f}  payload={sum(len(p) for p in payloads)} B"
    )


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="larger sizes and more seeds")
    parser.add_argument("--scale-one", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--json", type=Path, default=RESULTS_DIR / "verify_universal.json")
    args = parser.parse_args()

    if args.scale_one is not None:
        print(json.dumps(scale_one(args.scale_one)))
        return 0

    started = time.time()
    results: list[dict] = []

    test_gate_conventions(results)
    test_random_circuits(results, full=args.full)
    test_structured(results)
    test_restoration(results)
    test_entanglement_wall(results)
    test_mean_field(results)
    test_dirty_clean(results)
    test_scaling(results, full=args.full)

    failures = [entry for entry in results if not entry["passed"]]
    summary = {
        "suite": "verify_universal",
        "full": args.full,
        "python": sys.version,
        "numpy": np.__version__,
        "qiskit": __import__("qiskit").__version__,
        "elapsed_s": time.time() - started,
        "total": len(results),
        "passed": len(results) - len(failures),
        "failed": len(failures),
        "failures": failures,
        "results": results,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n{summary['passed']}/{summary['total']} checks passed in {summary['elapsed_s']:.1f}s")
    print(f"results: {args.json}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
