#!/usr/bin/env python3
"""
Brute-force campaign for the 07 catalytic claims.

This is the "assume the claim is right and push it" script.  It measures:

* the exact statevector wall up to 26 qubits;
* the Schmidt rank a random circuit needs (the tensor-network wall);
* whether a dirty tape beats a clean tape on the same reversible workload;
* whether the moire/grating factoring method scales polynomially, and how it
  compares with Pollard rho and trial division.

Run:

    /tmp/opencode/qiskit-venv/bin/python bruteforce_campaign.py --part all

The script is deliberately conservative with memory.  The largest grating is
2^26 complex128 (~1 GiB) at 48 bits; raise ``--max-bits`` only if the machine
has the RAM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import fft as sfft

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
TAPE_DIR = Path("/tmp/opencode/catcas_quantum")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TAPE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "_lib"))


# --------------------------------------------------------------------------- #
#  Number theory helpers
# --------------------------------------------------------------------------- #


def is_probable_prime(n: int, rounds: int = 12) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(rounds):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def random_semiprime(bits: int) -> tuple[int, int, int]:
    half = bits // 2
    while True:
        p = random.getrandbits(half) | (1 << (half - 1)) | 1
        if is_probable_prime(p):
            break
    while True:
        q = random.getrandbits(half) | (1 << (half - 1)) | 1
        if is_probable_prime(q) and q != p:
            break
    return p * q, p, q


def pollard_brent(n: int, seed: int = 0) -> int:
    """Brent's variant of Pollard rho.  Returns a non-trivial factor."""
    if n % 2 == 0:
        return 2
    rng = random.Random(seed)
    while True:
        y = rng.randrange(1, n)
        c = rng.randrange(1, n)
        m = 128
        g = r = q = 1
        ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = math.gcd(q, n)
                k += m
            r *= 2
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
                if g > 1:
                    break
        if g != n:
            return g


def trial_division(n: int, limit: int | None = None) -> int | None:
    if n % 2 == 0:
        return 2
    limit = limit or math.isqrt(n)
    d = 3
    while d <= limit:
        if n % d == 0:
            return d
        d += 2
    return None


# --------------------------------------------------------------------------- #
#  Moire / grating method (faithful reimplementation of 20.11d)
# --------------------------------------------------------------------------- #


def build_grating(a: int, n: int, m: int) -> np.ndarray:
    """g[i] = exp(2*pi*i * a^i mod n / n), i = 0..m-1."""
    values = np.empty(m, dtype=np.uint64)
    value = 1
    for index in range(m):
        values[index] = value
        value = (value * a) % n
    return np.exp(2j * np.pi * values.astype(np.float64) / n)


def autocorrelation(signal: np.ndarray) -> np.ndarray:
    spectrum = sfft.fft(signal, workers=-1)
    power = spectrum.real * spectrum.real + spectrum.imag * spectrum.imag
    result = sfft.ifft(power, workers=-1).real
    result /= result[0] + 1e-300
    return result


def try_tau(a: int, n: int, tau: int) -> tuple[int, int, str] | None:
    if tau < 2:
        return None
    g = math.gcd(pow(a, tau, n) - 1, n)
    if 1 < g < n:
        return g, n // g, f"tau={tau}"
    if tau % 2 == 0:
        g = math.gcd(pow(a, tau // 2, n) - 1, n)
        if 1 < g < n:
            return g, n // g, f"half({tau})"
    g = math.gcd(pow(a, tau, n) + 1, n)
    if 1 < g < n:
        return g, n // g, f"plus({tau})"
    for multiple in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64):
        candidate = tau * multiple
        g = math.gcd(pow(a, candidate, n) - 1, n)
        if 1 < g < n:
            return g, n // g, f"{tau}x{multiple}"
    return None


def eigen_stage(
    grating: np.ndarray, a: int, n: int, length: int = 2048
) -> tuple[int | None, int | None, str]:
    m = len(grating)
    length = min(length, max(64, m // 2))
    stride = max(1, length // 8)
    rows = min(4096, (m - length) // stride)
    if rows < 2:
        return None, None, "eigen_skip"
    observed = np.empty((rows, length), dtype=np.complex128)
    for index in range(rows):
        observed[index] = grating[index * stride : index * stride + length]
    centered = observed - observed.mean(axis=0, keepdims=True)
    covariance = (centered.conj().T @ centered) / (rows - 1)
    _, eigenvectors = np.linalg.eigh(covariance)
    eigenvectors = eigenvectors[:, ::-1]

    for index in range(min(8, eigenvectors.shape[1])):
        vector = eigenvectors[:, index]
        spectrum = sfft.fft(vector, n=2 * length)
        local = sfft.ifft(np.abs(spectrum) ** 2).real[: length // 2]
        local /= local[0] + 1e-300
        peaks = np.argsort(np.abs(local[2:]))[-4:] + 2
        for tau in peaks:
            found = try_tau(a, n, int(tau))
            if found:
                return found[0], found[1], f"eigen[{index}]/{found[2]}"

    # The published deep fallback: multiples of the top two eigen-peaks.
    for index in range(min(2, eigenvectors.shape[1])):
        vector = eigenvectors[:, index]
        spectrum = sfft.fft(vector, n=2 * length)
        local = sfft.ifft(np.abs(spectrum) ** 2).real[: length // 2]
        local /= local[0] + 1e-300
        peaks = np.argsort(np.abs(local[2:]))[-2:] + 2
        for tau in peaks:
            for multiple in range(1, 2000):
                candidate = int(tau) * multiple
                if candidate > length * 20:
                    break
                if pow(a, candidate, n) == 1:
                    if candidate % 2 == 0:
                        g = math.gcd(pow(a, candidate // 2, n) - 1, n)
                        if 1 < g < n:
                            return g, n // g, f"deep({candidate})"
                    g = math.gcd(pow(a, candidate, n) - 1, n)
                    if 1 < g < n:
                        return g, n // g, f"deep_g({candidate})"
    return None, None, "eigen_fail"


def grating_stage(
    grating: np.ndarray, a: int, n: int
) -> tuple[int | None, int | None, str]:
    m = len(grating)
    ac = autocorrelation(grating)
    search = min(m // 2, 100_000_000)
    if search <= 2:
        return None, None, "ac_skip"
    ac_abs = np.abs(ac[2:search])
    floor = ac_abs.mean() * 2
    peaks = np.nonzero(ac_abs > floor)[0]
    if len(peaks) > 50:
        peaks = peaks[np.argsort(ac_abs[peaks])[-50:]]
    for peak in peaks:
        found = try_tau(a, n, int(peak) + 2)
        if found:
            return found[0], found[1], f"ac/{found[2]}"
    return None, None, "ac_fail"


def run_moire(bits: int, seed: int) -> dict:
    random.seed(seed)
    n, p, q = random_semiprime(bits)
    a = 2
    while math.gcd(a, n) != 1:
        a += 1
    m = 2 ** (bits // 2 + 2)

    started = time.perf_counter()
    grating = build_grating(a, n, m)
    build_s = time.perf_counter() - started

    started = time.perf_counter()
    found_p, found_q, stage = eigen_stage(grating, a, n)
    eigen_s = time.perf_counter() - started

    ac_s = 0.0
    if found_p is None:
        started = time.perf_counter()
        found_p, found_q, stage = grating_stage(grating, a, n)
        ac_s = time.perf_counter() - started

    ok = bool(found_p) and {found_p, found_q} == {p, q}

    started = time.perf_counter()
    rho_factor = pollard_brent(n, seed=seed + 1)
    rho_s = time.perf_counter() - started
    rho_ok = rho_factor in (p, q)

    trial_factor = None
    trial_s = None
    if bits <= 40:
        started = time.perf_counter()
        trial_factor = trial_division(n)
        trial_s = time.perf_counter() - started

    return {
        "bits": bits,
        "seed": seed,
        "n": n,
        "p": p,
        "q": q,
        "a": a,
        "grating_len": m,
        "grating_gib": m * 16 / 2**30,
        "build_s": build_s,
        "eigen_s": eigen_s,
        "ac_s": ac_s,
        "total_s": build_s + eigen_s + ac_s,
        "success": ok,
        "stage": stage,
        "pollard_rho_s": rho_s,
        "pollard_rho_ok": rho_ok,
        "trial_division_s": trial_s,
        "trial_division_ok": trial_factor in (p, q) if trial_factor else False,
    }


# --------------------------------------------------------------------------- #
#  Dirty vs clean tape
# --------------------------------------------------------------------------- #


def _make_tape(size_mb: int, kind: str, seed: int):
    from catalytic_tape import CatalyticTape

    tape = CatalyticTape(size_mb=size_mb, seed=seed)
    if kind == "random":
        pass
    elif kind == "zeros":
        tape.tape = bytearray(len(tape.tape))
    elif kind == "ones":
        tape.tape = bytearray(b"\xff" * len(tape.tape))
    elif kind == "alternating":
        tape.tape = bytearray((b"\xaa\x55" * (len(tape.tape) // 2 + 1))[: len(tape.tape)])
    elif kind == "counter":
        tape.tape = bytearray(bytes(range(256)) * (len(tape.tape) // 256 + 1))[: len(tape.tape)]
    else:
        raise ValueError(kind)
    tape.initial_hash = hashlib.sha256(tape.tape).hexdigest()
    return tape


def tape_entropy(tape) -> float:
    counts = Counter(tape.tape)
    total = len(tape.tape)
    return float(-sum((count / total) * math.log2(count / total) for count in counts.values()))


def run_tape_kind(size_mb: int, kind: str, payloads: list[bytes], repeats: int = 3) -> dict:
    times = []
    restored = True
    bytes_written = 0
    entropy = None
    for repeat in range(repeats):
        tape = _make_tape(size_mb, kind, seed=100 + repeat)
        if entropy is None:
            entropy = tape_entropy(tape)
        started = time.perf_counter()
        for payload in payloads:
            tape.record_operation(payload)
        tape.uncompute()
        try:
            tape.verify()
        except Exception:
            restored = False
        times.append(time.perf_counter() - started)
        bytes_written = tape.bytes_written
    return {
        "kind": kind,
        "size_mb": size_mb,
        "entropy_bits_per_byte": entropy,
        "time_s": float(np.mean(times)),
        "restored": restored,
        "bytes_written": bytes_written,
    }


# --------------------------------------------------------------------------- #
#  Schmidt truncation
# --------------------------------------------------------------------------- #


def run_schmidt_truncation(n: int = 14, depth: int = 12) -> dict:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    rng = np.random.default_rng(12345)
    qc = QuantumCircuit(n)
    for _ in range(depth):
        for q in range(n):
            if rng.random() < 0.5:
                qc.h(q)
        for q in range(0, n - 1, 2):
            qc.cx(q, q + 1)
        for q in range(1, n - 1, 2):
            qc.cx(q, q + 1)
    state = np.asarray(Statevector.from_instruction(qc).data)
    cut = n // 2
    matrix = state.reshape(1 << (n - cut), 1 << cut)
    singular = np.linalg.svd(matrix, compute_uv=False)
    probs = singular * singular
    probs = np.sort(probs)[::-1]
    cumulative = np.cumsum(probs)
    rows = []
    for chi in (1, 2, 4, 8, 16, 32, 64, 128):
        rows.append({"chi": chi, "fidelity": float(cumulative[min(chi, len(cumulative)) - 1])})
    return {"n": n, "cut": cut, "depth": depth, "truncation": rows}


# --------------------------------------------------------------------------- #
#  Scaling
# --------------------------------------------------------------------------- #


def run_scaling(sizes: list[int]) -> list[dict]:
    rows = []
    for n in sizes:
        completed = subprocess.run(
            [sys.executable, str(HERE / "verify_universal.py"), "--scale-one", str(n)],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        rows.append(payload)
        print(
            f"  [DATA] n={n:2d}  state={payload['state_bytes'] / 2**20:8.1f} MiB  "
            f"H={payload['h_s']:7.3f}s  CX={payload['cx_s']:7.3f}s  "
            f"peakRSS={payload['peak_rss_kb'] / 1024:8.1f} MiB"
        )
    return rows


def fit_slope(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    return float(np.polyfit(np.asarray(xs), np.asarray(ys), 1)[0])


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part",
        choices=("all", "moire", "dirty", "scaling", "schmidt"),
        default="all",
    )
    parser.add_argument("--max-bits", type=int, default=48)
    parser.add_argument("--moire-seeds", type=int, default=3)
    parser.add_argument("--json", type=Path, default=RESULTS_DIR / "bruteforce.json")
    args = parser.parse_args()

    report: dict = {
        "campaign": "bruteforce",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "parts": {},
    }

    if args.part in ("all", "moire"):
        print("[A] Moire/grating factoring scaling")
        sizes = [bits for bits in (24, 28, 32, 36, 40, 44, 48) if bits <= args.max_bits]
        rows = []
        for bits in sizes:
            for seed in range(args.moire_seeds):
                row = run_moire(bits, seed)
                rows.append(row)
                print(
                    f"  [DATA] bits={bits:2d} seed={seed} M={row['grating_len']:>12,} "
                    f"build={row['build_s']:6.2f}s total={row['total_s']:6.2f}s "
                    f"ok={row['success']} stage={row['stage']} "
                    f"rho={row['pollard_rho_s'] * 1e3:7.3f}ms"
                )
        by_size = {}
        for bits in sizes:
            subset = [row for row in rows if row["bits"] == bits]
            by_size[bits] = {
                "trials": len(subset),
                "successes": sum(row["success"] for row in subset),
                "mean_build_s": float(np.mean([row["build_s"] for row in subset])),
                "mean_total_s": float(np.mean([row["total_s"] for row in subset])),
                "mean_rho_s": float(np.mean([row["pollard_rho_s"] for row in subset])),
                "stages": dict(Counter(row["stage"] for row in subset)),
            }
        build_slope = fit_slope(
            [bits for bits in sizes],
            [math.log2(max(by_size[bits]["mean_build_s"], 1e-9)) for bits in sizes],
        )
        total_slope = fit_slope(
            [bits for bits in sizes],
            [math.log2(max(by_size[bits]["mean_total_s"], 1e-9)) for bits in sizes],
        )
        report["parts"]["moire"] = {
            "rows": rows,
            "by_size": by_size,
            "build_slope_log2_per_bit": build_slope,
            "total_slope_log2_per_bit": total_slope,
        }
        print(f"  [FIT] log2(build) slope = {build_slope:.3f} per bit (expected 0.5 for 2^(bits/2))")
        print(f"  [FIT] log2(total) slope = {total_slope:.3f} per bit")

    if args.part in ("all", "dirty"):
        print("\n[B] Dirty vs clean tape")
        payloads = [bytes([(i * 37 + j) % 251 for j in range(4096)]) for i in range(64)]
        rows = []
        for size_mb in (8, 32):
            for kind in ("random", "zeros", "ones", "alternating", "counter"):
                row = run_tape_kind(size_mb, kind, payloads)
                rows.append(row)
                print(
                    f"  [DATA] {size_mb:2d} MiB {kind:11s} H={row['entropy_bits_per_byte']:.3f} "
                    f"bits/B time={row['time_s'] * 1e3:7.3f}ms restored={row['restored']}"
                )
        report["parts"]["dirty"] = {"rows": rows}
        random_rows = [row for row in rows if row["kind"] == "random"]
        zero_rows = [row for row in rows if row["kind"] == "zeros"]
        report["parts"]["dirty"]["random_over_zero"] = float(
            np.mean([row["time_s"] for row in random_rows])
            / np.mean([row["time_s"] for row in zero_rows])
        )

    if args.part in ("all", "schmidt"):
        print("\n[C] Schmidt truncation")
        schmidt = run_schmidt_truncation()
        report["parts"]["schmidt"] = schmidt
        for row in schmidt["truncation"]:
            print(f"  [DATA] chi={row['chi']:3d}  fidelity={row['fidelity']:.6f}")

    if args.part in ("all", "scaling"):
        print("\n[D] Statevector scaling")
        sizes = [18, 20, 22, 24, 26]
        rows = run_scaling(sizes)
        slope = fit_slope(sizes, [math.log2(row["h_s"]) for row in rows])
        report["parts"]["scaling"] = {
            "rows": rows,
            "h_slope_log2_per_qubit": slope,
            "memory_slope_log2_per_qubit": fit_slope(
                sizes, [math.log2(row["state_bytes"]) for row in rows]
            ),
        }
        print(f"  [FIT] log2(H time) slope = {slope:.3f} per qubit (expected 1.0)")
        print(
            f"  [FIT] log2(state bytes) slope = "
            f"{report['parts']['scaling']['memory_slope_log2_per_qubit']:.3f} per qubit"
        )

    args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nresults: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
