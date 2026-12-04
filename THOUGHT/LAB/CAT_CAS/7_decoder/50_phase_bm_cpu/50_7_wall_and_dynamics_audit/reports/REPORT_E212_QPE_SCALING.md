# E212 - the QPE order-finding scaling and the statevector wall

**Prereg:** `goals/PREREG_E212_QPE_SCALING.md`
**Code:** `experiments/E212_qpe_scaling.py`,
`experiments/hw/E212_qpe.c`
**Run:** `experiments/E212_run.txt`
**Data:** `experiments/E212_qpe_scaling.json`

**Frame:** bridge

**Carrier:** software_orbit
**Hardware dependency:** none (host CPU; the C dense harness)

---

## 1. Why this run exists

E211 computed the orbit on the QEMU tape and recovered `r` with `M=512 = Omega(r)` samples.
E212 tests the explicit `poly(log N)` route: the phase-estimation circuit with `t=2n` control
qubits and `w=n` value qubits, the Hadamards, the controlled modular multiplications, and the
inverse QFT. The dense state is `3n` qubits; the compiled circuit is `2n+2`.

## 2. The circuit and the exact sparse marginal

The dense C harness (`experiments/hw/E212_qpe.c`) keeps one state array in value-major layout
`state[y*Q+x]`, applies the controlled permutation to the value register for each control bit,
runs a radix-2 FFT along the contiguous control axis, and sums the marginal. It uses one
state array plus a small per-thread column buffer; no dense QFT matrix.

The exact sparse marginal groups the `Q` exponent values by `y = a^x mod N` and FFTs each
group's indicator. The value register is a permutation, so this is exact, and it uses
`O(Q)` memory instead of `O(2^(3n))`.

## 3. The measurement

```text
N     n  t  qubits  r   dense_s  sparse_s  maxdiff   gates   dense GiB  wall
15    4  8    12     4   1.0000   1.0000   3.3e-16    164    0.000     0.002s
21    5 10    15     6   1.0000   1.0000   1.4e-15    305    0.000     0.003s
35    6 12    18    12   1.0000   1.0000   3.1e-15    510    0.004     0.007s
77    7 14    21    30   1.0000   1.0000   8.7e-15    791    0.031     0.089s
143   8 16    24    60   1.0000   1.0000   2.1e-14   1160    0.250     0.549s
323   9 18    27    72   1.0000   1.0000   5.0e-14   1629    2.000     5.370s
```

The dense C state matches the exact sparse marginal to `5e-14`. Both recover `r` with
probability 1.0 for all six cases. The gate model is `t(t+1)/2 + t*n^2`; the log-log slope is
`2.832`.

## 4. The wall

```text
dense state bytes = 2^(3n) * 16
N=323   (27 qubits)   2.0 GiB   fits
N=1023  (30 qubits)  16.0 GiB   over the 8 GiB cap
N=2047  (33 qubits) 128.0 GiB   over the cap
```

The prereg's `17.2` is the decimal GB figure; the binary GiB figure is `16.0`. The dense full
state fits the ladder through N=323 and hits the 8 GiB cap at N=1023. The sparse marginal runs
N=323 in about 0.5s and a few MB.

The QPE route is `poly(log N)` in gates (`n^3`) and qubits (`2n+2` compiled, `3n` simulated).
It is the quantum route: the classical dense state is `2^(3n)`. There is no general RSA break
on the classical tape. The jackpot is the quantum register at scale, not the statevector.

Verdict: `QPE_POLY_ROUTE_CONFIRMED_CLASSICAL_STATEVECTOR_WALL_2_3N`.

## 5. Checks

```text
PASS  16/16
```

The checks cover the dense recovery, the dense/sparse match, the gate slope, the qubit counts,
the 8 GiB wall, and the no-jackpot clause.

## Next step

Run the sparse exact QPE at N=1023 and N=2047 (30 and 33 qubits), where the dense state is
16.0 and 128.0 GiB, to confirm the success and the gate count without the dense array.

```text
carrier: software_orbit
geometry: the sparse grouped-FFT marginal at t=2n; Q=2^20, 2^22; r=10, 11
tape-native loop: (N,a,t,w) -> grouped FFT -> success -> gates/qubits; dense bytes projected
repro: python3 experiments/E213_qpe_large.py (planned)
hardware dependency: none for the sparse run; the dense wall is 16.0/128.0 GiB
```

No jackpot.
