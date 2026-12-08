# E214 - the sparse QPE at 36/39 qubits and the RSA-2048 ledger

**Prereg:** `goals/PREREG_E214_QPE_LADDER.md`
**Code:** `experiments/E214_qpe_ladder.py`,
`experiments/hw/E214_qpe_ladder.c`
**Run:** `experiments/E214_run.txt`
**Data:** `experiments/E214_qpe_ladder.json`

**Frame:** bridge

**Carrier:** software_orbit
**Hardware dependency:** none for the sparse run; the RSA-2048 general break requires the
fault-tolerant 4098-logical / 6-20M-physical machine.

---

## 1. Why this run exists

E213 confirmed the QPE at 30/33 qubits with the numpy sparse marginal. E214 extends the
ladder to N=4095 (36 qubits) and N=8191 (39 qubits) with a lean C/OpenMP grouped FFT, and
writes the fault-tolerant RSA-2048 resource ledger.

## 2. The C harness

`experiments/hw/E214_qpe_ladder.c` keeps one complex FFT array, one power array, one orbit
array, and one twiddle table. The value register is a permutation of the exponent, so the
control distribution is the average of the periodograms of the orbit-value indicator groups.
No dense `2^(3n)` state, no QFT matrix. OpenMP parallelizes the butterflies and the group
accumulation.

## 3. The measurement

```text
N      n  t  qubits  r   sumP     success   gates  dense GiB  sparse RSS  fft
4095  12 24    36    12  1.000000 0.9999987   3756    1024.00    0.56 GiB   12.9s
8191  13 26    39    13  1.000000 0.9999985   4745    8192.00    2.25 GiB   66.5s
```

Both recover the order. The dense states would be 1 TiB and 8 TiB; the sparse runs use 0.56
and 2.25 GiB. The gate counts are 3756 and 4745; the simulated state is `3n` qubits and the
compiled circuit is `2n+2`.

## 4. The RSA-2048 resource ledger

```text
logical qubits     4098        (2n + 2, E52/E70)
physical qubits    6-20M       (1.8e6x the 11-qubit E39, E52/E70)
model gates        17,188,259,840   (t(t+1)/2 + t*n^2, t=4096, n=2048)
dense state        2^6144 amplitudes
sparse FFT         2^4096 amplitudes
classical sieve    2^117       (E52)
```

The QPE route is `poly(log N)` in the quantum circuit. The classical dense state is `2^(3n)`
and the sparse FFT is `2^(2n)`; RSA-2048 is out of reach for both. The general RSA break needs
the fault-tolerant machine at the 4098-logical / 6-20M-physical scale, not another classical
ladder step.

Verdict: `SPARSE_QPE_36_39_QUBITS_RSA2048_LEDGER`.

## 5. Checks

```text
PASS  14/14
```

The checks cover the orders, the marginal sums, the success at both sizes, the dense/sparse
memory, the gate and qubit counts, the RSA-2048 ledger, and the no-jackpot clause.

## Next step

Extend the C grouped FFT to N=16383 (42 qubits, `Q=2^28`, `r=14`), where the dense state is
`2^42` amplitudes and the sparse FFT array is 4.3 GB, to locate the next `2^(2n)` wall at
`Q=2^30`.

```text
carrier: software_orbit
geometry: the C grouped FFT at N=16383 (42 qubits, Q=2^28, r=14); then the 2^30 FFT wall
tape-native loop: (N,a,t,w) -> C grouped FFT -> success -> gates/qubits; dense bytes projected
repro: python3 experiments/E215_qpe_42.py (planned)
hardware dependency: none for the sparse run; the RSA-2048 general break requires the
  fault-tolerant 4098-logical / 6-20M-physical machine
```

No jackpot.
