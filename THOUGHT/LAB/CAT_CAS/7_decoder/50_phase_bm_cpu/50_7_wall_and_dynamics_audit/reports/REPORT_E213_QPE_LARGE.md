# E213 - the exact sparse QPE beyond the dense statevector wall

**Prereg:** `goals/PREREG_E213_QPE_LARGE.md`
**Code:** `experiments/E213_qpe_large.py`
**Run:** `experiments/E213_run.txt`
**Data:** `experiments/E213_qpe_large.json`

**Frame:** bridge

**Carrier:** software_orbit
**Hardware dependency:** none (host CPU; exact sparse marginal)

---

## 1. Why this run exists

E212 located the dense statevector wall: 2.0 GiB at N=323 (27 qubits), 16.0 GiB at N=1023
(30 qubits), 128.0 GiB at N=2047 (33 qubits). E213 runs the exact sparse marginal at the two
cases beyond the 8 GiB cap, without allocating the dense state.

The sparse marginal is exact: the value register is a permutation of the exponent, so the
control distribution is the average of the periodograms of the orbit-value indicator groups.
It uses `O(Q)` memory instead of `O(2^(3n))`.

## 2. The measurement

```text
N      n  t  qubits  r   sumP     success   gates  dense GiB  sparse RSS  build/fft/success
1023  10 20    30    10  1.000000 1.000000   2210    16.00      0.15 GiB   0.08/0.47/0.87s
2047  11 22    33    11  1.000000 0.999999   2915   128.00      0.56 GiB   0.35/2.38/1.40s
```

Both recover the order. The success is `1.000000` at N=1023 and `0.999999` at N=2047. The
sparse run uses 0.15 and 0.56 GiB; the dense states would be 16.0 and 128.0 GiB.

## 3. What it means

The QPE route is confirmed beyond the dense wall: 30 and 33 qubits, orders 10 and 11, gate
counts 2210 and 2915, simulated `3n` qubits, compiled `2n+2` qubits. The gate count continues
the E212 slope. The classical dense state is `2^(3n)`; the sparse exact marginal is `O(Q)` but
still `Q=2^(2n)`, so the classical method is exponential in `n` as well.

The route is `poly(log N)` in the quantum circuit. It is not a general RSA break on classical
hardware. The jackpot at RSA-2048 needs the fault-tolerant quantum register: `2n+2 = 4098`
logical qubits and the E70 physical overhead of 6-20 million, while the classical dense state
would be `2^6144` amplitudes.

Verdict: `SPARSE_QPE_30_33_QUBITS_SUCCESS`.

## 4. Checks

```text
PASS  10/10
```

The checks cover the orders, the marginal sums, the success at both sizes, the 8 GiB dense
wall versus the sub-1 GiB sparse run, the gate and qubit counts, and the no-jackpot clause.

## Next step

Extend the sparse ladder to N=4095 and N=8191 (36 and 39 qubits), where `Q=2^24` and `2^26`
and the dense states are `2^36` and `2^39` amplitudes, to locate the next `2^(2n)` FFT wall.

```text
carrier: software_orbit
geometry: the sparse grouped-FFT marginal at t=2n; Q=2^24, 2^26; r=12, 13
tape-native loop: (N,a,t,w) -> grouped FFT -> success -> gates/qubits; dense bytes projected
repro: python3 experiments/E214_qpe_ladder.py (planned)
hardware dependency: none for the sparse run; the dense wall is 2^36/2^39 amplitudes
```

No jackpot.
