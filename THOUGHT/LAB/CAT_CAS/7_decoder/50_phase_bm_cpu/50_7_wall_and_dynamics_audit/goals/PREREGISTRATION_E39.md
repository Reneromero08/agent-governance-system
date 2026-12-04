# Pre-registration: E39, arithmetic realised as dynamics at small N

- **Date:** 2026-12-01
- **Status:** committed BEFORE the run.
- **Purpose:** demonstrate class (b) of `papers/NO_GO_ADMISSIBLE_SOURCES.md` at the
  mechanism level, with clean provenance.

---

## 1. Hypothesis

For each public pair `(N, a)`, the phase-estimation circuit built from `(N, a, t, w)`
alone recovers the multiplicative order of `a` mod `N` with probability greater than
`0.9` over 300 shots, after discarding the uninformative outcome `x = 0`.

```text
pairs   (15, 2)   order 4
        (15, 4)   order 2
        (21, 2)   order 6
        (21, 4)   order 3
t       6 control qubits
w       ceil(log2 N) work qubits
shots   300 per pair, seed 4000 + pair index
```

The orders in that table are **verification data**. They are not passed to the circuit
and are not used in the recovery. The recovery uses only `(N, a, t, x)`.

## 2. Construction

```text
state      |0>^t |1>_w
H          on all control qubits
controlled-U^(2^j), U|y> = |a y mod N>, from control j
inverse QFT on the control register
measure    x in [0, 2^t)
recover    the first continued-fraction convergent denominator q of x / 2^t
           with pow(a, q, N) == 1
```

The circuit module `e39_circuit.py` takes `(n_mod, a, t, w)`. Its signature has no
order parameter. The order is computed in the verification section by brute force from
`(N, a)`, which is public computation, not a construction input.

## 3. Killing controls

```text
provenance T1   E39_qpe.py contains no binding of a hidden name
provenance T2   E39_qpe.py imports e39_circuit.py, which has no order parameter
signature       inspect.signature(qpe_distribution) has no order argument
null            a = 1 has order 1 and the outcome x = 0 is the only support; the
                recovery must return 1, not a larger order
```

## 4. Decision rule

```text
DEMONSTRATED  all four pairs recover the order in > 0.9 of the non-zero shots,
              and T1/T2/signature pass
FAILED        any pair below 0.5, or the circuit takes an order input
PARTIAL       between 0.5 and 0.9 on any pair, reported as such
```

## 5. Falsifier

A recovered value that is not the true order on a majority of shots, or a circuit that
cannot be built without the order, would falsify the claim that the mechanism carries
the answer from public data.

## 6. Ceiling

```text
This is an exact statevector simulation at 10-11 qubits. It is NOT a compute
advantage: the simulation is classical and small. It demonstrates that class (b)
exists and that the provenance rule admits it. Capped L5. Nothing crosses Wall A.
```

## 7. Seeds and power

300 shots per pair. The informative outcomes have total probability about
`1 - 1/r` (the `x = 0` peak is about `1/r`), and the recovery is exact on them, so the
expected success rate is near 1. 300 shots gives a standard error below 0.03, enough to
separate `0.9` from `0.5` by a wide margin.
