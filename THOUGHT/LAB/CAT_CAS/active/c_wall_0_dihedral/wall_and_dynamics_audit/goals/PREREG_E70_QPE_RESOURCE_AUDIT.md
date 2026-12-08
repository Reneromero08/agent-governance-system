# PREREG E70 - the quantum/catalytic resource audit of the QPE route

**Status:** declared before the audit computation.

**Claim ceiling:** an evidence audit of the recorded QPE and catalytic costs. Not a new
algorithm, not a compute advantage.

## The object

```text
E39   the small-N QPE, T=6, 10-11 qubits, exact simulation, 4/4 pairs.
E52   the 2048-bit resource count: 4098 logical, 6-20M physical, 1.8e6x the 11 qubits.
E43   the branch restoration: p_x = |c_x|^2, at most 1/order.
V15   the catalytic state prep: O(N^1.5 log N) vs the non-catalytic O(N^2.5); the
      classical N log N is still cheaper by sqrt N.
V16   the even projection is lossy; the no-go applies to the projection.
V17   the cotangent lift: q restored to 1.67e-16, p slope 1.78e-2 per step, projected
      p 2.56e15 at 1990 steps.
```

## The target

`cos(2 pi k / r)` at `n = log2 N` with all four of:

```text
poly(n) logical qubits/gates/shots
poly(n) physical resources
exact substrate restoration
no exponential cotangent-momentum transfer
```

## Predictions

```text
P1  the QPE recovers the order 4/4 at T=6; the logical count is 2.0 per bit (4098 at
    2048 bits), poly(n); the physical overhead is a hardware constant (1.8e6x).
P2  the QPE has no cotangent momentum (it is unitary), but its branch restoration is at
    most 1/order: the read is consumptive.
P3  the catalytic lift restores q exactly but its momentum is exponential (slope > 0;
    projected 2.56e15) and its prep is N^1.5 log N.
P4  no route has all four properties.
```

## Falsifier

A variant with all four properties, measured on the recorded objects or a new one.
