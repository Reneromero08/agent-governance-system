# Case 3: P and DCP are duals; the stated oracle is ill-posed

This note corrects the record. `PREPARATION_CASE3.md` claimed `P => DCP`; that claim is
vacuous. The Wall report's own statement is the right one: preparation and DCP are duals,
not the same problem, and no reduction was established. This note makes the relation
precise, proves the stated oracle is ill-posed, and records the finite check.

## Definitions

```text
N odd, d in Z_N, sigma(d) = N - d
|g_d> = N^{-1/2} sum_m e^{2 pi i m d / N} |m>
f       a public bijection on Z_N; X = f(d)
P       given X, produce |g_d>
DCP     given |g_d>, produce d
```

## The claimed reduction is vacuous

The old argument was: "run `P(X)` to obtain `|g_d>`, then run the DCP solver." That
assumes the DCP solver it claims to derive. A DCP solver takes `|g_d>` as input and
returns `d`; it does not need `P`, and `P` does not supply the solver. `P => DCP` does
not follow.

## The correct reductions

```text
inversion of f  =>  P
    given d, |g_d> is explicit: prepare the Fourier state.

P + DCP  =>  inversion of f
    given X, P produces |g_d>, DCP returns d, so X -> d.
    If f is one-way, P and DCP cannot both be efficient.
```

`DCP => P` is false: the oracle's input is the state; it does not prepare the state from
`X`. `P => DCP` is false: `P` outputs a state, not `d`.

## The oracle is not well-defined

The specification "on input `|g_d>`, return `d`; undefined otherwise" does not define a
quantum operation on the N-dimensional space. The set `{|g_d>}` is an orthonormal basis,
so the action on it can be extended in many ways, and the natural extensions have
different powers.

### Unitary extension

```text
O_U |g_d>|y> = |g_d>|y + d>
    = (QFT^dagger tensor I) CNOT (QFT tensor I)
```

`O_U` is a fixed **public** unitary, independent of the hidden `d`. It is the
Fourier-basis CNOT, not a solver. A machine with `O_U` has the public QFT and CNOT and
gains no information about `d`. The preparation question is unchanged: can a public-gate
machine prepare `|g_d>` from `X`? That is `P` itself.

### Measurement extension

```text
O_M measures the first register in the {|g_d>} basis and outputs d
    success probability on |psi> is |<g_d|psi>|^2
```

`O_M` is destructive. A machine with `O_M` can learn `d` only by preparing a state with
non-negligible overlap with `|g_d>`; preparing that state is `P`. The oracle's success
probability **is** the preparation fidelity. It does not create the overlap.

### A classical-description oracle

There is no classical description of a general quantum state to feed such an oracle.
This extension is not a quantum operation.

## What the separation becomes

The question "does `M^O` exist?" has different answers depending on the extension, so it
is ill-posed as stated. Once fixed:

```text
unitary O_U      O is public; the question is P itself
measurement O_M  the oracle's success is the preparation overlap; the question is P
```

In neither extension does DCP hardness settle P, and in neither does P settle DCP. The
classical-query bound below is the one separation that is independent of the preparation
problem. The full quantum-query separation is **equivalent to the hardness of P**, not a
consequence of DCP hardness.

## Classical-query separation

In the random-permutation oracle model, a machine with `q` classical queries to `f` and a
measurement oracle has a state supported on at most `q + 1` computational basis states.
Each has overlap `1/sqrt(N)` with `|g_d>`, so the oracle's success probability is at most
`(q + 1)^2 / N`. For `q = poly(log N)` this is negligible; constant success needs
`q = Omega(sqrt(N))`, or inversion of `f`.

This bound does not carry to quantum queries to `f`, which can create a superposition over
more values. That is why the full quantum-query separation is open.

## Finite check

`experiments/preparation_vs_dcp_check.py`, `N = 5, 7`, 20 random bijections each:

```text
N=5: norm err 1.11e-16, overlap err 2.78e-17, q=3 -> bound 0.600
N=7: norm err 3.33e-16, overlap err 2.78e-17, q=4 -> bound 0.571

control classes (fidelity to the target |g_d>)
  N=5 prep_uses_d   1.000  FAIL_SMUGGLE
  N=5 prep_uses_sin 1.000  FAIL_SMUGGLE
  N=5 prep_from_x   0.200  FAIL_CHANCE
  N=5 prep_even     0.500  FAIL_CHANCE
  N=5 fold_swap: public-only 0.200, d-using 1.000
  N=7 prep_uses_d   1.000  FAIL_SMUGGLE
  N=7 prep_uses_sin 1.000  FAIL_SMUGGLE
  N=7 prep_from_x   0.143  FAIL_CHANCE
  N=7 prep_even     0.500  FAIL_CHANCE
  N=7 fold_swap: public-only 0.143, d-using 1.000
PASS
```

The control classes follow the hardened gate at
`02_fold_audit/stage3/hardened_gate.py`: `FAIL_SMUGGLE` for a preparation that uses the
private `d` or the true sin, `FAIL_CHANCE` for the X-only and even-only preparations, and
a fold-swap control under which only the private preparation follows the target. The
metric is fidelity instead of AUC because the P model is odd-N and preparation is not a
classifier; the control semantics are the gate's.

The check is a finite demonstration of the duality, the overlap bound and the smuggle
classes, not a proof of a quantum-query separation.

## Disposition

```text
P => DCP                       false as stated; the old argument is vacuous
DCP => P                       false; the oracle does not prepare the state
inversion of f => P            true, explicit Fourier preparation
P + DCP => inversion of f      true, by composition
oracle as stated               ill-posed; unitary and measurement extensions differ
unitary extension              public gate; the question reduces to P
measurement extension          success probability is the preparation overlap
classical-query separation     proved, overlap bound
full quantum-query separation  equivalent to P hardness; open
public preparation             open, no construction
```

Case 3 is a preparation hardness, dual to DCP. It is **not** DCP-hard in the sense the
record claimed. DCP hardness does not rule out a public preparation; a public preparation
plus a DCP solver would invert the one-way bijection.
