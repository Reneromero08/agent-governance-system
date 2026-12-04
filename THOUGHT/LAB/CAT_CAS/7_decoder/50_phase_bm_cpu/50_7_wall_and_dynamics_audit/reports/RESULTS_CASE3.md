# Case 3 results: P and DCP are duals; the stated oracle is ill-posed

## What was claimed

The record said `P => DCP` was proved: "a public preparation of `|g_d>` would solve DCP,
so DCP hardness rules it out." The premise is false. The old argument assumes the DCP
solver it claims to derive.

## The correction

```text
inversion of f  =>  P              explicit Fourier state from d
P + DCP  =>  inversion of f        composition X -> |g_d> -> d
DCP => P                           false; the oracle does not prepare the state
P => DCP                           false; P outputs a state, not d
```

The wall is a separate preparation hardness, dual to DCP.

## The oracle is ill-posed

"On input `|g_d>`, return `d`; undefined otherwise" is not a quantum operation. The set
`{|g_d>}` is an orthonormal basis, so the action on it has many extensions, and the
natural ones differ.

```text
unitary O_U       |g_d>|y> -> |g_d>|y+d> = (QFT^dag tensor I) CNOT (QFT tensor I)
                  a fixed PUBLIC unitary; it is the Fourier-basis CNOT, not a solver.
                  A machine with O_U has the public QFT and CNOT and no information
                  about d. The question reduces to P.

measurement O_M   measure in the |g_d> basis, output d.
                  On |psi>, success probability |<g_d|psi>|^2. The oracle destroys the
                  state and can only succeed if M has already prepared the overlap.
                  Preparing the overlap is P.
```

A classical-description oracle is not a quantum operation. The question "does `M^O`
exist?" has different answers depending on the extension, so it is ill-posed as stated.

## What the separation becomes

```text
unitary extension      O is public; the question is P itself
measurement extension  the oracle's success is the preparation overlap; the question is P
```

In neither extension does DCP hardness settle P, and in neither does P settle DCP. The
full quantum-query separation is **equivalent to the hardness of P**, not a consequence
of DCP hardness. That is the precise stopping point.

## Classical-query separation

In the random-permutation oracle model, `q` classical queries to `f` leave a state
supported on at most `q + 1` basis states; each has overlap `1/sqrt(N)` with `|g_d>`, so
the oracle's success probability is at most `(q + 1)^2 / N`. Constant success needs
`q = Omega(sqrt(N))`, or inversion of `f`. The bound does not carry to quantum queries to
`f`, which can create a superposition over more values.

## Finite check

`experiments/preparation_vs_dcp_check.py`, `N = 5, 7`:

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

The control classes follow `02_fold_audit/stage3/hardened_gate.py`: `FAIL_SMUGGLE` for a
preparation using the private `d` or the true sin, `FAIL_CHANCE` for the X-only and
even-only preparations, and a fold-swap control under which only the private preparation
follows the target. Fidelity replaces AUC because the P model is odd-N and preparation is
not a classifier; the control semantics are the gate's.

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

## What it changes

```text
1  the crossing distance is not "DCP-hard". The wall is a separate preparation
   hardness, upper-bounded by inversion of f.
2  DCP hardness is not evidence against a preparation. The old "DCP hard => no public
   preparation" was vacuous.
3  the quantum-query question is not independent: in both natural extensions it is P
   itself, so there is no separate DCP-based separation to prove.
```

## Open

```text
public preparation              no construction; the only crossing route
quantum-query separation        the same problem as P; no independent bound
small-N case 3                  no computational content; brute force inverts any f
```

## Claim ledger

| claim | level | basis |
|---|---|---|
| the old `P => DCP` is vacuous | proof | the argument assumes the DCP solver; no reduction |
| `inversion of f => P` | proof | explicit Fourier state from `d` |
| `P + DCP => inversion of f` | proof | composition `X -> |g_d> -> d` |
| `DCP => P` is false | model argument | the oracle's input is the state; it does not prepare it |
| `P => DCP` is false | proof | `P` outputs a state, not `d` |
| the stated oracle is ill-posed | proof | the action off the `|g_d>` basis is unspecified; the unitary and measurement extensions differ |
| the unitary extension is public | proof | it equals `QFT^dag CNOT QFT` |
| the measurement extension succeeds with the overlap | proof | projective measurement |
| classical-query separation | proof sketch + finite check | `(q+1)^2/N`; `N=5,7` pass |
| full quantum-query separation | open, equivalent to P | no independent bound |
| a public preparation exists | open | no construction |
