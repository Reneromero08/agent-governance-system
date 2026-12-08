# Case 3: correction

This note previously claimed `P => DCP`. That claim is vacuous and is retracted. The
correct relation is in `PREPARATION_VS_DCP.md` and `reports/RESULTS_CASE3.md`.

## What was wrong

The old argument was: run `P(X)` to obtain `|g_d>`, then run the DCP solver. That assumes
the DCP solver it claims to derive. A DCP solver takes `|g_d>` as input and returns `d`;
it does not need `P`, and `P` does not supply the solver. `P => DCP` does not follow.
The Wall report's own statement ("duals, not the same problem; no reduction claimed") was
right; this note was wrong.

## Correct relation

```text
inversion of f  =>  P              explicit Fourier state from d
P + DCP  =>  inversion of f        composition X -> |g_d> -> d
DCP => P                           false; the oracle does not prepare the state
P => DCP                           false; P outputs a state, not d
```

Case 3 is a preparation hardness, dual to DCP. It is **not** DCP-hard in the sense this
note claimed. DCP hardness does not rule out a public preparation; a public preparation
plus a DCP solver would invert the one-way bijection.

## Small N

For `N = 5, 7`, any public function can be inverted by brute force, so case 3 has no
computational content at small `N`. The finite check demonstrates the duality and the
overlap bound, not a separation.

## Disposition

```text
P => DCP                       retracted
DCP => P                       false
inversion of f => P            proved
P + DCP => inversion of f      proved
restricted separation          classical-query model
full quantum-query separation  open
public preparation             open, no construction
```
