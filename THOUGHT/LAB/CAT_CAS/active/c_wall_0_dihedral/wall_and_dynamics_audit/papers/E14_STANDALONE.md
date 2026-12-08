# E14 standalone: restoration is free iff the loop commutes with the readout

- **Date:** 2026-12-01
- **Status:** statement, proof sketch, evidence, exclusions. Drawn from
  `experiments/E14_catalytic_condition.py` (31 checks).
- **Why standalone:** it is the most generalisable object in the corpus. It does not
  mention a fold, a grating, a grid, or a period. It is a statement about units and
  observables, and every catalytic claim in the record rests on it.

---

## 1. Statement

Let `U` be a unitary on `C x L`, where `C` is a finite-dimensional carrier and `L` is a
finite-dimensional loop. Let `O_C` be the observable the loop reads. Then

```text
the carrier is restored for every loop state
        <=>        [ U , O_C (x) I_L ] = 0
```

with restoration meaning `Tr_L [ U (rho_C (x) rho_L) U^dag ] = rho_C` for all `rho_L`.

Read plainly: **a catalytic read is free exactly when the loop is diagonal in the
carrier's readout basis.** Everything else either fails to extract or damages the carrier.

## 2. Why it matters

Every claim of the form "the substrate is borrowed, used, and returned exactly" needs this
condition. Without it, "restoration" is an assumption; with it, restoration is a property
of the gate that can be checked by commutation. It converts a physical statement about
borrowing into an algebraic one about a commutator.

It also supplies the negative half: a loop that does not commute is not merely
inelegant, it is **disturbing**, and the disturbance is measurable as the distance between
the carrier before and after.

## 3. Proof sketch

Write `O_C = sum_k lambda_k P_k` with orthogonal projectors.

**(<=)** If `[U, O_C] = 0`, then `U` is block diagonal in the `P_k` basis: it maps each
`P_k` sector to itself. The carrier's populations in that basis are therefore unchanged
for any loop state, and since the sectors are orthogonal the reduced carrier state is
unchanged. Restoration holds for every `rho_L`.

**(=>)** If `[U, O_C] != 0`, then `U` has a nonzero block between two distinct sectors
`P_j`, `P_k` with `lambda_j != lambda_k`. Choose `rho_C` with support on both and a pure
`rho_L`. The off-diagonal block transfers amplitude between sectors in a way that depends
on the loop state, so the reduced carrier differs from `rho_C`. Restoration fails for at
least one loop state, which is all the biconditional needs.

The quantifier is the whole content: commutation buys restoration **for every** loop
state; non-commutation costs it **for some**.

## 4. Evidence

The gate family used:

```text
H(alpha, theta) = (cos(alpha) Z_C + sin(alpha) X_C) (x) X_L
U = cos(theta) I - i sin(theta) H          because H^2 = I, exactly
```

`alpha = 0` is diagonal in the carrier's readout basis; `alpha = pi/2` is fully
off-diagonal. Sweeping `alpha` at `theta = pi/4`, carrier `eps = 0.20`:

```text
  alpha  commutes  disturbance   I(o; L)   extract / capacity
  0.000      True    0.000e+00   0.029049        1.000000
  0.100     False    9.983e-03   0.028758        0.989966
  0.250     False    2.474e-02   0.027260        0.938399
  0.500     False    4.794e-02   0.022337        0.768945
  0.750     False    6.816e-02   0.015503        0.533680
  1.000     False    8.415e-02   0.008440        0.290529
  1.571     False    1.000e-01   0.000000        0.000000
```

Three things to read off:

```text
the diagonal gate extracts 100 per cent of capacity at ZERO disturbance
every off-diagonal gate pays in disturbance and extracts less
the fully off-diagonal gate destroys the carrier to learn nothing
```

And the ceiling, over **1681 gate configurations** sampling `alpha` and `theta`:

```text
max I(o; L)                 0.029049 bits
capacity I(o; Z_C)          0.029049 bits
equality.
```

So no loop beats the carrier. That is the anti-amplification result, **derived** here
rather than observed.

## 5. Exclusions

Stated because the theorem is narrow and its reputation is not.

```text
unitary only            a measurement-based loop is not covered. it restores only if
                        the measurement is in the readout basis, which is the same
                        condition stated probabilistically
finite-dimensional      a continuous carrier needs the differential version; the
                        commutator statement survives, the trace-distance evidence
                        does not transfer unchanged
"free" means zero       it does not say the loop is cheap, fast, or low-energy. only
  disturbance           that the carrier returns exactly
one read at a time      a sequence needs each step to commute with its own readout;
                        composition is not automatic
no existence claim      it does not establish that a carrier with eps > 0 exists.
                        that is preparation, and E10 and E17 put it on the far side
                        of the wall
```

The last exclusion is the important one. E14 says what a free read **is**. It says nothing
about whether there is anything worth reading. A perfectly restoring loop on a carrier
with `eps = 0` reads zero forever, exactly.

## 6. Where it applies

```text
E10  the budget assumes exact restoration       E14 supplies the condition
E11  restoration composes over k channels       each channel diagonal in its own basis
E19  the bridge requires an equivariant link    the link must commute with the fold
E23  the tape restores as it goes               closure is the commuting case
E34  the mains read is free                     diagonal in the phase basis
```

In every case the question "is this restoration real or assumed" reduces to a commutator,
and the commutator is checkable before the experiment is built.
