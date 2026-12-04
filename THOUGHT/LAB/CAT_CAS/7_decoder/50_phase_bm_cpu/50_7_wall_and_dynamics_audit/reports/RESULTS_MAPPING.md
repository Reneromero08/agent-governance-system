# Mapping results: preparation, readout, dynamics, thermal time

Batch 5. E5/E6 horizon control, the preparation trichotomy, the readout visibility boundary,
and the thermal-time grid. E7 (Gaussian arm at 40,000 sweeps) is still running.

---

## 1. Horizon control: the 5,000-sweep ladder was mixing time

E5 reran the 3-body instance with first-hit times recorded; E6 ran the 4-body point at
20,000 sweeps (the 40,000-sweep attempt was killed by a wall-clock limit and rewritten with
checkpoints; 20,000 is the recorded deviation).

```text
sweeps          5,000   10,000   20,000   30,000   37,500   40,000
n=126 3-body    0.090    0.175    0.375    --       --       0.620
n=252 3-body    0.005    0.015    0.050    --       --       0.155
n=128 4-body    0.010    0.015    0.025    0.055    0.095    -- (partial)
```

The corrected n=126 run reproduces the old `0.095` at 5,000 sweeps (`0.090`), so the
reconstruction is right. At a matched 40,000-sweep horizon the size ratio is about 4x, not
the 19x the 5,000-sweep table implied. The 4-body is horizon-limited too: it reaches `0.095`
at 37,500 sweeps (partial; the 40,000 run hit the wall-clock limit), against `0.620` for
3-body at 40,000. The arity ratio is 9.5x at 5,000, 15x at 20,000, and about 6.5x at a
matched ~40,000 horizon. The gap is real but is not a fixed 8x law.

Withdrawn: "8x per arity step" as a fixed law, "10x per doubling", "the advantage is a
small-instance phenomenon". The correct statement is about mixing time: the sign-flip
sampler solves the 3-body and 4-body instances given time, and arity and size lengthen the
time required. The arity ratio stays in the 6-15x range across budgets; the size ratio
shrinks from 19x at 5,000 to about 4x at 40,000.

## 1b. The update-rule claim survives the horizon control

E7 reran the Gaussian arm (3-body, `n=126`, clause energy, `T=0.2`) at 40,000 sweeps:

```text
horizon     solved      p
  5,000      0/200    0.000
 10,000      0/200    0.000
 20,000      1/200    0.005
 40,000      2/200    0.010    median first hit 28,611
```

The pre-registered artifact falsifier (`p >= 0.05`) did not fire; the rejection rule
(`p < 0.02`) did. Sign flips reach `0.620` at the same budget. **The update-rule effect is
qualitative at this arity and budget: 62x, not a small rate difference.**

E8 ran the same control at 4-body, `n=128`, 20,000 sweeps: `0/200`. Sign flips at
20,000 are `5/200 = 0.025`. **The Gaussian arm is at zero at both arities; the update-rule
effect is arity-independent at this budget.**

That is the contrast with the arity/size decay. The decay was a mixing-time artifact; the
update-rule effect is not.

---

## 2. The preparation hinge: a trichotomy, not a single wall

The Wall's preparation proposition splits by what the public data carries:

```text
case 1  public data is fold-even
        the prepared state is fold-even, every fold-odd observable has zero
        expectation, at every copy count. Information-theoretic. This is the Wall.

case 2  public data carries orientation and it is efficiently readable
        the orientation is classical; a test on the data distinguishes d from
        sigma(d). No quantum wall.

case 3  public data carries orientation but hides it computationally
        the dihedral coset family. The obstruction is computational, not
        information-theoretic. A preparation would invert the hiding function.
```

There is no fourth case: the data is either fold-even or not, and if not, the orientation is
either efficiently readable or not.

**Check:** `preparation_hinge_check.py` on `N = 5, 7, 9`, 20 random `R`-commuting unitaries
and random `R`-invariant distributions per `N`:

```text
N=5  invariance error 3.8e-16  max |<A>| 8.3e-17  generic |<A>| 0.447
N=7  invariance error 4.6e-16  max |<A>| 1.0e-16  generic |<A>| 0.382
N=9  invariance error 3.7e-16  max |<A>| 7.0e-17  generic |<A>| 0.303
PASS
```

Two errors in the check were caught and fixed before it passed: the distribution was
symmetrized with index reversal instead of `m -> N-m`, and the observable paired `0` with
`1` instead of `k` with `N-k`, so it was not fold-odd.

**What it changes:** the report's language "no instrument, algorithm, simulation or
sensitivity improvement escapes it" is correct for case 1. It does not apply to case 3,
where the orientation is present in the data and the obstruction is computational. Shor is
case 1: `r = ord_N(a)` is orientation-free. No reduction from DCP is claimed.

---

## 3. The readout boundary: a continuum, not three points

The trichotomy's three rows are boundary points. Adding visibility `eta` to the fixed
antisymmetric observable gives

```text
A_eta = eta A + (1-eta) B,  B fold-even, independent of the hypothesis
E[A_eta] = eta * 2s/N
Var(B) = Theta(1/N)  ->  m = Theta(N / (eta^2 s^2))
Var(B) = O(1)        ->  m = Theta(N^2 / (eta^2 s^2))  for small eta
```

Both are infinite at `eta = 0`, but they approach infinity differently. The access model
must specify how orientation sensitivity degrades, not just which observable is used.

**Check:** `readout_boundary_check.py`, `N=101`, `d=25`, `s=-0.999879`, `z=1.96`:

```text
eta     m matched      m unit     ratio
1.00    1.90e+02       1.90e+02    1.00
0.50    7.61e+02       9.99e+03   13.13
0.10    1.90e+04       7.94e+05   41.74
0.01    1.90e+06       9.60e+07   50.49
mixture at eta=0.5: empirical SE 9.81e-04, predicted 9.88e-04, OK
```

Adaptive strategies with the same fixed instrument do not move the row: the observations
are i.i.d. given `d`, and the bias-variance bound applies to the likelihood ratio. Joint
fold-even measurements are still case (iii).

---

## 4. Thermal time: the failure develops with beta*t, and it is not non-commutativity

T1b sweeps `n` in {6, 8, 10}, boundary `|A|` in {1, 2, 3, 4}, `beta` in {0.5, 1, 2}, `t=1`,
with the corrected modular Hamiltonian `K = -ln rho_A`.

**Sign correction.** The first T1/T1b/T1c used `+ln rho_A`, which compares the *inverse*
physical flow. The full-system control exposed it: the old code gave `D = 1.41` where `D`
must be zero. With `K = -ln rho_A`, the full-system case gives `0.0000`, and the boundary
values below replace the earlier table.

```text
n   |A|   min D   max D   mean D
6    1    0.361   0.969   0.763
6    2    0.595   1.322   0.947
6    3    0.610   1.301   0.960
6    4    0.606   1.300   0.976
8    1    0.639   1.258   0.955
8    2    0.460   1.319   0.903
8    3    0.585   1.282   0.965
8    4    0.610   1.307   0.981
10   1    0.441   1.099   0.752
10   2    0.664   1.269   0.965
10   3    0.585   1.312   0.949
10   4    0.631   1.328   0.984
```

14 of 36 cells exceed 1.0; the maximum is 1.33. The discrepancy grows with `beta*t`. At
`n=8`, `A=3`:

```text
beta  D(t=0.1)  D(t=0.5)  D(t=1.0)  D(t=2.0)
0.5     0.062     0.305     0.576     0.927
1.0     0.127     0.592     0.959     1.258
2.0     0.279     1.060     1.305     1.381
5.0     0.851     1.393     1.376     1.320
```

At `t=0.1` the discrepancy is small; it develops with time and `beta` and saturates near
`1.3-1.4`. T1c: `h=1` gives `1.00`, `h=0` gives `1.12`, so the failure is not due to
non-commutativity -- it is the reduction. The full-system boundary gives `D=0`.

Conclusion: boundary thermal time fails for this family, but the divergence is not
immediate. It is a statement about the flow at finite `t` and `beta`, not a pointwise
mismatch as `t -> 0`. No general claim beyond the TFIM is made.

---

## 5. Still open

```text
E7  done: Gaussian arm 0.010 at 40,000 against 0.620 for sign flips.
E8  done: Gaussian arm 0/200 at 4-body, 20,000 sweeps, against 0.025 for sign
    flips. The update-rule effect is arity-independent at this budget.
E6  4-body at 40,000 sweeps. The 20,000-sweep point is 0.025 and still rising.
    Running, checkpointed.
DCP no proof of hardness; no public construction of |g_d>; no reduction.
hardware the VRM scope measurement is unrun.
```
