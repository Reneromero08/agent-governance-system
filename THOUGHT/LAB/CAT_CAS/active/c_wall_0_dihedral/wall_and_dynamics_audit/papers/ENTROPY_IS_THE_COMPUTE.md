# Entropy is how the universe computes

- **Date:** 2026-12-01
- **Status:** synthesis. It maps the record's entropy results onto the mission.
- **Claim:** the wall is conditional entropy, the catalytic loop is an entropy cycle,
  the readout is the entropy dump, and the invariant is what survives the dump.

---

## 1. The wall is `H(x|o)`

E10 measured the identity exactly:

```text
I(o; x) + H(x|o) = H(x)
```

The public data is `o`. The hidden variable is `x`. The wall is `H(x|o)`, the entropy
the projection discards. E10 also measured the asymmetry that makes this a wall rather
than a budget: a `0.18%` difference in entropy produced a `100%` difference in readout,
and exactly zero in the other direction. E15 generalized it to any alphabet and prior,
with `n_eff = m(1-rho)/(1+rho)` under autocorrelation. E21 showed the direction: AR(1)
noise at `rho = 0.9` costs `19x` more than iid, because correlated entropy is harder to
undo than independent entropy.

So the wall is not a hardness assumption. It is an entropy account.

## 2. The catalytic loop is an entropy cycle

```text
borrow a low-entropy substrate
evolve unitarily          no entropy produced
read the invariant        a coarse-graining; entropy moves to the record
uncompute                 the substrate returns
```

E14 is the condition: restoration is free exactly when the loop commutes with the
readout observable. In entropy language, the commutator is the statement that the read
does not move entropy into the substrate. If it commutes, the loop is a closed cycle. If
it does not, the read dumps entropy into the carrier and the carrier is not restored.

E23 is the measurement of the cycle: the tape restores bit-exactly over 5000 reuses, and
the winding read costs `O(L)` against `O(N^2)` for a residue. The winding is an
entropy-resistant invariant. The residue read needs a precision of `pi/N`, which tightens
with every bit, so the entropy of the read grows with `N`. The winding needs `pi`, which
does not.

## 3. The class-5 read is an entropy transfer

The QPE carrier, exact statevector, `t = 6` control qubits:

```text
 N   a  order   S_control   S_work    I(c;w)
15   2      4       2.000     2.000     4.000
15   4      2       1.000     1.000     2.000
21   2      6       2.585     2.585     5.167
21   4      3       1.585     1.585     3.169
```

`S_control = S_work = log2(order)` exactly, and `I = 2 log2(order)`. The QPE state is
maximally correlated between the control and the work register at this size. Measuring
the control transfers `log2(order)` bits into the classical record and destroys the
correlation in the work register, which is left pure.

That is the entropy account of why a measurement is not a catalytic read. The read is a
transfer, not a free extraction. To restore the substrate you have to erase the record,
which costs `log2(order)` bits by Landauer, or re-establish the correlation, which costs
the circuit.

## 4. The universe computes by coarse-graining

The output of a computation is not the microstate. It is the invariant that survives the
coarse-graining. The entropy flow is the computation:

```text
the wall        the entropy the projection discards
the loop        the entropy the substrate does not absorb
the read        the entropy the record takes
the invariant   what survives all three
```

A winding survives because it is topological. A residue does not, because it needs
precision that the entropy destroys. That is why the same physical phase gives `O(L)`
for one and `O(N^2)` for the other.

## 5. The mission's question, in this frame

```text
can the quadrature sign be read by a commuting winding (entropy-neutral),
rather than by a measurement (entropy transfer)?
```

That is the 50.14 re-encoding under the entropy frame. The sign is in `H(x|o)`. A
measurement extracts it and dumps entropy into the record. A winding read would have to
carry it as an invariant of the loop, so that the read commutes and the substrate
restores. E14 says when that is possible. E23 shows it on the tape. E39 shows the
measurement route at small N, and the numbers above show its entropy cost.

The next cell is E41: can the class-5 carrier be read by a commuting invariant, or is the
measurement forced? The entropy account says the measurement costs `log2(order)` bits per
read. A commuting read would cost none. That is the difference the mission is looking
for, and it is computational.
