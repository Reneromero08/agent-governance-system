# The order is not an eigenvalue: the exact catalytic read is blocked

- **Date:** 2026-12-01
- **Status:** the failure branch of the mission, with exact scope.
- **Basis:** E41, E42, E43, and the enumeration of E20.
- **Scope:** a mathematical instance. A physical instance whose `d` is a parameter is a
  different object.

---

## 1. The three horns

```text
E41  commuting read of the degeneracy
     U has eigenvalues e^(2 pi i s / r). a read that commutes with U sees s/r.
     I(s/r ; r) = 0.851 bits, CI [0.547, 1.509], MAP 0.625.
     it narrows r; it cannot determine r in one shot.

E42  the order as a gap, i.e. a clock of frequency 1/r
     resolving r from r+1 needs delta = 1/(r(r+1)), so m ~ r^4 shots.
     at r = 64: 17,305,600 shots, against 13 QPE qubits. slope 3.796 +- 0.028.
     poly(N), not poly(log N).

E43  the non-commuting QPE branch
     V|0>|1> = sum_x c_x |x>|psi_x>. measure x, apply V^dagger.
     <0,1|V^dagger|x,psi_x> = c_x, so the branch restores with fidelity p_x,
     at most 1/order. the exact read is consumptive.
```

## 2. The barrier

Let the carrier be a faithful representation of the cyclic group of order `r`, built
from public data.

```text
1  its eigenvalues are e^(2 pi i s / r). the order r is the DEGENERACY of the
   spectrum, not an eigenvalue.
2  a read that commutes with the carrier is a function of the eigenvalues, so it
   sees s/r. it is blind to the degeneracy (E41).
3  a clock whose frequency is 1/r turns the order into a gap. resolving the gap is
   a precision measurement: poly(N) shots (E42).
4  the exact poly(log N) read is the inverse QFT. it mixes the eigenspaces, does not
   commute, and its branch restores at most 1/r (E43).
```

Therefore no exact read at `poly(log N)` that commutes with the carrier exists for a
mathematical instance. The success criterion of the mission is blocked in this class.

## 3. Scope, stated exactly

```text
blocks          the success criterion: poly(log N) quadrature synthesis that
                survives the even-only perceptron control with a commuting read
does not prove  2^Omega(sqrt n). the gap read is poly(N), which is BETTER than the
                sieve. the mission's dichotomy is incomplete: there is a poly(N)
                middle, and E42 measures it.
does not prove  the failure bound. what it proves is that the catalytic exact read
                at poly(log N) is impossible in this class.
```

The `poly(N)` middle is the honest nuance. It is not the sieve, and it is not the
success criterion. It is the best exact commuting read the cyclic representation admits.

## 4. The one escape

An **S3 carrier**: a process whose order is an eigenvalue, not a degeneracy or a gap.
That requires either:

```text
S2  r written as a parameter                    REFUSED (the smuggle)
S3  a physical instance whose d is a parameter  admissible, and NOT RSA
```

For RSA, `d` is a mathematical parameter with no physical carrier (E17: `D = 0`). So the
escape is not available for a mathematical instance. A physical instance whose `d` is a
parameter is a different object: its `d` is measurable, so the wall is not the same wall.

## 5. What this means

```text
the orientation fold                     crossed (E27, E33)
the exact catalytic read for a math d    blocked (E41, E42, E43)
the poly(log N) exact read               exists, and is consumptive (E39, E43)
the poly(N) exact commuting read         exists (E42)
the sieve                                the exponential route (S6)
```

The catalytic mission and the class-5 mechanism are different objects. Class 5 reads
`d` exactly, at `poly(log N)`, by a measurement. It cannot restore the branch. The
catalytic tape restores, but it does not read `d`. The two cannot be the same carrier
for a mathematical instance.

That is the failure branch, and it is the result.
