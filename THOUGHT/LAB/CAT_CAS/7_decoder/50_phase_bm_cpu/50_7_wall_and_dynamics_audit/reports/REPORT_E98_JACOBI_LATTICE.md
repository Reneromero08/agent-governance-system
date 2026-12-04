# E98 - the Jacobi-symbol lattice / character ambiguity

**Prereg:** `goals/PREREG_E98_JACOBI_LATTICE.md`
**Code:** `experiments/E98_jacobi_lattice.py`
**Run:** `experiments/E98_run.txt`
**Data:** `experiments/E98_jacobi_lattice.json`

**Frame:** readout, OFF-FRAME. It tests the Jacobi-symbol lattice formulation explicitly;
it is a wall measurement.

---

## 1. The object

```text
N = p q.  chi_N(a) = (a/N) is public; chi_p(a)=(a/p), chi_q(a)=(a/q) are hidden.
The data gives chi_N(a) = chi_p(a) chi_q(a) for every base a.
The four character pairs (1,chi_N), (chi_N,1), (chi_p,chi_q), (chi_q,chi_p) all
satisfy x(a) y(a) = chi_N(a).
```

## 2. The run

```text
N=15 p=3  q=5  31 bases: four pairs product=True, norm2=62, LLL norms [62,62,62,62]
N=21 p=3  q=7  33 bases: four pairs product=True, norm2=66, LLL norms [66,66,66,66]
N=33 p=3  q=11 35 bases: four pairs product=True, norm2=70, LLL norms [70,70,70,70]
N=35 p=5  q=7  40 bases: four pairs product=True, norm2=80, LLL norms [80,80,80,80]
N=65 p=5  q=13 43 bases: four pairs product=True, norm2=86, LLL norms [86,86,86,86]
N=77 p=7  q=11 45 bases: four pairs product=True, norm2=90, LLL norms [90,90,90,90]
N=91 p=7  q=13 46 bases: four pairs product=True, norm2=92, LLL norms [92,92,92,92]
```

Checks 6/6: `chi_p chi_q = chi_N`; all four pairs satisfy the product; all four have
the same norm; the four are distinct; the LLL basis preserves the four-solution rank;
the conductors are `{1,N,p,q}`.

## 3. What it establishes

```text
1  the Jacobi symbols fix only the product character chi_N; the split into chi_p and
   chi_q is not determined.
2  the four character pairs are equally consistent and have equal norm; no shortest-
   vector/lattice rule selects the true pair.
3  the four pairs differ in conductor: 1, N, p, q. Selecting the p or q conductor is
   equivalent to factoring N.
4  the Jacobi-symbol lattice cannot factor N in poly(log N) time. It has a fourfold
   ambiguity, and resolving it is the factorization.
```

No break. The Jacobi-symbol data is invariant under the character split; the lattice
has no factor to find.
