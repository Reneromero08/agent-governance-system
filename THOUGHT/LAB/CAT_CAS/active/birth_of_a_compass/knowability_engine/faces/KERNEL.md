# E23 · The missing contrast, before grading

Research-Gate: diagnostic theory following a failed bank calibration. Frozen primes, blind rule and pass conditions unchanged.

[Protocol](PLAN.md) · [Integer ranks](structure.json) · [Reconstruction](structure.py)

The public calibration bound on panel B vanished. This is a diagnosis after seeing the calibration failure and before scoring against the packet truth. It makes a stronger prediction than a numerical condition estimate.

## Strip off the phases

For each field with an odd cyclic class group of order $h=2n+1$, write $C_{jk}=\cos(2\pi jk/h)$ for $1\le j,k\le n$. The normalized response of a split prime in folded class $j>0$ is row $j$ of $C$. A principal prime gives ones and an inert prime gives zeros. The constant row also gives ones. These statements use the [class model](../menu/LAW.md) checked on the calibration.

Summing the nontrivial roots of unity gives $C\mathbf1=-\mathbf1/2$. The cosine product formula gives $C^2=hI/4-J/2$ where $J$ is the all-ones matrix. Consequently $C^{-1}=4(C-J)/h$. For the whole bank let $F$ be the block diagonal of these invertible matrices. The response factors as $AF$, with each block of each integer row of $A$ equal to a zero row, a coordinate row, or the row of all $-2$. The normalization row is all $-2$. **The rank of a calibrated prime bank is exactly the rank of an integer incidence matrix.** The actual phases still matter to conditioning.

## Prediction with no change to the reader

Both A banks and the left B bank have full column rank. The right B bank has rank 146 out of 147. Its sole kernel in the integer coordinates is the difference of classes 9 and 34 in the field of discriminant $-3119$. There are no right-bank primes in either class. Both columns agree on the normalization row. A missing class by itself can be harmless, as the A left bank shows.

Map that difference back through $F^{-1}$. The nonzero block of the lost direction is proportional to

$$z_k=\cos(2\pi\,9k/69)-\cos(2\pi\,34k/69),\qquad 1\le k\le34.$$

None of its 34 entries vanishes. Equality requires $69$ to divide $25k$ or $43k$, impossible in this range since both factors are coprime to 69. Its entries sum to zero. Splitting the direction into normalized positive and negative parts gives **two disjoint positive mixtures with identical right-bank replies**, even with perfect readings.

Because the left bank is injective, the exact augmented moment matrix on a support of size $k$ has rank $k$ except when the support contains all 34 modes of this one field. Then it has rank $k-1$. This is about the continuous clean matrix. The blind observer still has only the frozen scalar gap and cannot infer which supports avoid that direction.

A diagnostic for a later, separate study follows. In that field, a prime from class 17 or 30 doubles into folded class 34 or 9. A prime-square coefficient contains this doubled phase plus a field-dependent constant. Such a row should see the missing contrast because the constant cancels on $z$. This suggests a new test of which channel to ask for, without changing the E23 release.
