# What can the exact laws tell us about a hidden rhythm?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_hidden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a clock and translate an action from ordered observations alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite periodic emissions on privately relabeled three-action cubes

**In this family two times suffice for the clock length and the
translation. Three are necessary and sufficient in the worst case
for the repeating pattern up to a change of origin.** Here an order
means access to all joint distributions through that many times, at
all delays. Three noisy readings alone cannot do this.

The [protocol](PROTOCOL.md) called for an exhaustive check at 11
and 22. The proof for all three sizes, the independent gap census
and the choice of an example with opposite forecasts came after
the original results. They do not alter the learning comparison.

## From observations to the period and the map

Write p for the primitive period, x for the binary word, k for the
number of ones, and h for a uniformly random starting position. At
time t use mode x[h+t] with indices taken modulo p. With a fixed
map the observations are independent conditional on h. Each is
an ordered pair X = (u,v). The first symbol is uniform on 12 and
the other is drawn from the 11 possible partners.

In the high mode the joint probability vector is H/(12 × 67) with
48 entries of 15 and 84 entries of 1. In the low mode L the same
two sets get 1 and 9. A uniform origin gives each ordered pair
probability 1/132 since k/p = 4/11. Replacing the position with a
fresh independent uniform draw on every tick thus makes the entire
record have probability 132 to the power −n for any fixed map.
In the repeating case only the single-time marginal has this property.

Let C(S) count origins h where every position h+s for s in S is
high. At delay d > 0, put c = C({0,d}). There are c high/high
starts, k−c in each mixed direction and p−2k+c low/low. Direct dot
products give H·H = 10884, H·L = 1476 and L·L = 6852. Thus

```text
P(X[0] = X[d]) =
  (10884 k + 6852 (p−k) − 14784 (k−c)) / (p (12 × 67)²).
```

The peak needs c = k. The shifted high set is the same size as
the original, so this happens exactly when the shift preserves
the whole word. The first positive maximizing delay is p. This
uses two independent emissions even when the positions coincide.

At delay p condition on the first symbols both being u. The
probability of seeing v both times is 907/(11 × 67²) for a neighbor
and 571/(11 × 67²) for a disjoint partner. Thus the two-time laws
give the complete adjacency table. With the known star and two
trusted matches the 151,200 allowed maps have distinct tables.
[The geometry test](test_hidden.py) recomputes this fact. Unanchored
dictionaries could still differ by cube symmetries.

## All delays at a given order

Conditional on the first symbols, each particular reply probability
is affine in the high bit. Expanding any product of those factors
and averaging over origins shows that all laws through order r are
fixed by the counts C(S) for sets of at most r residues. Repeated
residues reduce because a bit to a positive power equals itself.

Conversely, symbols 0 and 1 are adjacent under every allowed map.
Condition on all first symbols being 0. Then the probability of all
partners being 1 at offsets in S is

```text
sum over T contained in S of 14^|T| C(T) / (p × 67^|S|).
```

The empty count is p. Subtract the known lower-order contributions
and divide by the nonzero leading coefficient to recover each new
count. These are equivalences between exact laws and counts, without
any inference from empirical estimates.

At order two reflection always survives. Replacing x[t] by x[−t]
replaces each d by −d and counts the same unordered pairs in the
other direction. At length 22 there are also 2,560 ambiguous pairs
of distinct rotation classes unrelated by reflection.

## The same history can call for opposite predictions

Here are two 22-position examples with their high positions numbered
from zero. They have equal pair counts at every delay.

```text
A    0  1  2  4  6  7  9 10
B    0  3  5  6  7  8  9 13

lag   1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21
both  4  4  4  3  3  3  2  2  2  1  0  1  2  2  2  3  3  3  4  4  4
```

Suppose the first symbols at three consecutive times are 0, and
the first two partners are 1. For both rhythms that history has
the same conditional probability 1030/(22 × 67²). Consecutive
triples of highs occur at just one start in A and three in B.
The all-1 reply numerator is therefore

```text
22 + 14 × 24 + 14² × 12 + 14³ × C({0,1,2}).
```

The chance of another 1 is **5454/69010 = 7.90%** for A and
**10942/69010 = 15.86%** for B. At a price of 1/11 for a unit payoff
on partner 1, the optimal risk-neutral choices are opposite. Any
rule given only the common pair statistics and this same history
must output the same choice in both cases. This illustrative decision
is separate from the buy/wait game.

## Why order three suffices, including length 33

This is a written argument for primitive binary cycles of length
p = 11m with m in {1,2,3} and exactly 4m highs. All arithmetic below
is applied to **integer counts** already recovered from the laws.
There is no division of the observation probabilities modulo seven.

**Build a field with the needed roots.** Over the field of integers
modulo 7 consider f(T) = 1 + T + ... + T¹⁰. Take any irreducible
factor g and work modulo g, a field since every nonzero residue
has an inverse by the polynomial Euclidean algorithm. The residue
α of T has α¹¹ = 1 and α ≠ 1 since f(1) ≠ 0. Raising to the seventh
power preserves sums and products by the binomial expansion and fixes
the coefficients of g. Thus if α is a root, so are its powers with
exponents 7^j. The first ten exponents modulo 11 are
1, 7, 5, 2, 3, 10, 4, 6, 9, 8. All ten roots are distinct, forcing
degree at least ten. Hence f itself is irreducible. In the field
modulo f, a polynomial of degree at most ten vanishes at α exactly
when its eleven coefficients are constant.

Choose b = 1, 6 or 2 for m = 1, 2 or 3, respectively. Its order
is m. The product ω = α b has order p since the orders 11 and m
are coprime. Define the finite transform

```text
X(r) = sum over t modulo p of x[t] ω^(rt).
```

**Nonvanishing away from multiples of eleven.** Arrange times as
eleven rows indexed by t modulo 11, each with m columns indexed by
t modulo m. Every cell occurs once. When 11 does not divide r,
multiplication by r permutes the row exponents of α. The eleven
coefficients in X(r) are the row sums with column weights
1, b^r, ..., (b^r)^(m−1). If X(r) vanished they would all be equal.

* When b^r = 1 these are ordinary counts between zero and three.
  Equal counts would make the total 4m divisible by 11.
* For m = 2 the other weights are 1 and −1. A nonzero sum uniquely
  names a binary row. Zero allows only 00 or 11.
* For m = 3 the other weights are 1, 2, 4 in some order. The
  subset sums are 0 through 7, so only 000 and 111 can collide
  modulo 7, both at zero.

In the latter two cases equal nonzero coefficients would make
every row identical, giving period m. Equal zero coefficients
would make every row constant, giving period 11. Both contradict
primitivity. Thus all frequencies outside the multiples of 11 are
nonzero. Call these frequencies good.

**The ratios must describe a shift.** Suppose x and y have the
same counts through order three. Summing C({0,d}) against ω^(rd)
and C({0,d,e}) against ω^(id+je), respectively, gives

```text
X(r) X(−r)           = Y(r) Y(−r)
X(i) X(j) X(−i−j)    = Y(i) Y(j) Y(−i−j).
```

For example, expand the second sum over starts t and change
variables to t, t+d, t+e. It factors into three independent sums.
All lags including repeated or zero lags are available from the
lower orders.

For good r write λ(r) = Y(r)/X(r). The first identity gives
λ(r)λ(−r) = 1. The second gives λ(i+j) = λ(i)λ(j) whenever all
three indices are good. Induct over good indices from 1 to p−1.
Use the previous index and add 1, skipping a multiple of 11 by
adding 2 from the index before it. This gives λ(r) = λ(1)^r.
The pair at p−1 and 1 then implies λ(1)^p = 1. The p distinct
powers of ω exhaust the roots of this degree-p equation, so
λ(1) = ω^s for a shift s.

For a missing index r divisible by 11 take i = r−1 modulo p and
j = 1. Both are good. Cancel their nonzero factors in the triple
identity to get Y(−r) = ω^(−sr) X(−r), even if X(−r) vanishes.
This completes the relation at every frequency. The word x[t−s]
has exactly this transform. Its difference from y has a polynomial
of degree below p vanishing at p distinct field elements, so every
coefficient vanishes. Binary coefficients that agree modulo 7
agree as bits. Thus y is a rotation of x.

**Necessity.** The [census](moments.json) supplies examples at
11 and 22. At 33 take high positions 0 through 10 and 12, and
reflect them about 6. These words are primitive since the only
possible shorter period is 11 and neither is 11-periodic. Pair
counts agree while offsets 0, 1, 3 have nine and eight all-high
starts. No rotation can change those counts. The [arithmetic
checks](algebra.json) include this witness. There are
(354,817,320 − 330)/33 = 10,752,030 primitive rotation classes at
length 33. This case follows by proof, without enumerating them.

## Verification boundary

[Lean](Hidden.lean) checks sensor identities, the strict peak
inequality, recovery of the leading term, the concrete nonmirror
witness including odds and the inability of one deterministic
pair-based rule to give opposite answers. It also checks the
exponent orbit, binary coefficient tables and abstract propagation
and closure of multiplicative ratios. [FormalGen](proofs.json)
independently invokes Lean on the locked source. The polynomial
and transform arguments connecting the lemmas remain written
mathematics. Python enumerates the two shorter sizes twice, first
by rotated bit sets, then by gaps between successive highs.

## Next step

Test whether the reader can retain the useful phase information
when the number of hidden ticks between paid readings is uncertain.

carrier: catalytic_tape
geometry: an unknown cyclic binary word and a family of 151200 incidence maps
tape-native loop: borrow, disturb by pi shifts, extract paid pairs, undo and verify
repro: python3 -B run_hidden.py check
hardware dependency: none
