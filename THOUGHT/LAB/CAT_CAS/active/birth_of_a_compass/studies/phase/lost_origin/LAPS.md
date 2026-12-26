# How much signal survives an unknown origin?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset

## Integrating over the unseen clock

A shape is a binary lap up to rotations and reflections. Of 2,048
eleven-bit masks there are 126 shapes. The hidden masks have at most
eight high sites, leaving 119 shapes. For shape h let zₕ be its number
of masks, aₕ its weight, and wₕ = zₕ choose(11, 8−aₕ). Let N =
choose(22, 8). Write R for a shared word with a uniform blind origin
and I for independent words. Their latent joint probabilities are

```text
R(h,k) = (1[h=k] wₕ + 1[aₕ+aₖ=8] zₕ zₖ) / (2N)
I(h,k) = wₕ wₖ / N².
```

Half the blind starts land on A. Taking steps of two ticks gives
exactly the first lap up to rotation and reversal. Otherwise the
blind lap is B, independently placed conditional on complementary
weight. This holds separately at every fixed directed clock.
Erasing the origin leaves this information while discarding the
interleaving. A hidden origin that changes **during** a lap would
require a different law.

Let H and L be upper binomial tails at threshold t out of r with
single-read probabilities 30/67 and 2/67. Against true mask h, a
particular output mask of weight b and overlap j has probability

```text
H^j (1−H)^(aₕ−j) L^(b−j) (1−L)^(11−aₕ−b+j).
```

Summing over all masks of each output shape gives a row of E.
The joint tables after noise are Eᵀ R E and Eᵀ I E. Integer
arithmetic uses a common denominator 2N² 67^(22r). The separate
[audit](audit_origin.py) counts literal words and applies a sequence of
eleven binary channels to every output indicator. Its two tables agree
cell by cell with the overlap calculation at both tested settings.

## What rank measures

On functions of hidden shape, the conditional operator for R is
half the identity plus half a draw at complementary weight.

* There are 119 − 9 = 110 directions with zero mean within each
  weight. The complementary draw kills these and the operator halves them.
* On the nine weight means it averages a function with its reflection
  about four. The five symmetric directions survive, including the
  constant. The four antisymmetric directions vanish.
* Subtracting I removes the constant. Passing from conditional to
  joint probabilities is multiplication by positive row weights and
  preserves rank. Therefore the centered joint table has rank 114.

The full two-by-two site channel is invertible since H ≠ L. Its
elevenfold product and inverse commute with the dihedral action, so
they are invertible on functions constant on shape classes. Keeping
only the 119 possible hidden rows still gives full row rank. Left
and right multiplication by Eᵀ and E preserves the centered rank.
The same argument for arbitrary permutations gives rank four for
counts. [Direct elimination](audit.json) modulo 1,000,003 also finds
114 and four. Rank measures independent linear directions. It says
nothing about the size or the cost of detecting them.

## Sensor choice and error

The grid in [design.json](design.json) uses the population affinity
A = sum of square roots of joint-cell products under R and I.
At n independent laps it is Aⁿ. The optimal equal-prior forced
decision at this fixed length errs with probability at most Aⁿ/2,
by bounding each smaller probability by the geometric mean.
Summing rounded-down integer square roots after scaling by 2^192
and adding one per cell before outward rounding gives an enclosure
in units of 2^−96. The file records both endpoints and a decimal
estimate of the resulting bound. At 40 laps the bounds are about
0.00000904 for shapes and 0.01057 for counts. These describe a
**different** decision rule from the early stops in the panels.

The selected repetition count is at the grid edge. No optimum outside
the 78 candidates is implied. The first diagnostic encloses running
odds with integer intervals and falls back to full products at a
boundary. The audit recomputes every diagnostic stop with full
products. The follow-up uses full products throughout.

## A third law and two separate tests

Use R and I now for the observed joint tables. Under C permute the
second lap's marks uniformly. Write q(x) for the number of masks in
shape x divided by the number of masks of its weight. With observed
weights i,j the following identities hold.

```text
C(x,y) = R_counts(i,j) q(x) q(y)
I(x,y) = I_counts(i,j) q(x) q(y)
R/I    = (R/C) (C/I).
```

Indeed, conditional on the latent A weight, the blind count depends
only on the chosen component and its weight. Its sensor noise is
independent of the named noise. The named mask is uniform within its
observed weight at every latent A weight, so it remains uniform
conditional on both counts. The independent shuffle makes the blind
mask uniform within its weight. The [exact checks](transfer_origin.py)
verify these identities across all cells.

H is the product of R/C, which is evidence about arrangement conditional
on counts. K is the product of C/I, using counts alone. H has conditional
mean multiplier one under either I or C even given the two current
counts. K has mean multiplier one under I, and 1/K does under R and C.
Under R the mean multiplier of 1/H is one. Each of these nonnegative
processes starts at one. A first passage above or equal to 200 has
probability at most 1/200 under its corresponding null, using the
[disjoint prefix argument](METHOD.md). Under each possible truth a
wrong decision requires one of two such events.

| Truth | Events covering wrong decisions |
|---|---|
| R | 1/H ≥ 200 or 1/K ≥ 200 |
| C | H ≥ 200 or 1/K ≥ 200 |
| I | H ≥ 200 or K ≥ 200 |

Taking the union gives 1% without independence between the two tests.
This is a bound for the registered three laws. The H test alone has
a broader null whenever the two shapes remain conditionally independent
and distributed as q at their counts given the past.

## The object passed to the next observer

For an unseen word let p be the blind marginal vector, v the forecast
given the named count under R, and u that given the named shape under R.
Under C, v is the correct forecast. Under I, p is correct. The
directions v−p and u−v are orthogonal on average, by conditioning on
the named count. In particular, one cannot check orthogonality on each
single shape separately. Different shapes can have different orbit sizes.

Use unhalved multiclass Brier loss, the sum of squared probability
errors against the one-hot outcome. With expected squared lengths
D = E‖v−p‖² and G = E‖u−v‖², a forecast mixing R,C,I with respective
weights r,c,i has improvement over the marginal

```text
(2(r+c) s − (r+c)²) D + (2r t − r²) G
```

where s is one for R or C, zero otherwise, and t is one only for R.
For instance, using R on C gains D but loses G. The calculation in
[transfer.json](transfer.json) encloses each distance by rounding each
row down to units of 10^−20 with one unit of slack per row. The
follow-up averages this formula over the actual decisions and
quantized equal-prior mixtures. A forecast is scored on the exact
population of new words with a named lap already supplied. Reported
fees count diagnostic readings only. No conversion between money and
squared loss is assumed.

## Next step

carrier: catalytic_tape
geometry: cyclic words and their classes under rotations and reflections
tape-native loop: borrow, shift by pi, extract paid readings, reverse and verify
repro: python3 -B run_origin.py check
hardware dependency: none
