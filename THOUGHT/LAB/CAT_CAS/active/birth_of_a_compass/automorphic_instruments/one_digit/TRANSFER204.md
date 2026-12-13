# Does one new height transfer, and what does a second one buy?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score204.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Freeze before generating any $204\le r<206$ states. Use the same
[admission and search rules](TRANSFER202.md) translated by two.
The new primary test is the [fixed 30-pair rule](HEIGHT202.md).
There is also a new two-weight test. State counts are unknown.

## Order and access

1. Generate the two projected matrix searches and the scalar
   search. Preserve all proposals, flags and the union of admitted
   states. Expect at least ten states with matrix coverage of the
   scalar search. Completeness is open.
2. Give the observer only shuffled labeled integer millionths on
   the eleven primes through 31, the model and the ceiling 206.
   Start at 8. No floor specific to the band, comparison waves,
   catalogue identities, reference values or extra readings.
   Use the previous .020 global and ±.01 projected local search
   with width 236. Retry once at .010 for rank, Hecke or edge
   alarms, keep both attempts and charge both. Abstain on persistent
   alarms. Count abstentions and reference faults as failures of
   universal claims. Compare errors on common outputs. Keep the
   original fits, tape restoration receipts and every placement.
3. Commit predictions for all methods before calculating new
   coefficient references or independent wave triples. Commit
   triple matches before isolating fourth roots or running direct
   integrations. No tuning on the new states.

## Primary measurement

Use the identical [six-parameter fit](predict53.py) at the
[fixed 30 heights](fixed202.py) for 37, 41, 43, 47, the parameter
and 53. Compare with the original 29, the interleaved 46 and
the shifted 46. Keep the 96 terms, rounded inputs, first-order
derivative, whitening, numerical floor and raw signed estimates.
The thirtieth pair is at $u=\log(2\pi\,47/r)+.060$, where $r$
is the anchor, with no candidate search. Predict on both grids

* Absolute errors at most .01, .0001, .0001, .001, .0001 and
  .001 respectively on every state with 30 pairs.
* Fewer than half pass .001 at 53 with the original 29 or the
  interleaved 46. All pass with the shifted 46. Fixed 30 beats
  interleaved 46 at least tenfold in MSE at 53.
* The fixed and retried-anchor waves each match every state by
  reciprocal unique nearest triples at .03 maximum norm, pass
  every independent fourth to .001, and keep all seven [gas
  ratios](GAS196.md) below relative error $10^{-5}$. Both
  wave readers use eleven inputs and only change $r$. Expect
  zero passes on all seven ratios with eleven Euler factors alone.

## Can the instrument anticipate confusion between 59 and 61?

On four known packets (0, 5, 11, 22 in 202–204) we inspected
designs without comparing either weight. A strong response can
be nearly proportional to the other column. Minimize the larger
of the two nominal variances after allowing all six earlier
parameters to adjust.

Use the same expansion point and 30 original pairs. Move 59 and
61 from the noise columns into the design. Add two distinct
pairs from $\log(2\pi\,53/r)+j/100$ for integers $-4\le j\le18$.
For each of 253 choices whiten with the remaining nuisance columns
and floor on those 32 rows. Project the two whitened columns
off the span of the first six. Form their Gram matrix
$G=\left(\begin{smallmatrix}a&c\\c&b\end{smallmatrix}\right)$
and $D=ab-c^2$. Store the scores before evaluating answers.
Use exact rational comparisons on the saved binary64 Gram entries,
exclude nonpositive determinants with a count, and break ties
lexicographically. Compare the following rules.

* **Worst variance** minimizes $\max(a,b)/D$.
* **Area** maximizes $D$.
* **Independent** maximizes $ab$, ignoring the overlap penalty.
* **Raw** maximizes the product of unwhitened column norms on
  the selected 32 rows.
* **Fixed** uses $(6,8)$ from the design pilot.

Plan on 53 pairs including the base 30, fit on 32, and separately
replay the fixed rule on just 32 pairs. Report the nominal scales,
selected sites and raw signed estimates. Predict on each grid
that worst variance gets both weights within .001 in at least
80% of states, and reduces the mean of the squared maximum
absolute error at least fourfold versus independent and raw.
Also predict it beats area and fixed on this loss. Report any
counterexamples. This is a modeled risk, with no assumed coverage
probability. Preserve failures of identifiability or rank.

## Independent checks

Use both [additional collocation grids](check53.py) at the two
catalogue parameters, retaining 53, 59 and 61. Require full rank,
relative residual at most $10^{-6}$, agreement through 47 within
$10^{-5}$ of the catalogue, and agreement across grids within
$10^{-6}$ at the three higher primes. Record all discrepancies.
Score separately, second grid primary. Keep the two 202–204
PARI/GP meshes through term 47, require root agreement to
$10^{-6}$, triple agreement below .001, ratio agreement to
$10^{-7}$ and audit the finite-wave counts. Score both meshes
with the second primary. These checks share model assumptions.

carrier: catalytic_tape
geometry: profiled response of two hidden prime weights to a pair of modular reflection measurements
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score204.py --check
hardware dependency: none
