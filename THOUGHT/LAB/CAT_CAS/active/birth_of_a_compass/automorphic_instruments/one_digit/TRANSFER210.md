# Can eleven prime readings choose one gas measurement before the answer is known?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B judge210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Register before generating $210\le r<212$. This transfers two
retrospective findings on [208–210](BAND208.md) to unseen states.
A third test asks if a single reading chosen for this packet
can separate a wave from four rival products. Each test resolves
values on a finite panel in the odd level-one Maass sector of
[the model](https://arxiv.org/html/2502.02661v2).

## Commitments and order

Use the [previous numerical protocol](TRANSFER208.md). Shift
only the band and search ceiling by two, with the same relative
window and search grid. Retain both projected catalogues, the
scalar cross-check, every admission and all faults. Require ten
or more states, coverage of scalar admissions and no flags. The
reader gets eleven shuffled-packet coefficients through 31 in
integer millionths, the ceiling and the model. It starts at 8.

Before making any comparison grids, independent wave triples
or integrals, commit the wave, prime and site forecasts. Keep
the four-reading fit fixed before using the 52nd reflection
pair. Compute the signed correction before any comparisons.
Commit matches from only the first three zeros before opening
fourth zeros. Use both previous independent GP integration
meshes and a separate uncached reverse replay. Preserve the
first pass in a new per-state journal. Missing, unresolved or
invalid inputs cannot earn a success where needed. A later
refinement must retain the original verdict.

## Forecasts

1. Predict every packet matches reciprocally at .03, passes the
   fourth zero within .001 and predicts all seven gas ratios at
   relative error strictly below $10^{-5}$ on both meshes. Keep
   the count audit and all earlier weight checks through 97,
   including the original 32-pair fit at 59 and 61. Record the
   full intersection with .03 at 97. Also grade the 38-pair
   estimates of 59 and 61 separately, expecting both within .001
   on every state. Predict the original error model at 89 is
   rejected blindly on at least 80% and all paired estimates
   of 97 pass .03.
2. Use the same [four readings](FOUR208.md) at 48–51 reflection
   pairs, then the 52nd pair. Keep the 77 noise coordinates,
   [signed subtraction and weighted median](FEEDBACK208.md).
   Predict that 107 carries over half the absolute residual
   gain on each packet, the two corrections coincide, and the
   corrected 103 passes .03 on every state against all three
   references. Expect its mean squared error to fall by at
   least 90% on each reference and reversing the sign to make
   it worse. Record the direct 107 error at .10 and sign.
   No input at 107 is purchased. Reference disagreement above
   $10^{-6}$ fails the reference check. Retain the old early
   and late fits and resolution tests.
3. Keep [the two probes](PROBES208.md) $t=50,100$ as a fixed
   test. For each state and **each** of the four prefixes
   ending at 31, 97, 103 and 107, predict one or both exclude
   the entire expanded box by the original [integer interval
   test](GAP208.md). Use identical padding and product
   definitions, including the uncorrected late solution in
   the point products. The two probes need not use the same
   winning site across prefixes. No site substitution or
   subdivision earns credit for this prediction.

## One measurement, chosen from the packet

Let $W_j$ be the seven wave predictions, all normalized at
$5/2$. Let $P_{kj}$ be the point products just defined.
Compute using the supplied and inferred weights only,

$$d_{jk}=|P_{kj}/W_j-1|^2,\qquad
j_*=\arg\max_j\min_k d_{jk}.$$

Use the exact rational squared distances of the stored binary
numbers. Ties favor the earlier site in the [original order](gas196.py).
Lock one choice per packet. The product length is hidden at
selection. A win requires this **same site** to exclude all four
expanded boxes at the strict $10^{-5}$ tolerance using the
independent targets. Predict wins on at least 90% of states
and strictly more than the best single fixed site, even if the
latter is chosen after seeing this panel. Also compare against
the best site for the 28-factor point product alone and the
rule restricted to choosing between 50 and 100. Report the
per-prefix counts and the best possible per-state single-site
coverage with hindsight. For any miss distinguish a poor
choice from lack of any certified choice, and a genuine joint
fit from overlap of numerical enclosures.

The observer must compute all seven forecasts internally.
One observation means one independent normalized ratio, with
the common normalization supplied. Computing all seven
reference answers for evaluation saves no integration work
here. The test concerns information required for a decision.

For each site compare the predicted minimum squared separation
with the minimum of the four certified squared lower bounds.
If their maximum absolute discrepancy is $e$, selecting by
predicted minima loses at most $2e$ against the best certified
minimum. Report how often the margin survives this comparison.
This last audit uses the references. It cannot be used to
choose the site.

carrier: catalytic_tape
geometry: blind selection of a ratio against four possible lengths and correction of a hidden weight
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: python3 -B judge210.py --check
hardware dependency: none
