# One well-placed pair recovered the weight at 53

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fixed202.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**One extra pair of reflection equations at the right height
resolved all 31 cases. Seventeen interleaved pairs resolved
seven.** Each pair evaluates a modular relation at reciprocal
heights, using the same eleven rounded prime weights. This
comparison tests where the observer spends computation.

## First a prediction on a withheld coefficient

The [first study](BAND202.md) left a small error at 47. Its
linearization suggested that the next unknown weight, 53,
dominates the effect of the missing primes on this estimate.
The earlier catalogue recorded only coefficients through 47.
The original collocation systems included higher modes internally.
This is a new target on known states.

[The protocol](TAIL202.md) was committed in `e2d744d4`.
[Predictions](t202_forecasts53.json) were frozen in `907c3e47`
before computing [two new reference grids](t202_reference53.json).
These used the saved spectral parameters, different collocation
points and 80 and 78 modes. Both fits had full column rank.
The largest discrepancy through 47 from the earlier catalogue
was below 6.17e-10. The two estimates at 53 differed by at most
8.91e-11. Shared inputs and truncation remain possible sources
of common error.

Let $s$ be the response of the original five-parameter estimate
of 47 to a unit change at 53. It was positive and between
1.31e-6 and 1.77e-6. The combined response norm to the remaining
modeled primes was below 8e-14. That suggested two ways to test
the explanation.

* **Prediction.** Promote 53 from an error source to a sixth
  fitted coordinate. Add 17 pairs at the shifted heights below.
  Both grids passed .001 everywhere. Dividing the change in the
  estimated weight at 47 (original minus extended) by $s$ also
  predicted 53 within .03513 in every case, passing the .10 target.
  The direct six-parameter estimate was much more accurate.
* **Diagnosis using the reference.** Subtract $s$ times the true
  numerical reference at 53 from the original estimate at 47.
  On grid two this removed 99.985% of its squared error. The
  same test passed on grid one. This calculation uses the
  answer and is excluded from the prediction score.

The extended fit reduced RMS error at 47 from 1.494e-6 to
1.505e-9 on grid two. Compare the [sensitivity identity](Contrast.lean)
and [scores](t202_score53.json). This is evidence for a particular
omitted term in a numerical model.

## Then a comparison at equal cost

The following [placement controls](PLACEMENT202.md) were written
after grading 53. The two original comparisons are marked with
an asterisk. Every row uses the same six unknowns. The heights
are measured logarithmically and recomputed from each anchor.

| Pairs | Placement | Within .001 at 53 | RMS error on grid two |
|---:|---|---:|---:|
| 29 | Original 17 outer and 12 inner * | 1/31 | 8.41e-2 |
| 30 | Add the largest interleaved height | 2/31 | 2.48e-2 |
| 46 | Add all 17 interleaved heights | 7/31 | 2.16e-2 |
| 30 | Add the largest shifted height | 31/31 | 1.69e-5 |
| 46 | Add all 17 shifted heights * | 31/31 | 1.62e-6 |

The [selector](placement202.py) minimized predicted standard deviation
over 34 candidates. It chose the same largest shifted height in
every case. That comparison used 63 pairs for planning and 30 in
the final fit. A [separate fixed implementation](fixed202.py)
evaluated only 30, with no candidate search. Its worst error
over both grids was below 2.81e-5 and its maximum difference
from the subset calculation was 1.16e-11. See [the comparison](t202_site_score53.json)
and [standalone check](t202_fixed_score53.json). The anchor
search is common to each row. No adaptive advantage was observed.

## Why height matters

For prime $p$ the lower height has Bessel argument $x=2\pi p e^{-u}$.
By [the modified Bessel equation](https://dlmf.nist.gov/10.25#E1),
$g(t)=K_{ir}(e^t)$ satisfies $g''=(e^{2t}-r^2)g$.
The coefficient changes sign at $x=r$. This gives a coordinate
in which to compare sites across states.

| Largest log height $u$ | $x/r$ at 53 |
|---|---:|
| $\log(2\pi\,41/r)+.060$ | 1.2174 |
| $\log(2\pi\,41/r)+.065$ | 1.2113 |
| $\log(2\pi\,47/r)+.060$ | 1.0620 |

The shifted height moved much closer to the turning point
while staying on the same side. Its absolute paired response
to 53 was a median **3.21 million times** that at the old
outermost height. [Direct measurements](t202_turning.json)
also show that response size alone does not give an accuracy
bound. The full geometry includes other unknowns, their
near-dependencies and errors shared across rows.

**Next falsifiable test.** Keep the fixed 30 pairs and the same
tolerances on a new band. Compare with the original 29 and
interleaved 46 before adjusting a height or an error scale.
If this transfers, test how to choose heights when several
missing primes become visible at once. One coefficient and a
single band cannot establish a universal spacing law.

carrier: catalytic_tape
geometry: one height near a turning point versus seventeen interleaved pairs
tape-native loop: borrow, restore, compare placements, predict the next coefficient, verify on both grids
repro: python3 -B fixed202.py score --check
hardware dependency: none
