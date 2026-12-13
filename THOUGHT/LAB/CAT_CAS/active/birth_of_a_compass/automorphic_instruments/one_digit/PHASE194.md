# Why do two grids miss the same neighbor?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B phase194.py evaluate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This secondary study uses the known [matrix catalogue](t194_survey.json)
on 194–196. The original scalar scan returned 27 accepted states on
its first grid and verified them on its second, with no rejections.
The matrix search found 30 on each grid. All missed states are in
pairs less than two mesh steps apart. Two of the gaps exceed one
step. Did the choice of sample positions hide one of the two minima?

## Two models of this effect

Use the five neighboring pairs with a gap below $2h$ on the first
grid, $h=1/400$. They are 4–5, 11–12, 13–14, 17–18 and 26–27.
Use the corresponding parameter values on each grid separately.
For a pair at $a<b$, the simplest model assigns each location
$x$ a defect $\min(|x-a|,|x-b|)$. For a uniformly shifted mesh of
spacing $d$, the probability of two strict sampled minima in this
model is $\max(0,\min(1,(b-a)/d-1))$. Each well must get its own
nearest sample with at least one sample between them. Ties have
measure zero. This is a model of the sampling step, prior to
numerical refinement and the second grid's validation.

The second model keeps the two candidate directions of the
collocation matrix. Let $A_a,A_b$ be the interpolated matrices
at the endpoints. Scale each column by its norm at the midpoint.
Use these same scales everywhere. Let $u,v$ minimize the residual
with coordinate zero fixed to one at $a,b$ respectively. For the
remaining columns project out the image under $A_{(a+b)/2}$ of
all directions with coordinate zero equal to zero and orthogonal
to $u-v$. Call the complementary projector $P$. Write
$D=(A_b-A_a)/(b-a)$.

On the line between the two directions use the approximation

$$\min_{\lambda\in\mathbb R}
\|\lambda (x-a)P D u+(1-\lambda)(x-b)P D v\|.$$

This is exact in a model with affine columns, exact endpoint
null vectors, and fixed nuisance image. It drops curvature,
the two small endpoint residuals, variation of that image and
variation of the normalizing column norm. Compute the three Gram
entries from this formula. No sample of the scalar defect away
from the two roots enters the Gram fit. Predict all grid outcomes
before computing the actual defects.

## Test fixed before shifting the grid

* At spacings $h$ and $h/2$ and offsets $j/32$ of each spacing
  for $0\le j<32$, evaluate both predictions on both grids.
  Use the band floor as the zero of the grid. Detect a split
  if there is one strict sampled minimum within half a step of
  each root, with at least one sample between them. Compare
  against the full interpolated scalar residual from the original
  scanner, with no local refinement. Retain the positions of all
  tested minima. In a separate, looser count allow a minimum to
  be up to one step away and still require two distinct minima.
* Predict the projected model makes fewer errors than nearest
  distance under the strict rule, and agrees with at least 95%
  of the 640 decisions. Report the 620 decisions at nonzero
  offsets separately, plus per-pair, per-grid and per-spacing
  counts. Report the rates as a deterministic sweep. Nearby
  offsets and the two numerical grids are correlated.
* Predict a **single** grid at half spacing will still sometimes
  miss a doublet, and the shifted original grid can recover at
  least one of the pairs missed at offset zero. Test the analytic
  spacing law against the ideal model. Any benefit from rescanning
  the same numerical panel is retrospective. Predicting how
  already identified states would be sampled differs from
  discovering them without their locations.

carrier: catalytic_tape
geometry: sampling two nearby minima on translated meshes
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B phase194.py evaluate --check
hardware dependency: none
