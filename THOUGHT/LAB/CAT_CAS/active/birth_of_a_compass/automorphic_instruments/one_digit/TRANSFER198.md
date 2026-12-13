# Can eleven prime readings find the state on their own?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score198.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Freeze before opening $198\le r<200$. The [last ablation](ABLATE196.md)
removed 37 from the final wave **after** using it to find the spectral
parameter. Here the eleven-input observer must search without that
measurement. It knows the same model, upper limit and instrument design.

## Observations and costs

Translate [both panel searches](catalogue194.py) by four from 194–196.
Keep every candidate admitted to the union, log the rejected proposals
and disagreements. Predict at least ten admissions and no scalar-only
addition. No claim of completeness. Split the packets before inference.
Shuffle the eleven integer millionths through 31 separately from the
twelve through 37. No identity, band floor, spectral seed, reference
value or reply enters a fit. Reproduce each forecast in reverse packet order.

Use [the moving window](MOVING.md) on $8\le r\le200$, with the same
endpoint treatment, quarter steps and refinements. Use the full ±230
Mellin window for the final bounded shift of up to .01. For spacing
$h$ the nine sites have log height $jh$ for $-4\le j\le4$.
Charge the number of measured primes, global products and local fits
separately. A fitted weight costs computation.

| Arm | Inputs | Global spacing | Local fit at .02 | Wave uses |
|---|---:|---:|---|---:|
| twelve | 12 | .02 | ordinary | 12 |
| drop | 12 | .02 | same as twelve | 11 |
| plain | 11 | .02 | ordinary | 11 |
| project | 11 | .02 | eliminate 37 | 11 |
| inner (primary) | 11 | .01 | eliminate 37 | 11 |

No imputed prime is inserted into any wave. For the last two rows,
compute the missing 37 response by differencing Dirichlet series with
unit and zero weight there. The 512-term series is affine because
$37^2>512$. At every local trial let $z$ be the nine samples with
eleven weights and $v$ the extra column. Write $Sx=x+\mathrm{reverse}(x)$.
Minimize $\|Sz+w Sv\|^2/\|z\|^2$ over $w$ analytically, using zero
if $Sv=0$. Keep the unconstrained estimate. This removes the
direction of the missing mode when estimating $r$. Near the central
height its contribution should be smaller, which motivates moving
inward for the global search. The larger span should make the fitted
weight easier to measure locally.

## Seals and scoring

* Use the [same radial reconstruction](ablate196.py) through term
  47, with 1025 samples, the same contour and quantization. Store
  seven [normalized gas ratios](GAS196.md) and isolate only the
  first three positive roots. Record the same seven finite Euler
  product ratios from the measured packet alone. Commit all forecasts
  before constructing the comparison waves.
* Pair by reciprocal unique nearest triples in maximum norm at .03.
  Commit all pairings before isolating fourths. Count every missing
  or mistaken identity as a failure. Check the frozen finite sine
  counts and keep every short list.
* Use [both direct quadratures](gas_reference196.py) through 47
  on the second collocation grid. Require ordered roots, zero mesh
  differences at most .000001, triple discrepancies below .001
  and relative ratio discrepancies at most $10^{-7}$. Report any
  input rounding disagreements and erroneous references. Use the
  second quadrature to score and check sensitivity to the first.
* End to end means a correct reciprocal match, absolute fourth
  error at most .001 and **each** of the seven relative gas errors
  below $10^{-5}$. Report separately absolute parameter error
  at .0001, global localization within .01, and raw inferred
  37 error at .01. No filtering, substitutions or tuned retries.

Predict twelve and drop pass every state. Predict at least one
plain failure, a smaller median absolute parameter error for
project than plain, and **every** inner packet passing end to end,
including parameter and 37 accuracy at the separate thresholds.
Predict neither eleven nor twelve finite products pass all states.
Record each prediction separately even if the main forecast fails.

carrier: catalytic_tape
geometry: distinguish the information needed to locate a state from that needed to reconstruct its wave
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score198.py --check
hardware dependency: none
