# How much calibration does a four-reading Compass need?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh drift231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes

The previous [height experiment](CLOCKS230.md) assumed exact positions.
Keep the product, three requested weights, 10 ppm magnitude tolerance,
.03 criterion and real part six. An unknown positive gain is common
to every measurement in one estimate. In particular it is common across
angular channels. The observer receives the readings in the nominal
order. It cannot inspect the true offsets. A common error multiplies
every requested imaginary position by $1+e$. Independent means any
vector of allowed deviations $e_j$, without a probability model.

### Locked designs and decisions

At height one try two designs with four different angular indices.
These were selected by screening projected errors on the model before
generating any new data. Within each pair the indices agree modulo
eight. The gain, inert-prime contributions and the $1+i$ contribution
are equal within each pair for any common height. The two pair
differences therefore see neither gain nor the strongest prime.
The last two rows of the left inverse annihilate both group constants.
Varying the angular channel assumes access to a richer family of
measurements than repeating a single angular index.

| Name | Nominal positions | Shared error in ppm | Independent error in ppm |
|---|---|---:|---:|
| four | Previous four, $n=12$ | .25 | .10 |
| neon | Previous seven, $n=12$ | 40 | 25 |
| compact | $t=1,\ n=-168,-40,-76,52$ | 1000 | 300 |
| wide | $t=1,\ n=56,184,-340,-212$ | 4000 | 1000 |

Use [the original sites](clocks230.py), the existing [16-step
estimator](angular229.py) and [the new projection bounds](drift231.json).
Calculate both signs of the common offset. For each four-reading
rule enumerate all 16 independent endpoint patterns. For Neon use
$(+,-,-,+,-,+,-)$ and its negative. On each displaced transcript
run both 9.5 ppm report perturbations along the nominal inverse row
for $2+i$. Also use an undisplaced, clean baseline. As a separate
comparison, apply the same common error of ±1000 ppm to every design
with clean magnitudes.

**Predictions.** On each included panel and in all registered
conditions inside the corresponding bound, every estimate should
pass .03 and the stronger per-coordinate bound. At the common
±1000 ppm comparison, both angular designs should pass every target.
The old long-range four should miss at least one fresh target.
Leave Neon at that larger offset exploratory. Report hits and
peak errors for all cases, including open intervals and deviations
from the bounds. The [collisions](alias231.json) already apply to
the unrestricted product model. They make no prediction that a
particular Maass wave will fail. The [analytic calculation](alias231.py)
also predicts that even unrestricted angular indices at $|t|\le .025$
cannot uniformly recover the ordered pair.

### Separation and scoring

1. Commit this plan, the bounds, counterexamples, [producer](panel231.py)
   and [observer](blind231.py) before generating new examples. Use
   the adding commit hash to seed 48 fresh Gaussian character products
   with [the earlier parameter rule](lattice229.py), adding 192 to
   each character's angular power. The resulting 196 through 384 by
   fours are disjoint from the earlier character powers.
2. Sum over Gaussian integers without factoring. Check each fresh
   log enclosure within $3\cdot10^{-7}$ of the stored value. Independently
   evaluate both reconstructed branches of the same six [Picard
   modes](PICARD230.md) on the new positions. This is a transfer
   check on known spectra. Treat them as six modes with two views.
3. Commit the observations and forecasts before computing the fresh
   local labels. Decode a single transcript at a time with the nominal
   basis, no fitted clock and no parameter labels. Access to the
   public hash makes the separation procedural.
4. Compare with direct local character evaluations and the existing
   conditional even-sector intervals. A pass requires the farthest
   point in the box within .03. A miss requires the nearest point
   farther than .03. Report the rest as open. Check each per-coordinate
   maximum against the registered bound. For each panel and condition,
   count a given target once, requiring every perturbation to pass.
   Do not interpret the trials as independent observations.
5. Independently evaluate the decoded values in real ball arithmetic.
   Verify the algebraic cancellation, calibration margins and collision
   comparisons with Lean and FormalGen. Keep the analytical and
   numerical assumptions separate from kernel checks.

carrier: catalytic_tape
geometry: fractional position uncertainty, angular resolution and the gain shared by a set of measurements
tape-native loop: choose nominal positions, inject unknown calibration errors, seal predictions, check hidden weights
repro: bash ../compass_cpu.sh drift231.py --check
hardware dependency: none
