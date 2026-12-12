# Can the Compass decide when to buy more prime coefficients?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B adjudicate.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 self-assessment and choice of instrument under limited observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical test of a hand-designed policy with a supplied functional equation

## Prediction and freeze

Use all 112 odd level-one forms in $140\le r<150$ of the
[pinned release](https://doi.org/10.5281/zenodo.15490636). The preceding
130–140 panel informed the design. In an exploratory calculation there,
using stored 13-prime radii, widths 4, 6 and 8, and nine coefficients,
a .005 first-three agreement threshold answered 66/101 without an error
on those 66. This was a design check at borrowed radii. Fit every radius
from the current prefix here. Use .004 as a slightly tighter warning
threshold for the next band. Do not tune on new zeros.

Predict 112/112 unique identities and 112/112 independent fourth-root
successes with zero incorrect pairs inside .03, at strictly less than
11 prime coefficients per state on average. Count a refusal as a failure
for this target. Separately check whether the adaptive policy beats
fixed-width, fixed-prefix alternatives at equal or lower total prime
cost and whether its allocation beats shuffling the same actions.
Report ties and every failure. Efficiency here means revealed coefficients.
Record fit and root-scan counts separately. This is a finite numerical test.

## Available observations and actions

1. Start each state with the first nine labeled prime weights. The only
   further available prefix sizes are 10, 11, 13 and 16. Each reveal costs
   the additional coefficients only. Fit $r$ on [8,152] by odd reflection
   from the prefix and use the Hecke recurrence through index 512. The
   ±144 window in the earlier test would fall inside the new band, so use
   ±192 at density 8 for **all** methods in this experiment.
2. Use the old Gaussian $G_A(z)=\exp((z/A)^2)$ with widths 4 and 6.
   Keep the root quadrature ±48 at density 8. Compare the first three
   positive sign-change roots by their maximum absolute difference.
   Accept width 6 when the two complete triples agree to .004. Otherwise
   spend computation on width 8 with the same coefficients. Accept width
   8 when 6 and 8 agree to .004. A missing triple cannot agree.
3. If both tests fail, request the next prefix and repeat. Withhold the
   answer if still unresolved at 16. Record every choice, disagreement,
   prefix and restoration receipt. Use a 1/32 root scan through 12 starting
   at 1/32 for all methods. Exclude the common central zero. Compute the
   fourth prediction only after stopping. A missing fourth counts as a miss.
4. The policy receives a stream of prime weights. It has no seed, identity,
   wave, reference zeros, candidate list, or fixed-budget outcome. Replay
   its choices with all unrequested suffixes physically absent from the
   per-state stream. Freeze decisions before fixed-budget and wave scoring.

## Controls and evaluation

- Run the same fits at 9, 10, 11, 12, 13 and 16 primes with fixed widths
  4, 6 and 8. Verify every selected prediction against its fixed counterpart.
  Record how often a warning at nine catches a failing width-6 prediction
  and how many such misses are repaired at the same or a larger prefix.
  Report whether accepting width 8 after a warning ever harms a correct
  width-6 reading.
- Shuffle final (budget, width) assignments together across states 2,000
  times with seed 538041. Preserve abstentions if present. Apply the same
  unique row/column and fourth-root rules after every shuffle. Also run
  the same allocations with width 8 throughout, and compare to a fixed
  width-8 rule that buys the two adjacent integer budgets in proportions
  matching the total coefficient cost if these budgets are available.
  Use these as descriptive controls. No inference of independent trials.
- Reconstruct waves from the rounded seeds alone with the 1,537-point,
  48-mode solver of 130–140. Use the same finer sign scan as the prime
  route. Seal all first-three decisions before scoring. A match requires a
  unique row and column at maximum coordinate gap .03. The independently
  computed fourth ordinate must agree to .03 after identification.
- Reuse [the independent direct Mellin method](../spectral_130_140/panel.py)
  with two PARI/GP 2.17.3 meshes and four published benchmark forms.
  Require agreement within 1e-6 and first-three wave errors at most .001
  throughout for a clean interpretation. The routes share the same public
  release and modular assumptions. Sign scans cannot certify zero counts.

carrier: catalytic_tape
geometry: the same state measured through roots and partial prime weights
tape-native loop: borrow only requested readings, restore, verify, choose, replay
repro: python3 -B adjudicate.py score --check
hardware dependency: none
