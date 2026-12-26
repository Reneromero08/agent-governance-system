# Can the Compass tell when its search range is too small?

**It chose when to look farther within a supplied family of delays.**
Starting with 1..128, the Compass chose to expand on 1,982 of 2,048
longer streams. It recovered the exact delay and switch subset on
**1,973**, withheld on 75 and issued no wrong answers. It never
expanded on 1,024 short streams or 1,024 independent fair streams.

For this mix of cases, **expanding whenever stuck was more efficient**.
That simpler rule returned 74 more correct answers with fewer readings
and fewer comparison operations. The evidence requirement made the
Compass selective. Waiting for it cost observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B expand.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing when to widen the time search using paid observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## A decision you can follow

In setup 3, middle band, switches 0 and 1 affected the display. The
first return was at 129 ticks, just beyond the initial range. The
[record](records.jsonl) contains the following adaptive path.

| Discovery readings | Evidence and action |
|---:|---|
| 512 | No short candidate qualified. No group of longer delays passed. Wait. |
| 1,024 | A group in 257..384 passed. Open that band. Propose 258 and subset 3. |
| 1,536 | A group in 129..256 passed. Open it. Propose 129 and subset 3. |

Between the last two looks, 258 predicted 552 of 774 fresh comparisons.
One shorter lag survived the challenge. An independent reconstruction
found **129**, with 558 matches out of 774. The search received only
the rejection. It still had to find the shorter lag from its own
discovery stream. The second challenge at 129 passed with 565 matches
out of 774 and no surviving shorter competitor. Each challenge took
1,548 additional readings. See the [scalar reconstruction](test_expand.py)
in `test_correction_of_a_multiple`.

## What the observer was given

[Hidden timescale](../../phase/hidden_timescale/README.md) required us to
expand a range after the run. In this [registered experiment](PROTOCOL.md),
commit `b4d8df73`, the rule decides during the run, before any answer
labels are available. We supplied the three ranges, switch-parity
response, grouped predictor, cutoffs, cost schedule and challenge
procedure. The observer lacks the actual subset, period, noise schedule,
setup IDs and condition labels. It can gather coarse evidence beyond
the current range before purchasing individual tests there.

The [generator](range_world.py) created 1,024 new setups, each with
four streams. Each structured panel crosses its 128 delays with all
eight subsets exactly once, including disconnection. The same setups
support all policies and all four panels. They are paired comparisons.
All setups found the correct handle roles and slow axis after the
usual 6,000 training episodes. Each reading consumes a fresh four-step
future at the first disputed handle, with independent sign flips of
probability 1/25 per step.

With delay d, independent fair hidden signs take turns in d lanes.
Each sign can flip on return. Half the setups use a fixed probability
1/16. The other half alternate 1/32 and 3/32 every 64 ticks within
each stream or restarted block. The output combines this sign, the
event, the fixed display orientation and the parity of a private random
three-switch command on the connected subset. All temporary phase
changes are undone after each reading.

## Choosing a band

The [policy](range_policy.py) checks 512, 1,024 and 1,536 readings,
stopping on a confirmed pair or two failed proposals. For each proposed
subset h it removes the parity that h predicts, leaving residual signs.

1. For each opened delay j, count r repeats in m = n-j comparisons.
   A unique leading score 3^r / 2^m at least 409,600 proposes a pair.
   Previously rejected pairs are excluded.
2. When stuck, the adaptive rule checks unopened bands using 43 groups
   of three consecutive delays per band. The final two groups overlap
   by one. Each group predicts a sign by majority vote among its three
   past signs. With r hits in m predictions, the score is
   5^r * 3^(m-r) / 4^m. Open a band if any group for any subset scores
   at least 137,600. This signal can also come from a multiple of the
   true period. Its only power is to request individual comparisons.
3. Recheck with any new bands included. If a proposal fails its fresh
   challenge, wait until the next look. A new proposal must differ
   from the rejected one. No challenge observations or competing
   lag identities enter the discovery stream.

The narrow comparison stays at 1..128. Wide starts with 1..384.
Fallback opens both additional bands on the first inconclusive search.
All four use the same proposal threshold and independent challenge.

## Registered outcomes

| Adaptive panel | Streams | Expanded | Right | Wrong | Withheld |
|---|---:|---:|---:|---:|---:|
| 1..128 | 1,024 | 0 | 1,024 | 0 | 0 |
| 129..256 | 1,024 | 995 | 987 | 0 | 37 |
| 257..384 | 1,024 | 987 | 986 | 0 | 38 |
| Independent signs | 1,024 | 0 | 0 | 0 | 1,024 |

At the three looks, 248, 1,453 and 281 longer streams respectively
triggered their first expansion. The first purchase contained the
true delay in 1,946 of 1,982 expansions. Of the 75 unresolved longer
streams, 66 never expanded, eight opened only the wrong band and one
rejected the right proposal. The longer panels gave 982/1,024 correct
under steady noise and 991/1,024 under changing noise.

Across all panels the adaptive rule rejected 50 wrong first proposals,
all multiples of the true period, and one correct one. It found the
right pair on 42 second attempts. These are descriptive counts, with
no guarantee of perfect decisions on another trial.

### Does the selected separation predict fresh observations?

After freezing each adaptive answer, predict a change from the command
parity difference before seeing the two signs. Compare the chosen lag
with one tick using the same 128 starting times on a separate stream
of 512 fresh readings. Pairs overlap within selected worlds.

| Panel | Selected | Pairs | Chosen | One tick |
|---|---:|---:|---:|---:|
| 1..128 | 1,024 | 131,072 | 72.47% | 50.06% |
| 129..256 | 987 | 126,336 | 72.51% | 50.14% |
| 257..384 | 986 | 126,208 | 72.33% | 50.19% |
| Both longer bands | 1,973 | 252,544 | 72.42% | 50.17% |

The two longer bands produced 182,881 versus 126,694 correct
predictions. Evaluation cost 2,524,735 extra units for those bands
and 3,834,109 for the full panel, separate from policy costs.

## What the extra judgment cost

The registered mix weights each panel equally. Correct counts here
use the 2,048 longer streams. Every policy got all 1,024 short cases
right and withheld on all independent signs. Cost columns are means
across all 4,096 streams, including failures and abstentions.

| Rule | Longer correct | Wrong overall | Readings | Read cost | Word comparisons |
|---|---:|---:|---:|---:|---:|
| Narrow | 0 | 0 | 1,688.7 | 4,222.8 | 39,418 |
| Wide | 2,047 | 0 | 2,133.6 | 5,334.5 | 62,918 |
| Fallback | 2,047 | 0 | 2,126.7 | 5,317.4 | 58,544 |
| Adaptive | 1,973 | 0 | 2,348.7 | 5,872.3 | 59,447 |

A reading costs one plus the number of active switches including
restoration. The adaptive rule averaged 1,043.6 discovery readings
and 1,305.0 challenge readings. Comparison work counts 64-bit words
examined per individual or group test, four passes per subset for
constructing majority signs when needed, and one pass per challenged
lag. This is a proxy, with no conversion to elapsed time. Each
policy pays for its own purchases even when simulations are shared.

Adaptive search used 5.52% fewer comparisons than starting wide.
It used **10.44% more readings and 1.54% more comparisons** than
fallback. All numerical predictions in the registration were met.
It made no prediction that adaptive search would beat fallback.

The [post hoc cost check](work.py) recharges only new comparisons
when counts from earlier looks are retained. It keeps the decisions
fixed. Adaptive still used 4.01% more comparison work than fallback.
Under the original charges, holding the three structured bands in
equal proportion, the two rules break even on comparison work at
about 26.05% independent streams. The data contained 25%. This
reweighting says nothing about which rule is best under other noise
laws or how much a missed answer is worth.

## Why a challenge can reject a longer apparent period

The challenge has a stronger observation capability than discovery.
It can restart the hidden lanes with independent fair orientations
while preserving the wiring and period. No individual event repeats.
For a proposed pair (h,j), draw ceil(768/j) independent blocks of
length 2j, remove the proposed parity and apply two checks.

1. Compare corresponding signs in each half. Require
   7^r * 3^(m-r) / 5^m at least 400 for r repeats out of m pairs.
   A wrong wiring leaves independent fair bits because of the private
   commands. With correct wiring but a true delay d greater than j,
   the pair differences are also independent fair bits. At step t
   from 0 through j-1 the initial sign at t has never entered an
   earlier pair. The other endpoint at t+j either uses a different
   new sign or returns to a sign with index less than t. Thus a
   fresh fair bit masks the difference even given all earlier ones.
2. Check **every shorter delay** u in each block, even if discovery
   never opened that band. This separate verification work is charged.
   Pair visits one and two in each u-lane, then three and four, and
   so on. Require 5^m / (7^r * 3^(m-r)) at least 400 for each u.
   If u is true, each difference uses its own transition and two
   disjoint event noises. Repeat probability is at least
   (1 + (23/25)^8 * 26/32)/2, about 70.85%. The reciprocal evidence
   then has expected multiplier at most one.

For any wrong proposal, at least one necessary test has probability
at most 1/400 of allowing acceptance. When the true delay is shorter,
only the test at that true delay is needed to bound false acceptance.
Condition on the proposal and all prior information before drawing
the independent challenge. Two attempts cost at most 2/400 in error
probability. The many possible proposals incur no additional factor
because the validation data arrive after each choice.

Under flat signs each group prediction uses only past observations.
Its evidence multiplies by 5/4 or 3/4 with equal probability. A
finite tree bound covers all looks. Adding the bounds for eight
subsets and 86 groups gives at most 688/137600 for any expansion on
flat data. Together these give a **1% upper bound per run** for a
wrong answer or expansion on flat data under the stated assumptions.
The group bound does not apply to unnecessary expansion on structured
streams. Neither guarantee establishes what a redirected display
measures or applies to unrestricted real-world processes.

## What remains unknowable

The generator paired each independent discovery record with a
1,536-lag world using the same initial signs. The first 1,536
readings matched exactly. The implementation verified all 1,024
twins. Abstention has the same meaning in both cases. With the
available tests, more distant structure remains possible.

## Reproduction

[Results](results.json) include costs, conditions, policy comparisons,
source hashes and restoration counts. Each [journal](records.jsonl)
line stores a setup with four panels, the adaptive purchase history,
all policy choices, validation counts and digests for complete replay.
Choice order is adaptive, fallback, narrow, wide. An audit tuple stores
acceptance, read cost, readings, word comparisons, hits, pairs and
surviving shorter competitors. The evaluator checked 262,144 sensor
rows, 13,408,582 readings and 20,112,866 temporary toggles, counting
shared simulations once. The [cost sensitivity](work.json) is separate.

[Lean](Expansion.lean) checks the fresh-root arithmetic, sign balance,
noise floor, finite tree inequalities and shared bounds. The argument
linking these identities to the simulator assumes fresh randomness
and independent restarts. The [tests](test_expand.py) separately
check the implementation, including all 73,920 challenge masks,
independent scalar group scores and replay of the correction example.
The [verifier](verify.py) checks 13 theorem dependencies, both
analyses and the FormalGen receipts for [group prediction](evidence_gate.json)
and [challenge accounting](evidence_challenge.json).

Run here with NumPy 2.3.5, Lean 4.35.0 on PATH, Lab FormalGen
and managed disk scratch.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_expand
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Can the Compass decide when selective expansion is worth the wait?
Give it a fixed joint budget, vary the prevalence of uninformative
streams without announcing it and score correct answers per budget.
Compare with both fallback and a policy that knows the prevalence.
Separately test how much verification survives without fresh restarts.

carrier: catalytic_tape
geometry: admissible delay bands, grouped predictions and disjoint challenges
tape-native loop: borrow, toggle, read once, uncompute, restore, verify and challenge
repro: python3 -B verify.py
hardware dependency: none
