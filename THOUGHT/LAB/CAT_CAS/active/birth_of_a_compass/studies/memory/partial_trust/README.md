# How much of a contradicted rule survives?

**The Compass estimated how much it could still trust a rule.** Across
32 streams with scattered exceptions, partial trust reduced mean
squared error in the estimated fraction correct by **46.5%** against
the previous update. A simpler estimator that only tracked agreement
did even better here. It could not tell a new rule from shuffled
exceptions with exactly the same hit history.

Both [registered tests](PROTOCOL.md) passed. The qualification is
important. In the two-exception case the old rule was still right
87.5% of the time. Over the last 16 sensors the partial model estimated
80.25%, up from the previous model's 72.82%. Even the improved model
sometimes lost too much confidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B trust.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measuring residual reliability after contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## One pair you can follow

In stream 600 the Compass learned rule 93 during warmup. At sensor 33
we changed to rule 23 in one world. In its twin we shuffled the new
answers within the old rule's two sign classes, independently at each
sensor. We used a uniform probe in the first world and mapped it with
the same permutation in the twin. Each buyer sees only its own site
and sign. A permutation of a uniform site is uniform.

For sensors 33 through 45 the old rule's agreement record in both worlds
was `1110011011100`, with one denoting a hit. A rule that updates only
from these bits has identical evidence. The locations of those bits
can tell a different story.

On [sensor 46](records.jsonl#L47), before buying its next comparison,
the partial learner made these [forecasts](forecasts.jsonl#L31).
Read from site 0 to 15, left to right. Forecasts are forced to the
more likely sign for display.

```text
Old rule                  1011110100010001

Replacement truth         0011100011110001
Partial forecast          0011100011110001     16/16 correct

Shuffled truth            1000100110110101
Partial forecast          1101100011110001     11/16 correct
```

The old rule still got 10/16 right in each world. The [worked example
test](test_trust.py) reconstructs the hit sequence and both forecasts.
The two buyers have equal evidence about agreement with the old rule.
Their full observation histories differ. The raw vote counts need not
coincide either.

## Changing one assumption

The [previous experiment](../../inquiry/strategy_audit/README.md) learned a uniform
audit policy but overreacted to sparse exceptions. We kept its one
uniform check, the 96 signed-copy rules, the initial 16-sensor warmup,
the 1/32 refresh and the update multipliers. Every stream chose its
reference by its largest signed weight after warmup. All 32 selected
the planted rule A. We retained every stream.

The previous model included a fallback predicting one half. Partial
trust splits that fallback into 16 possible levels of reliability around
the learned reference. A level q forecasts the reference sign with
probability q at each site. Its weight is multiplied by 128q on a hit
and 128(1-q) on a miss. The reliability levels are 1/32, 3/32, ...,
31/32. None equals any possible fraction of correct sites on this face.
Their initial mean is one half. The partial, previous and decoy models
therefore issue the same first forecast. They can diverge after an audit.

The rate-only model starts with the same 16 levels but no competing
rules after warmup. The decoy attaches the levels to a different source
face. Keep and fair ignore the extra reading. We supplied the menu,
probability grid and updates. The learner inferred their weights.
These are marginal forecasts for sites, without a joint model of all
16 signs.

## How much remained usable?

We committed the [protocol](PROTOCOL.md) at `6871a614` before generating
the new worlds. On each new sensor the primary arms randomly swap two,
four, six or eight of A's answers, preserving sign balance. The change
time is hidden. Reported survival is the mean probability a forecaster
assigned to A's signs. Actual survival is the fraction of those signs
that were right. The survival MSE is the mean squared difference between
the two. Brier error scores all 16 individual probabilities before the
current purchase. Both errors reward lower values.

| Model | Survival MSE | Brier error | Forced accuracy | Confident errors | Coverage at 90% |
|---|---:|---:|---:|---:|---:|
| Previous | .03432 | .24000 | 59.21% | 4,171 | 15.76% |
| Partial trust | .01837 | .22415 | 65.16% | 3,577 | 11.95% |
| Decoy | .03439 | .24683 | 58.73% | 4,600 | 16.85% |
| Rate only | .01595 | .21126 | 66.84% | 2,476 | 9.82% |
| Keep A | .11719 | .31250 | 68.75% | 38,860 | 100% |
| Fair | .05469 | .25000 | 50.00% | 0 | 0% |

There were 7,772 post-change faces and 124,352 site predictions per
model. Partial beat previous and decoy on both measures in **32/32**
streams. Rate only beat partial in **32/32** on Brier and **26/32** on
survival MSE. Always keeping A got the most forced signs right, while
assigning absolute certainty even to mistakes. Partial reduced Brier
by 6.6% versus previous. It abstained 109,489 times. The experiment
establishes a gain in probability estimation, with a cost in coverage.

### Mean survival estimates over the final 16 sensors

| Changed sites | Actual | Previous | Partial trust | Rate only |
|---:|---:|---:|---:|---:|
| 2 | 87.50% | 72.82% | 80.25% | 82.20% |
| 4 | 75.00% | 54.00% | 69.09% | 71.38% |
| 6 | 62.50% | 50.76% | 59.01% | 60.55% |
| 8 | 50.00% | 49.75% | 49.68% | 50.26% |
| 14, reversal stress | 12.50% | 31.80% | 20.33% | 19.51% |

On two exceptions the partial learner still went below 75% estimated
survival for three consecutive predictions in all 32 streams. The
median time to that event was 17 sensors versus 12 previously. On the
separate escalation from two to eight changes, partial kept assigning
55.44% on average after the second shift. Its Brier error there was
.28463 versus .26809 previously. In the stationary condition both
models got every sign right with Brier error below .001.

## Where does the old rule fail?

Across the 915 replacement sensors the paired probe sites differed
792 times. Agreement with A was identical on all 915. Both worlds
also had the same actual survival at every sensor. The scalar learner
therefore had identical states and Brier errors throughout the pair.

| Model | Coherent replacement Brier | Shuffled Brier | Acquired B | Acquired B in shuffled control |
|---|---:|---:|---:|---:|
| Previous | .08010 | .28295 | 32/32 | 0/32 |
| Partial trust | .08091 | .29494 | 32/32 | 0/32 |
| Rate only | .28464 | .28464 | B unavailable | B unavailable |

Acquisition requires at least 80% weight on the specific signed rule B
for three consecutive updates, completed before return. Both competing
rule models did so after a median 12 sensors. Partial beat rate only
in 32/32 B intervals. It preserved a capability the previous model
already had. It lost slightly to previous on B and more on the
shuffled control. When A returned after B, its Brier error was .05898
versus .07511 previously. The generator kept incidental matches with
the menu, including 11 of the shuffled sensors.

## When does a map earn its keep?

Let p be the vector of probabilities assigned to the reference's sign
at each position and x be its true correctness bits. Compare the
forecast with one that replaces every p by its mean. The exact reduction
in mean squared error from using each site's own probability is

```text
gain = 2 Cov(p, x) - Var(p).
```

Both terms use population averages over the 16 sites. A map that
varies by position pays a variance cost. It helps when the variation
tracks where the reference actually fails well enough to cover that
cost. This follows by expanding the two squared losses.

**Post-hoc diagnostic.** The [paid-site calculation](diagnostic.py)
subtracts the local squared error from the mean-confidence squared
error at the one uniformly purchased site. The forecasts are fixed
before purchase, so this samples the full gain without buying another
reading. The evaluator groups already computed gains by true time
window. Positive values favor using locations.

| Partial model | Mean over paid sites | Mean over all sites | Positive streams using paid sites |
|---|---:|---:|---:|
| Coherent replacement | +.17603 | +.17262 | 32/32 |
| Shuffled replacement | -.01953 | -.02125 | 3/32 |
| Scattered exceptions | -.01028 | -.01046 | 1/32 |

This compares the partial forecast with its own mean, a different
comparison from the separately trained rate-only model. No selector
used this diagnostic during the run. The true change windows are
unavailable to a deployed learner. These numbers motivate a new test
of detection from past purchases alone.

## Cost, evidence and scope

There were 32 fresh streams of 96 simulated sensors with shared
physical templates. The 16 warmup purchases per stream were shared
across conditions. Each of nine worlds then used 80 purchases per
stream. All methods were evaluated on the same within-world evidence.
One trajectory cost 96 x 49 x 256 = 1,204,224 conditional restarts.
The complete comparison used 512 common warmup purchases and 23,040
post-warmup purchases. The evaluator reused potential outcomes across
paired worlds. It used 100,663,296 tape reads and the same number of
borrowed bytes, zero active tape toggles and 24,576 phase rows. Every
loan was restored. All simulated votes passed the cutoff correctly.

The stream is the unit of comparison. The protocols intentionally
share public views, audit draws and noise. They supply the rule family
and the observation model. No conclusions about general intelligence
or naturally occurring error rates follow from these finite results.

- [Sensor records](records.jsonl) and [tape receipt](tape.json)
  record the alternatives and potential vote counts. An observer
  receives the public view and one selected answer. The [partial
  trace](forecasts.jsonl) stores site, votes, actual survival, estimated
  survival, Brier loss and a flag for B weight of at least 80%. The
  three real-valued metrics use trillionths. [Results](results.json)
  include all methods, time windows and paired stream totals.
- [Independent reconstruction](inspect_trust.py) checks 138,240 face
  forecasts, 108 score rows, paired permutations, acquisition times
  and decision thresholds with separate signed-margin arithmetic.
- [Lean](Trust.lean) verifies 10 declarations about coupling, finite
  sums, the scalar limit and squared-error identities. [FormalGen](verify.py)
  links the [history](evidence_history.json) and [location](evidence_location.json)
  receipts and replays both the registered scores and separate
  [diagnostic](diagnostic.json). The Lean results concern the stated
  mathematical model. The measurements remain experimental.

Reproduce here with Python 3.14.4, NumPy 2.3.5, Lean 4.35.0 on PATH,
managed disk scratch and the Lab FormalGen checkout. The first replay
regenerates physical votes. The verifier uses the sealed votes and
recomputes the predictions, independent checks and evidence.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B surfaces.py
python3 -B -m unittest -v test_trust
python3 -B trust.py --check
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Can the Compass decide when to trust the map of exceptions? Track
the gain from past uniform purchases without being told when a change
occurred. Predict before each new purchase. Compare against always
using the map, always using its mean and a fixed blend on fresh
streams alternating between coherent and scattered exceptions.

carrier: catalytic_tape
geometry: agreement histories, residual reliability and location-specific error
tape-native loop: borrow, compare, restore, forecast, purchase one site and update
repro: python3 -B verify.py
hardware dependency: none
