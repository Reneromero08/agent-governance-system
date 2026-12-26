# Can the Compass predict the blind spot a question will leave?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds

## Design before fitting

The [last test](../commitment_distance/README.md) rarely reached the
boundary under larger thresholds. This time match the number of
opportunities. Keep the inherited reader, but vary the very first site
at a controlled decision point. Measure the later effects of that one
choice, including changes in the questions that follow it.

Use 64 archived streams 1900 through 1963 from the distance test to
fit. Withhold activation thresholds 3, 7 and 9 from this fit. Train on
4, 5, 6 and 8. Freeze the full fitted rule before measuring 64 fresh
streams 2100 through 2163 with mapped_row and base seed 3900000000,
stride 10000. Freeze by publishing SHA-256 digests in the experiment
log before proceeding. Use [the same generator](../commitment_distance/measure_distance.py).
All data are simulated. Each reader observes 48 public signs and buys
one of 16 hidden signs per panel with 256 conditional restarts per sign.
The many evaluator branches are separate interventions on copies.

### Matched opportunities

Use uniform q for every preparation purchase. Use 16 panels of A, then
B to the inherited gap, followed by scrambled B within A signs. Take
the first state before a panel at index 56 through 81 inclusive with
a validator at zero matches and five purchases on standby. If the
stored rule differs from B at this first eligible state, or if there is
no such state, exclude the whole stream and report it. No replacement.
Require at least 48 eligible streams per bank for positive claims.

Present B for r more purchases, r = T − d, d in {1, 2, 3}. Thus each
eligible stream contributes one matched history in every cell. Identical
r share the same history and panels even when T differs. At that point
consider all 16 possible sites as the first action. Future panels follow
the balanced split of the last five standby purchases with cyclic ties
from q. The live tracker and the archive update normally. Each path gets
one answer at a time. The claim concerns controlled late changes after
genuine confirmations. This does not estimate the natural frequency
of accidentally reaching the boundary during a replacement.

### Two distinct targets

1. Let S contain the signed rules consistent with the last five standby
   purchases except the stored rule B. If a persistent rival in S takes
   over now, could it still cause activation at the earliest opportunity,
   exactly d answers later? Follow the B path from each site for d
   purchases. Count the fraction of S that agree with B at every site
   on that path, zero for empty S. Verify the adaptive path identity
   and test the actual alternative paths. This measures exact ambiguity
   under a uniform distribution on these rivals. It imposes no such
   distribution on the next test.
2. From the same pivot branch separately into B, changed shift, changed
   face and continued scramble as in the previous test. Score the next
   six forecasts, starting one step after the choice. Average over 16
   signs, four worlds and six steps. Count squared errors twice while
   memory is active with fixed denominator. Report ordinary error too,
   false uses, first activation and any delay on real returns. B matches
   throughout a true return so all readers should activate after d
   purchases in this design. Count changes in later site choices.

### Learning and transfer

For a site let m be the fraction of S matching B there, p the live
probability of contradicting B and e the indicator that B and reference
A disagree there (use the reader's estimated reference). Use five
features m, 4m(1-m), p, 4p(1-p), e. Use zero for m on empty S.
Round features to nearest 1/256 and targets to nearest millionth,
half up. Center inputs and targets within each 16-site choice. Fit
least squares with penalty 1 times squared coefficient norm, separately
by d for each target. Fit pooled controls that ignore d. Use exact
rational coefficients and minimize predicted cost with cyclic ties from
q. A second control uses coefficients for the wrong distance, rotating
1 to 2 to 3 to 1. Never give a chooser future panels, absolute T, world
IDs, true rules, loss, or the other branches' answers. Counterfactual
feedback in training is supplied by the simulator. This is supervised
transfer with distance supplied, not discovery of the distance variable.

Compare both learners to always challenge, always split, uniform q,
challenge exactly when d = 1 and split otherwise, pooled and rotated
controls, plus the best site in hindsight for each target. Also test
a deterministic predictor of remaining rivals that multiplies m by
one half for each subsequent question. Compare mean squared errors
of centered predicted costs, including zero as a constant prediction.

### Criteria and checks

For each target separately, require the distance-aware model to predict
centered costs better than zero and its pooled fit on the combined
d = 2, 3 trials to claim useful prediction beyond the immediate step.
For ambiguity also compare to the deterministic halving predictor.
Require lower realized cost against the best of the four fixed strategies
by pooled training cost for that target, and against pooled and rotated
fits, for a claim of useful distance-aware control. For each comparison
require lower pooled test cost, wins on more streams than losses and
strict gains on at least two held-out thresholds. Require both prediction
and control for a joint claim per target. Report each separately even
if the other fails. Record wins, ties and losses and descriptive 95%
intervals from 20,000 paired whole-stream bootstrap samples with
default_rng(4000000000). Keep all conditions of each stream together.
Report by d and T, and compare the two targets on identical choices.

Hash all fit and test inputs. Check paid-only replay and independent
reconstruction. Prove the finite activation criterion in Lean. Count
how often two questions with the same immediate agreeing rival count
leave different counts after further adaptive purchases. This last
diagnostic is descriptive. Scope all conclusions to the given generator,
features, controlled histories, rule family and rollout policy.

## Next step

carrier: catalytic_tape
geometry: distinguishability of adaptive answer histories at commitment
tape-native loop: borrow, compare, restore, plan, buy one sign, revise and repeat
repro: python3 -B run_future.py check
hardware dependency: none
