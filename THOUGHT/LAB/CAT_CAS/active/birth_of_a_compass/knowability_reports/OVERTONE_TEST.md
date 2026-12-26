# Catalytic Scientist IV · Can one part of a solution become the next sensor?

FRAME: readout
OFF-FRAME: numerical spectral returns on CatOS and EigenBuddy
CARRIER: software_orbit
REPRO: bash overtone.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an internal operation between unfinished searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: investigator supplies grammar and scalar readout, no hardware claim

Research-Gate: diagnostic preregistration of compass-counterfactual/088.

[Gate 087](linkage.md) showed that automatic first-exact sharing could
eliminate an apparent dependency. Here a whole solution skips a hidden
time step. An internal operation might be more useful than either answer.
[Primon](../../../../_refactor/handoffs/PRIMONSWARM-20261226030616.md)
also motivates cross-domain transfer and a strong native comparator.
This is one falsification trial on a changed mechanism. A supplied
analytic model could already attain the ceiling. Do not optimize on
these cases, even after successful transfer.

## Access and timing

Use the existing CatOS coefficients backend
CAT_CAS/active/riemann_holtz_2612/prime_phase_forms.py SHA256
cb905e646ef402b93e951355954eb74266ca2447bf8497f26302c68fe30e9e76.
Call coefficients(3000). For primes in increasing order supply only
x = rs[p]/log(p) with y = fourth[p]/log(p) at the first eight primes
and y = fourth[p*p]/log(p) at the next eight. Distinct inputs. Never
show p, spectrum, response names, gap lengths or intervening harmonics.
Use the unmodified EigenBuddy V4 module
EIGEN_HOLO/eigen_buddy/core/eigen_buddy_v4.py SHA256
f914404a826dbbbfd791b3b320d17693e9baad0f619cbd40c9fb2f4be288f370.

The new sensor returns the mean squared trace of actual two-dimensional
continuous shear matrices raised independently to powers 1,2,4,8,16.
Use batched_matrices, double precision, no translation, d_half 1,
conditioning width 3, hidden width 12. This target concerns the real
linear part before tape rounding. Test frozen random model initializations.
Use one model per seed, torch CPU manual seed before construction,
NumPy default_rng(seed) normal inputs scaled by 5. The commuting arm
uses analytic_2x2 unitary blocks. The driven arm uses products of two
successive such blocks with distinct inputs followed by a fixed
determinant-one shear [[1,0],[0.1,1]]. Charge both block evaluations.
The final shear is supplied stress, not a trained change. No GPU.

Calibration 100088 uses eight pairs of commuting responses and times
0 through 2 only. Evaluation seeds 101088 commuting and 102088 driven
each draw 32 singles, 32 pairs, 32 triples in that order and shuffle
cases using the same generator. Pool equally. The controller never
sees hidden cardinality, matrix, seed, task tag or labels. No output
from the test generator until codes are frozen. Commit choices and
forecasts before scoring. All readings are scalar, counted per arm.

## Controller

Enumerate unary words over add/subtract one or two, negate and square.
Composition follows execution order. Find the first shortest exact
source fit through length four on the first stream. Share either
its body or any nonempty contiguous fragment as a single callable.
For each fragment, re-express both streams through at most three calls
per stream using base opcodes and the new instruction. Minimize total
primitive description of the new instruction plus both recoded lengths,
then shorter instruction, then stable enumeration. Include the whole
word, even for ties. Match within 1e-8 times one plus absolute truth.
Keep the direct full answer as fallback. Count each attempted word
once per stream. A proper part must be chosen before the second
search is solved by ordinary primitive enumeration. No teacher
identifies a root, a period, a needed phase or the winning substring.
Send the selected operation with one 256-byte CAT_CHAT vector and verify
a second matched frame, cold mount and unchanged instructions.

At the new sensor try the shared operation on the observed scalar x.
On failure expose signed prediction error e as a new observable.
Try to predict its next value on calibration rows using products
of up to three factors from x, e, one and the received operation
on x or e. Fit a single real multiplier by least squares per product,
snap to a nearby integer within 1e-7. Accept only if all eight rows
fit the source tolerance. Select shortest then first. Without an exact
error rule fall back to the transferred predictor, with no correction.
The repeat, error feedback, product grammar and testing policy are
investigator-supplied. The instruction, correction and individual
question are selected by the algorithm.

Observe the first two returns. Roll forward from the second using
the predicted error. A second forecast ignores that error. Challenge
at time 2 or 3 maximizing the absolute disagreement, earliest on ties.
Refuse on discrepancy beyond 1e-7 times one plus absolute reading.
Do not refit after the challenge. Predict time 4, scored to 1e-6
times one plus absolute truth. Any nonfinite forecast is wrong.
A capability pass requires 30 correct singles and 30 correct pairs of
32 per arm, fewer than two issued wrong forecasts overall per arm,
a proper internal instruction, an exact nontrivial error law, and
successful recovery and matched-frame checks. Record coverage and
failures separately. No statistical guarantee from a passed consistency test.

## Alternatives and attribution

- Remove sharing (identity), automatically share first exact body,
  rotate the second stream's outputs by one and refit, or delete
  the correction. Also give an analytic syntax rival the shortest
  exact repeating word of the first solution without the second stream.
- Run the learned forecast with either fixed check. Fit a minimum-norm
  polynomial of degree four on the first two readings to predict
  the third using the same eight pairs, iterate and check at time 2.
- Give the expert the determinant-one trace identity, including the
  dispersion update for two equal components. Check at time 2. Also
  allow the expert to use the first three moments to infer a triple
  when the pair check fails, abstaining on singular or non-real recovery.
  Include abstain-all. Explicitly separate access to analytic knowledge
  from black-box induction.

One trial and one analytic audit. Record exact numbers of programs,
sensor calls, validation, peak memory, wall time and custody. Use a
fresh durable V5 bank in this directory and read-only deterministic
replay. Preserve source programs, learner witness, per-row actions,
verdict and failures. Verify any formal claims at their actual scope.
The software orbit carries moments. Borrow, disturb, extract, restore,
verify on the reversible substrate where used. Hardware dependency none.
