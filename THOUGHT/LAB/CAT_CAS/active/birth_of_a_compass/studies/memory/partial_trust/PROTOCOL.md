# How much of a contradicted rule survives?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B trust.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measuring residual reliability after contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Registration

Follow [strategy audit](../strategy_audit/README.md) at 557a52e5. Pin
its records to SHA-256
`c9281cfbf5a2d08a8729d59f2646ddb68f476d7d933ae6cd614397b0f7ba1c9b`.
The previous uniform buyer abandoned a rule still correct on 14 of 16
sites in 23 of 24 streams. Test whether reliability can be learned from
the same budget while keeping the ability to adopt a new rule.

Use fresh plan and experiment IDs 600..631 and the same 96 physical
templates. Give every buyer three public faces (48 positions) and one
uniform spot check on the fourth (16 positions). Use 256 conditional
restarts per site. Keep the 144-vote cutoff. Report ambiguous and wrong
decodes. Require complete correct decoding for the matched-history
claim. Tape seeds are 1800000000 + 10000*i with the previous offsets by
local stream. Use NumPy default_rng for all draws. Draw a common
uniform site using 1900000000 + 1000*s + i (s is the experiment ID),
after constructing the sensor alternatives. Ignore the previous
generator's random site. No truth, rate, schedule, alternative label
or evaluation score is exposed to a forecaster. The buyer gets the
site and its decoded bit only after predictions are frozen.

## What changes

Use the prior A, B and two change indices. All worlds start at A.
Use a seed of 2000000000 + 1000*s + i to permute the positions within
each sign of A (zeros first). For fixed-size errors take the first k/2
of each shuffled list. Use nested masks for the different sizes. Keep
accidental matches with a signed copy and count them.

1. Stationary A.
2. Persistent exceptions. After the first change alter k = 2, 4, 6 or
   8 of 16 answers at each new sensor. These four arms form the primary
   comparison. Test 14 as a separate reversal stress.
3. Escalation. Alter two answers after the first change and eight from
   the second change onward.
4. Replacement. Use B between the two change indices and return to A.
5. Scrambled replacement. During B permute B's answers by a fresh
   within-A-sign permutation P (same RNG, next two permutations in
   ascending original order). Return to A when the replacement returns.
   Map the uniform site j to P(j) on this arm only during B.

The last two arms have the same A sign and answer at corresponding
probes, the same number of errors against A and uniform sampling in
each arm. This coupling makes no assumption about equal raw vote
counts. A learner retaining only hits and misses against A must follow
the same path. Check this on the learned reference wherever it equals
A. Record all warmup failures and retain them in overall scores.

## Forecasters

Use the existing 16-sensor warmup (unit weight for each signed copy,
32 for the fallback, multipliers 127/1/64, no refresh). The reference
is the largest signed weight afterward, smallest index on ties. Freeze
its identity, never its truth. Then use the previous refresh of 1/32
per test sensor and update from the one site only.

- Current. Keep the 96 signed possibilities and the fair fallback.
- Partial. Divide the fallback's posterior and its base mass equally
  among 16 reliability hypotheses around the learned reference.
  Use odd numerators 1,3,...,31 over 32. These exclude all exact
  finite-face rates. At each site a hypothesis assigns probability q
  to the reference's sign. Multiply its weight by 128*q on agreement
  or 128*(1-q) otherwise. The 96 signed copies retain their old update
  and deterministic predictions. Keep all weights exact.
- Decoy. Identical to partial but use (reference+32) mod 96 for the
  16 additional hypotheses. This changes the source face.
- Rate only. Learn only the 16 reliability weights on the learned
  reference, starting uniformly after warmup, refreshing toward uniform.
- Keep. Predict the reference deterministically.
- Fair. Forecast one half everywhere.

The rate grid is a supplied model of audit outcomes. It does not
enforce a joint distribution of all signs. The budget is identical
even when a comparator ignores the observation.

## Measurements and decisions

Score the 16 predictions before the current audit. Use squared probability
error (Brier, lower is better), forced accuracy (one on ties), confident
errors and abstentions at 90%. For each forecast estimate survival as
its mean probability assigned to the learned reference's signs across
the 16 sites. Compare this with the realized fraction correct for that
reference. Report mean, absolute and squared errors, plus the last 16
sensors for persistent shifts. Report the constant-confidence Brier
floor r*(1-r) at realized survival r, and what the location-specific
forecast gains or loses against collapsing it to its mean confidence.
Never supply r to the learner.

Primary success requires lower pooled Brier and survival squared
error than current over the four persistent arms after change, plus
strict wins on each metric in at least 24 of 32 paired streams. Report
the same comparisons with the decoy and simpler controls. Average
over positions and sensors within each analysis. Streams share physical
templates. Treat one stream as one comparison, never individual sites
or paired worlds as independent replications.

Separately require acquisition of B in at least 24/32 replacement
streams and at most 2/32 scrambled streams by the partial learner,
and a Brier win over rate only in at least 24/32 B intervals. Count
acquisition at the end of three successive posteriors giving the
specific signed B rule at least 80%. Censor at the return. Report
the cost relative to current in stable, replacement and return periods.
On the sparse arm also report how often pre-audit survival falls
below 75% for three consecutive sensors after the change. These
thresholds describe different properties.

Independently reconstruct worlds, forecasts, scores and thresholds.
Check finite identities in Lean, replay and seal evidence with
FormalGen. Do not retune thresholds, weights or the menu on the outcomes.

## Next step

carrier: catalytic_tape
geometry: reliability along a learned sign pattern versus the locations of its exceptions
tape-native loop: borrow, compare, restore, forecast, sample one site and revise
repro: python3 -B trust.py --check
hardware dependency: none
