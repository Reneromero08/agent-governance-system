# An error became a sensor. Better predictions sometimes cost more.

FRAME: readout
OFF-FRAME: anonymous aggregate readings of archived image and source data
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_wicker.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning an experimental language by reusing prediction errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic aggregate sensor synthesis and stopped competition for compass-counterfactual/048

**STOP_LOCAL_TUNING.** The learner recovered all 32 joint histograms
from counts without supplied candidate models. Every comparator recovered
them too. One source block passed the two-link local intervention. No
image block did. The Compass needed 52 extra counts on images and
207 extra counts on source against the best respective alternatives.
Recompilation with unrestricted memory reproduced every reading.

[Protocol](WICKER_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/048.plan.json) ·
[Registry](../../../../_research/gates/compass-counterfactual/048.result.json) ·
[Programs and readings](wicker.holo) · [Interventions](wicker_ledger.json) ·
[Prices](wicker_pairs.json) · [Previous gate](interlock.md)

## A distinction all three-input counts miss

The [bench](wicker_bench.py) sampled 512 four-by-four patches from
CONTROL245.png in the Lab archive. Only a Boolean counter was exposed.
The circuit induced from the preceding image PAIR262.png predicted
whether a pixel was dark. Let x0 through x3 denote the top row.
Two learned error sensors, steps 6 and 15, implement

    e6  = x2 XOR (x0 AND x1)
    e15 = x3 XOR x0 XOR e6

On the real sample, the second sensor counted **28**. The following
post hoc rival is a valid alternative histogram. Hold the bottom three
rows white. Remove one copy of each of the eight top-row patterns with
odd parity. All eight occurred. Add one copy of each even pattern.
The same sensor now counts **24**.

Any question depending on at most three raw coordinates misses at least
one of those four bits. Flipping that bit pairs every removed example
with an added example giving the same answer. Hence even an adaptive
observer with unlimited such counts gets identical evidence. Every
previous live question also agrees because x3 came last. The observed
four-variable distinction is real. It cost seven *more* calls than the
local refit to recover this whole step. The direct comparator can also
use larger contexts, so the example establishes no advantage over it.

[FormalGen and Lean](Wicker.lean) checked cancellation for any omitted
coordinate and the gap of four for this expression. The [binding check](wicker_proof.py)
matches all 65,536 inputs to the sealed program and locks the statements.
The [witness search](wicker_witness.py) found this trade after scoring
among root predicates using learned inputs. The second population is a
mathematical counterexample, not another archived picture. No such
trade in this search was needed for the price or chain score.

## When a measured error helped twice

Source block 13 is switchyard_limits.py. The previously reconstructed
population came from thatch_proof.py. Step numbers start at zero. The
learner used an earlier error to predict bit 12, then used the error
of that prediction to predict bit 10.

| Learned link | Earlier exceptions | Extra mistakes on rehearsal after deletion | Counts with wire | Counts after refit |
|---|---:|---:|---:|---:|
| 8 → 12 | 108 | 1 | 89 | 95 |
| 12 → 14 | 154 | 9 | 129 | 132 |

Each intervention preserved the exact observed prefix and all rehearsal
data, excluded the earlier wire, any equivalent or complementary residual
and their descendants, and refit the best single two-input predictor.
These are separate interventions. Their differences cannot be added
as a measured joint saving. The instrument at step 8 was selected
before seeing the current block. Its residuals are pointwise Boolean
measurements inside the counter. No row-level answers were returned.
An unrestricted lookup rebuilt every sensor, in reverse physical row
order, at identical count cost. This is a restricted language dependency.
It does not establish a necessary chronology across all possible learners.

## What the score missed

After sealing, I derived an exact formula for the frozen bisection
procedure. A pool of occupied prefixes pays one root reading. Each
internal interval containing both correct and incorrect rows requires
one additional reading. All other intervals need none. Thus

    calls = 1 + number of mixed internal intervals.

An interval with every prediction wrong is just as cheap as one with
every prediction correct. Of 146 wire removals, 65 original predictors
made fewer mistakes than their replacements on the incoming data.
In **22 of those 65** the more accurate predictor required more calls.
The check recomputes the formula on every live step and local refit.

A prefix group containing both target values is mixed under either
prediction. Every ancestor is consequently mixed. An omniscient lookup
can orient all pure leaves identically and attain this lower bound.
That would cost 3,047 and 8,414 calls for these fixed trees. This is a
hindsight bound with access to the answers, never a competing policy.
The stronger next question is whether the learner can discover which
property of its own mistakes controls the cost, without us supplying
this formula as a feature or choosing the next test for it.

## Frozen costs and limits

| Method | Image calls | Source calls | Image model bytes | Source model bytes |
|---|---:|---:|---:|---:|
| Reused errors | 4,472 | 11,815 | 11,008 | 11,215 |
| Raw predictors | 4,420 | 11,746 | 10,861 | 11,127 |
| Zero predictor | 4,886 | 11,608 | 10,384 | 10,564 |
| Direct groups | 7,762 | 16,663 | 10,384 | 10,564 |
| Full prefix lookup | 4,864 | 12,109 | 65,649 | 147,902 |
| Lookup and raw fallback | 4,457 | 11,832 | 66,126 | 148,465 |

Each panel has 8,192 rows in 16 archived blocks. Model bytes sum compact
JSON programs including fit metadata. Each archived pool descriptor uses
four bytes for bounds plus two for the reply before base64. Membership
uses the agreed numeric prefix order from already recovered groups.
Per panel the live compiler fit 41,856 wire sets versus 11,136 for raw
or fallback. Lookup arms retained 6,712 image or 14,831 source entries.
Recording took 13.91 seconds elapsed including archive reads, design,
collection, transport and grading. CPU through seal was 3.84 seconds
and grading 3.29 seconds. Peak RSS was 600,580 KiB. Separate verification
and post hoc work excluded. No compute speedup claimed.

Plan b547dd876 and source 6986236ca preceded collection. The
[learner](wicker.py) chose input order, truth tables, wire reuse,
and conditional follow-ups under a supplied grammar and pooling rule.
I supplied the prior-block training schedule, mistake objective and
sensor operations. All strategies got the same order. The graph's
[decision result](../../../../_refactor/DECISION_PROBE.md) motivated
measuring the downstream job separately. [Chime](chime.md) was the
earlier aggregate interface. Go delegation could not start because
the automatic continuation lacked a registered managed scratch turn.
No other agent or alternative scratch route was used.

The [checker](verify_wicker.py) refit predictors separately and replayed
every request against the archive. The [driver](audit_wicker.py) reproduced
the sealed bytes, ledger and scores. Run each from this folder with
../../../../../../.venv-linux/bin/python -B -W error

* verify_wicker.py
* audit_wicker.py check
* wicker_witness.py
* wicker_proof.py

The persistent goal was checked active after the gate.
