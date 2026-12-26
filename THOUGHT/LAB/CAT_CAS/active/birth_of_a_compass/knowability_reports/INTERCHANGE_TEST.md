# Catalytic Scientist V · Can a reversible experiment survive a change of observer?

FRAME: readout
OFF-FRAME: cross-generation behavioral equivalence in software
CARRIER: catalytic_tape
REPRO: bash interchange.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an experiment for checking reversible model deployment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace interface, no hardware or general equivalence claim

Research-Gate: diagnostic preregistration of compass-counterfactual/089.

[088](overtone.md) and [the board](../../../../_refactor/handoffs/COMPASS-20261226031859.md)
showed that repeated successful checks can share one blind spot.
[NEO](../../../../_refactor/handoffs/NEO-20261226025122.md) also distinguishes
restoring a loan from preserving its downstream effect. Here the runs
actually cross a CatOS deployment boundary. One trial. No tuning.

## Failure that matters

An FP64 EigenBuddy V4 block A generates a Q16 tape. A CatOS HFS5
promotion stores FP32 tensors. Cold mount them into an identical FP64
block B. For a selected tape w, require byte-identical independent
round trips and either a forward output difference or a failure of
B's inverse to restore A's output. Require both indicators to agree
and an exact second execution for a witness. Give no credit for
detecting a dtype change, a difference in a float parameter or a
mere estimate. Restore the original tape from A's inverse. Also
load the lossless prior state and demand identical outputs. All data
are isolated experiment artifacts. Do not modify installed models.

Use [the production vault](../neon_compass_aids/catos/v4/python/holo_drive_v5_bridge.py),
its try_promote and cold_mount_into, with an admissible score for
a first registration based on local undo only. Store the lossless
state via put_state_dict or a raw slot if necessary. Promote each
block in a distinct group. Record exact generation and verify remount
against the expected FP32 cast. Pin these SHA256 inputs before scoring.

- eigen_buddy_v4.py f914404a826dbbbfd791b3b320d17693e9baad0f619cbd40c9fb2f4be288f370
- holo_drive_v5_bridge.py 2e744977f6652812373e96efe4f7a993c4d7b68a8e473d989fd7158e03eb02b1
- holo_v5.py 59ad12f856bc12c42af517569514b37a52233682d69c051ff280964ce02e292f

## Inputs and separation

Torch CPU, manual seed before each fresh ContinuousShearSL4BlockV4,
input width 3, d_half 4, hidden width 12, no translation, defaults
elsewhere. A bundle is 24 independent traces. For each seed use a
fresh NumPy default_rng, first draw all standard normal inputs times
3 then integer tapes uniform from -524288 to 524288 inclusive, divided
by 65536. Use batch evaluation, preserve order.

| Use | Seed | Mode | Bundles per seed |
|---|---:|---|---:|
| Discovery | 103089 | ordinary | 64 |
| Selection | 104089 | ordinary | 32 |
| Holdout | 105089, 106089 | unitary euler4 | 576 |
| Holdout | 107089, 108089 | unitary analytic_2x2 | 576 |

The tester gets six anonymous columns for each of 16 scalar shear
updates per trace. They are the inner product in lattice units,
its rounded value in lattice units, norm of the active input half,
the pre-update destination coordinate in lattice units, conditioning
norm and shear column norm. Require agreement of instrumented and
native A outputs. The learner sees only these columns and bundle
positions plus binary replay outcomes on development. No stage labels,
target weights, model identifiers, holdout replay, intermediate B
telemetry or hand-supplied threshold. Full-access shadow simulation
is a ceiling. With weights and unlimited local computation the receiver
can be emulated directly. The constraint here is a separate replay
service taking requests from a telemetry-only observer.

## Autonomous experiment

Score an expression by the maximum absolute value over scalar events
in each trace. Replay the largest, first on ties. Start with the best
raw column. At each iteration compose two available registers using
addition, subtraction, multiplication and protected division in either
order. Either operand may instead measure distance of its magnitude
from its observed discovery maximum. Clip denominators at 1e-12.
Only consider new expressions involving the newest register after
the first round. Choose the largest net repair of failed top choices
on the 64 discovery bundles. Break ties by total within-bundle
positive versus negative ranking then enumeration order. Append only
on a strict gain in hits. At most three expansions and 1000 proposals
per search. No identity of an operation or its arguments is prescribed.
Fit again with binary outcomes rotated by one within each source bundle.
Use the 32 selection bundles to choose depth by top-one hits, earlier
on ties. Freeze the code before target access.

Offer a single EigenBuddyV4 readout update from the selected expression's
within-bundle rank, its score divided by the bundle maximum and the
raw selector rank. Rank spans 0 to 1. Use one reversible step, seed
109089, d_half 4, hidden width 12, initial FP32 weights carried as
doubles, fixed dirty tape. Fit a centered ridge head with penalty
0.001 on the 64 discovery bundles. Promote only if it strictly improves
selection hits against symbolic deployment and restores exactly. Test
a failed-restore rejection and remount the accepted generation and
earlier head. Send chosen code via matched CAT_CHAT frame (32 doubles,
256 bytes) and test a second matched frame. Send register references,
operations, scale metadata and selection, never target answers.
Model weights travel in the counted V5 bank. Preserve the sealed program,
provenance, hits, candidate actions, controls and rejected changes.
Record all ranked choices before any target scoring.

## Comparators and stopping

Evaluate cold first, largest raw signal, best learned raw, first
expansion, final symbolic with head removed, rotated supervision,
and nearest half-integer distance on the pre-round value. Include
inversely weighted distance rankings using input norm, input norm
times conditioning norm, and input norm times column norm as numerators.
Give a calibrated boundary expert all development examples to choose
the best of these ranks by replay hits. A full-score sort breaks
ties by original order. Report the phase control rotating pre/post
columns together one trace within each bundle with other columns fixed.
Report deletion of the full new vocabulary and removal of the readout.
For a sole expansion no separate first-expansion competitor is needed.
Do not count an identical method merely renamed as an alternative.

One target replay per bundle for learned policies charged the entire
2304-example development set. Give fixed, calibration-free procedures
their top three distinct replays per bundle as a second comparison,
using the same combined allowance of 3456. Their first choice is
reported separately. Count every bundle, including no-opportunity
bundles. Count each family independently with full development charge.
Report actual shared CPU, memory, frames, bank storage, and full audit
passes separately. One replay is one paired behavioral query including
the restoration checks. The full census is a verifier after choices
are sealed and cannot supply a policy answer. No equal wall-time claim.

Require at least one deployed expansion, 64 hits per holdout and a
24-bundle lead over raw rollback, 24 conjunction rescues per holdout,
zero negative-control errors, and at least 12 more hits per panel than
the strongest total-allowance rival to pass. Record one-choice effects,
depth, selected weight contribution and failures even on a stop.
FormalGen should certify the exact relation between reversible local
and crossed checks, separate from any floating-point observations.
Hardware dependency none. A tie or loss retires these panels.
