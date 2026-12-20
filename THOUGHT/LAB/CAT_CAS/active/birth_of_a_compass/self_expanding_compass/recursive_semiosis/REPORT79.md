# Reader 79 | A unique explanation can still be wrong

FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run79.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer predictive relations and design a follow-up probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: diagnostic stopped on interaction margin

[Protocol at deb6e31b6](protocol79.md) · [Result](../../../../../_research/gates/compass-semiosis/002.result.json) · [Paired totals](pairs79.json) · [Full counts](counts79.json) · [Plans](plans79.json)

Reader 78 knew that buttons corresponded one to one. Here six lamps
respond to eight anonymous bits. I supplied a preference for the fewest
inputs and a rule for choosing informative states. I supplied no wiring,
arity, Boolean expression, generator label or true support to the learner.
It inferred sets of input bits and partial truth tables, picked one further
calibration state from 176, then selected a lamp and polarity for each unseen
pair. This changes the task. Scores cannot be compared across readers.

## Where simplicity broke

On seed 791000 lamp 4 the only smallest fit kept bits 2 and 7 (mask 132,
zero-based). Calibration state 7 and unseen state 46 both project to 4.
The actual responses are 0 and 1. That is an explicit contradiction to
the inferred rule. Across the two main banks, 76 of 79 failed decisions
used a lamp with a unique smallest fit. This is a count among failures,
not an estimate that uniqueness causes errors.

### Which inputs are forced?

For any pair of rows with different outputs, form the set of coordinates
where they differ. A support fits exactly when it intersects every such
set. Necessity follows from equal projected rows requiring the same output.
Sufficiency follows by assigning each observed projection its common value.
This works for arbitrary finite alphabets and deterministic observations.

A coordinate is in **every** fitting support iff two observed rows differ
only there and disagree on the output. Without that witness, keeping every
other coordinate is itself a fit. This separates necessity from preference
for a small description. [The post-run audit](limits79.py) checked each
of 4,608 coordinate positions against deletion of just that coordinate.
Only 356 of the 1,001 true input dependencies in the two primary banks
were forced this way. Absent witnesses give no license to delete an input.

[FormalGen](certify79.py) verified [two Lean statements](Witness.lean)
with two changed statements rejected. The first gives the disagreement
equivalence for an abstract agreement predicate. The second constructs
a different Boolean function agreeing on training and disagreeing on
an unseen state. Both use propext, Classical.choice and Quot.sound.
The coordinate corollary above is a paper argument. The Python system
and its empirical performance are outside the proofs.

## What happened on unseen states?

Each bank has 32 synthetic scenes with 32 disjoint pairs per scene.
One point requires correct identification under both possible starts.
Any wrong release costs one point. Abstaining scores zero. The two
primary banks have unknown low arity. Interaction lamps are parities.
Dense random tables are a preregistered stress test.

| Bank | Unique correct input sets / 192 | Correct pairs | Failed | Skipped | Net | Strongest rival | No extra row |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arbitrary | 124 | 810 | 74 | 140 | 736 | 715 | 653 |
| Interaction | 184 | 961 | 5 | 58 | 956 | 946 | 929 |
| Dense stress | 0 | 112 | 397 | 515 | −285 | −262 | −240 |

The 308 exact input sets include 81 whose projected calibration records
still lack entries. Only 227 also covered their complete truth table.
The learner refits after the purchase. On the two primary banks it
changed 154 and 127 decisions relative to erasure, including abstentions.
Reversing training order changed zero plans, a weak set invariance check.
Cycling labels before the new purchase scored −211 and −219.
The indistinguishable opposite-completion pair drew an abstention.
Dense stress lost 45 points to erasure. A system that always abstained
would beat every tested strategy there.

The [direct solver](direct79.py) exhausted projected dictionaries in order
of cardinality, keeping ties. It won among four rivals in both primary
banks. With the same calibration data its supports matched the witness
algorithm exactly. The measured difference comes from selecting which
row to buy. Direct sampling maximizes the number of uncertain lamps.
[Reader 79](reader79.py) maximizes the worst remaining coverage summed
over lamps, allowing unobserved cells either answer. This criterion
assumes at least one current minimum model per lamp survives. Reality
can violate that assumption. An independent union-of-possibilities
[audit](audit79.py) checked all acquisition maxima and final choices.
Only 14 and 5 of 32 maxima respectively were unique. Pool order resolved
ties. The two policies bought different rows on 22 and 15 scenes.

The net differences +21 and +10 missed the required +20 in **each**
bank. Stop local tuning. These are exact finite totals with shared
calibration inside each scene, with no statistical claim beyond them.
The raw solver could implement the same query rule. The budget covers
observations, not equal CPU time. No evidence of a computational advantage.

## Replay and responsibility

Use the AGS Linux environment and Lean 4.35.0 in this directory.

    python -B run79.py check
    python -B audit79.py
    python -B limits79.py
    python -B certify79.py

The [harness](run79.py) calls the learner on 16 eight-bit rows with six
replies each and buys one further six-bit row per scene. Target pairs
are withheld until after reloading the fitted supports. The harness
materializes the world, so separation is by function arguments and
auditable code, not an adversarial sandbox. The candidate and rivals
can each inspect 176 prospective states, up to 256 distinct masks per
lamp per fit and one terminal lamp per start. The candidate uses up to
256-bit prediction sets per polarity per model, a shared cache of cells
and a disagreement frontier. Direct controls use raw dictionaries,
Hamming distance and Gini trees. Data generation, imports, controls,
register, grading and serialization took 131.59 seconds total and
518,168 KiB peak RSS on the recording run. Combined independent acquisition audit and byte replay took 105.57 seconds.

The Reader 78 register carried learned masks in sixteen nibble pages
through [relations79.holo](relations79.holo), 54,080 bytes with inherited
deltas and address metadata. It processed 1,060,992 raw page bytes,
4,084 new delta characters, and checked 130 old pages on restart.
The planner rereads calibration records for response values. EIGEN_BUDDY
transports masks. I wrote the induction and acquisition procedures.
Reader 77's classifier is not used in these new decisions. No new neural
training or autonomous invention of the simplicity preference is claimed.

Nine OpenCode Go deepseek-v4.1-flash workers explored, drafted and reviewed
in groups of three with no helpers. I checked the missing-cell semantics,
added independent query and tie checks and kept all dense failures.
The rival policies share one purchased row and the candidate buys its own,
all from the same allowed pool. Neither sees target outcomes before planning.

The open question is whether an observer can identify a variable it has
prematurely discarded by actively trying to contradict its own prediction.
That requires a different acquisition objective and fresh data.
