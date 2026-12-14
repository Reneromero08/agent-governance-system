# What the Compass learned to ask when a reading can be wrong

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule

[Reader 22](RELIABILITY.md) could keep every explanation with up to
one disagreement. Its short questions no longer supported a single
claim on the earlier external panels. **Reader 23 learned an arithmetic
rule for choosing questions** from the resulting ambiguous futures.
It beat the continued inherited policy on both registered sizes. A
simple hand-designed rule matched it at seven and beat it at eight.

## What changed inside the reader

The [plan](INQUIRY_PLAN.md) was committed at 9fc6b27c8. Training
used only synthetic predictions of the reopened six-name system.
Every possible nonempty set can drive either one of two sensors.
A probe asks about a proper subset. One sensor reports overlap.
The other reports containment of the active set. Identify every
singleton or pair. A larger set remains a legal explanation even
when the task permits refusing it.

In its own [diagnostic](discover23.holo) the inherited questioning
policy yielded 84 correct and 160 wrong claims in 336 scheduled
small trials under the noiseless interpretation. The revised rule
declined all 336. The diagnostic recorded a specific collision.
Using recovered predictions, the learner simulated every response
branch and constructed a score over possible choices of question.
I supplied the features, arithmetic grammar, failure test, mutation
procedure, search budget, training objectives and weight writer.
No stored five-name solution, earlier tests or 157 failures entered fitting.

There were 72 programs in each search, including the same initial
rule. Mutation of leading candidates scored 2,408,407 prospective
questions, found seven programs solving all targets and selected the
lowest cost among those. Random search scored 2,459,646 questions
and missed one target with its best program. This is one fixed
search seed. The full six-name result is 42/42 target worlds on
every error schedule at eleven questions. Volume balancing got
29/42 and the direct conflict control 40/42. Independent enumeration
checked 539 leaves and 40,154 model evaluations.

### What the six bytes do

Each still-possible world casts six votes if clean, one after a
disagreement. For each candidate question, let T be the difference
between yes and no votes among targets and B the same difference
among larger possible sets. Minimize

    2 T² + 13 T B

and prefer smaller questions, then smaller numerical masks.
Equivalently, give eight points per weighted pair of disagreeing
targets and 26 per weighted disagreement between a target and a
larger set. Ignore disagreements solely between larger sets.
[Lean](FutureQuestions.lean) checked the algebra, the discrepancy
partition and a counting identity. A [separate calculation](meaning23.holo)
using literal sets selected the identical question at 538/538
development prefixes, including 516 ties in the primary score.

The old layout had 20 independent directions available for 36
requested coordinates at the measured Jacobian threshold 1e-10.
This rank depends on the actual prompts. It is not a universal
capacity bound. The supplied block extension added one attention
head, growing 24 channels to 28 and 4,681 parameters to 6,357.
Only 896 new-column coefficients could change during fitting.
[Reader 23](reader23.holo) contains the updated weights. A separate
[process](rule23.holo) decoded the program, detected 36 corruptions
and recovered the previous parameters exactly by projection.
The 1,408 responses at width 24 were unchanged. The original
[1,325](first23.holo) had maximum drift below 7e-16 on the widened
network. An initial attempt to load the vintage proof with a live
auditor failed before writing. The matching historical package
now evaluates those responses separately.

## Results after freezing

The 16 inputs were frozen under the SHA-256 of their ordered
`sha256sum` output before scoring, while a concurrent FormalGen
migration held the Git lock. That digest was
`b5612d13c4fbb81c4696ecbe76ac8ab2dd8df83fa7ac604e2337bba8d2eb6829`.
The files were checked against the digest and committed as 5bd163858
after scoring. The order is recorded in [the freeze check](freeze23.py).

Each entry counts small worlds solved on **every** allowed schedule.
A world includes the sensor identity. Both copies of a singleton
count even though the two sensors agree there. All nonempty sets
and both sensors were exercised. Each strategy faces no error and
each possible single fault time at the common cap. A late scheduled
error has no effect if stopped. Every answer uses the same guard.

| Strategy | 5 names, 10 questions | 7 names, 12 questions | 8 names, 13 questions |
| --- | ---: | ---: | ---: |
| Single fixed random order | 0/30 | 0/56 | 0/72 |
| Inherited then balance volume | 16/30 | 17/56 | 20/72 |
| Balance volume | 24/30 | 34/56 | 41/72 |
| Direct conflict score | 27/30 | 56/56 | 72/72 |
| Learned with uniform state weights | 15/30 | 18/56 | 24/72 |
| Learned | 29/30 | 56/56 | 62/72 |
| Earlier exact tree | 30/30 | — | — |

The direct control uses the remaining schedule imbalance to weight
states, with loss T² + 2 T B. The learned policy used 87,451
readings across 11,124 trials and evaluated 412,538 distinct
prefix-question combinations, 17,229,153 without sharing across
trials. The control used 87,294 readings. Neither issued a false
claim. The 2,423 learned leaves passed independent literal family
checks. Computing every question column against every possible
world is exponential in the number of names.

On 48 fresh external switch banks of nine to eleven names, 36 were
small. Both learned and direct strategies guaranteed all 36, versus
13 for continued inquiry and 17 for the ablation. Across all 768
in-contract schedules including the larger cases the learner got
580 right with 8,712 readings, the direct rule 577 with 8,390.
Neither was wrong. With the first two readings flipped the learner
made 33 wrong claims in 48 trials. This is outside its one-error
premise and rules out general reliability. These are cases from
an existing external generator and related schedules, not independent
discoveries across laws.

## Why all nine missed leaves matter

The following analysis came **after** scoring. In the [audit](why23.holo),
removing the size preference lost 15 rather than ten eight-name
targets. Removing the cross term lost 56. The last question alone
did not explain the problem. At the critical prefix on each missed
path, no next question followed by the same greedy continuation
could cover every remaining target.

In all nine cases, [direct reconstruction](union23.holo) found two
smaller targets A and B and their distinct union C. The
[current receipt](joint23.holo) rechecks the first result after an
ASCII-only change to the negative proof test in the Python driver.
For example,
take A = {2}, B = {3}, C = {2,3} on an overlap sensor. The two
smaller worlds already spent their one bad bit. The union has one
left. There are two questions left. There are 63 unused probes
distinguishing A from C and 63 distinguishing B from C. These
two sets of probes are disjoint.

For overlap, C gives the OR of the two replies. For containment,
it gives their AND. Thus C agrees with a child on the next bit.
It can copy that child through the remaining questions by spending
one discrepancy per step at most. Any guaranteed answer for that
child would be a wrong claim for C. This works against adaptive
questioning as well. [Lean](UnionTrap.lean) proves the implication
for arbitrary finite binary trees with k+1 questions left and k
possible errors for C. It assumes the union reply law and the stated
safety and target conditions. It does not prove that all errors
have this form.

All 53 individual pair tests at these nine prefixes passed. A finite
search found no joint solution at the remaining allowance. It found
one with exactly one more question on all nine, including the other
surviving explanations. Seven prefixes needed three questions instead
of two. Two needed two instead of one. This is a local lower bound.
Other strategies already solve the original games at the original cap.

## Replay and scope

Use the lab Python and Lean 4.35. Run `python -B freeze23.py`,
`python -B run_inquiry_again.py check`, `python -B why_open.py check`
and `python -B verify_union.py check`. The [score](score23.holo)
and diagnostic receipts are separate. The proofs are local FormalGen
kernel checks, outside the shared mechanism registry.

The experiment shows a learned decision procedure using its inherited
model. The new score did not create a sensor. The three-world argument
was supplied after analysis. The Compass has yet to identify that
obstruction and reconstruct its own search without an externally
suggested repair.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_inquiry_again.py check
hardware dependency: none
