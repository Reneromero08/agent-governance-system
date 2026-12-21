# The Compass built a replacement for its training instrument

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_adjoint.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning reproducible instruments from action identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim

Research-Gate: diagnostic exact action identities, transfer and counterexamples

**All twelve final rules hold for the entire specified algebraic
families. Six of nine fresh devices fit the budget without the paired
meter. A simpler direct search solved all nine.** In the three losses
the learned rules were correct and executing them was too expensive.

[Goal](GROWTH_TEST.md) · [Protocol](ADJOINT_TEST.md) 968765cc3 ·
[Learner](adjoint.py) and [grader](audit_adjoint.py) 30757356b ·
[Ledger](adjoint_stream.jsonl) · [Symbolic check](adjoint_identity.py)

```sh
python3 -B audit_adjoint.py check
python3 -B adjoint_identity.py check
```

## What was autonomous

[Echo](echo.md) needed a matching reverse action for each command.
[Interference](interference.md) supplied a two-input sensor, which
can reverse its phase convention invisibly. Here one persistent
learner used that sensor during training. It constructed expressions
for adjoints from ordinary forward words. It then synthesized the
sensor's real metric using those expressions and just a return
lamp. The [previous learner](interference.py) ran unchanged with
that replacement. On fresh devices it selected its own reference
words, identified transitions and predicted returns.

I supplied the goal of finding adjoints, a language of real linear
combinations of words, algebraic search and memory rules, the virtual
sensor interface, family names, device sequence and when sensors were
available. No teacher supplied the generator orders, mixtures of
actions, programs, state counts or feedback about prediction errors.
The learner refit from accumulated physical observations. Rejection
on a meter-free device did not itself teach the new law. All grading
was external. One learned instrument was reused downstream. Rule
deletions test that dependency in this implementation. There is no
evidence here of a long chain of different autonomous inventions.

## A distinction that survives reversal

Write a state as a column. An ordinary word p prepares P s from source s.
The lamp returns h(p) = <s,P s>. The desired adjoint W of action A obeys

```text
<x,W y> = <A x,y> .
```

Both sides conjugate together. The real metric and the antisymmetric
part of the paired reading give the two equations without deciding a
phase convention. In particular, after removing the unequal input
power terms, the difference of swapped readings is twice the nonzero
odd coefficient times the imaginary part. Matching this channel works
with either sign and with a different scale in each training world.

Stack the observed forms and action models across devices. For each
candidate word retain its effect only if independent of earlier ones.
A dependency remains a dependency after prepending the same action
to every term by linearity. Thus an exhausted search without caps
covers the real algebra generated on the training representations.
It certifies the adjoint compressed to each reachable complex span.
An identity on an unseen action algebra needs independent justification.

For words x,y, reverse x and replace its letters by learned adjoints.
The resulting linear combination of lamp readings after y gives
<x,y>. The virtual sensor reports the squared length of x+y. Negative
squared lengths and inconsistent swapped readings stop the learner.
Exact transition images and source outputs prove all finite returns
by induction. If an image fails, the grader checks the joint reachable
space of predicted and physical states for an output discrepancy.

## From coincidental fits to identities

| Training dimension | J | L | R |
|---|---|---|---|
| 1 | none | none | none |
| 4 | 0,2,3 | 2,3 | 0,2 |
| 7 | all four | all four | all four |
| 9 | unchanged | unchanged | unchanged |

Entries identify which learned rules simplify to the exact adjoint as
formal expressions. All fitted rules agreed on their training spans.
After scalar training the three fresh dimension-five devices exposed
two asymmetries and one impossible length. All three were refused.
The next physical observations displaced the early fits. The number
of terms across the four R rules fell from 78 at dimension four to 32
at seven while satisfying strictly more device constraints.

The separate proof script expands each rule into hidden generators,
with U and V unitary, U cubed and V to the fourth equal to identity,
and H and K Hermitian. It cancels those powers and compares formal
coefficients without commuting letters. Equality proves each final
identity in arbitrary dimension for these assumptions. The script
uses knowledge withheld from the learner.

For example, L presents A = U+V and B = U-V. The program for A's
adjoint, with I the identity and juxtaposition denoting multiplication,
was

```text
-I + (AA + AB + BA + BB)/4 + (AAA + ABB + BAB + BBA)/4.
```

The quadratic part is U squared. The cubic part is U cubed plus V
cubed. Cancel I to get the desired U squared plus V cubed. This
nine-term representation is shorter than the supplied twelve-term
expansion of ((A+B)/2) squared plus ((A-B)/2) cubed. No minimality
claim. The learned version supported all three L deployments, while
the supplied expansion hit the cap twice.

## Costs and counterexamples

Original final devices only, three per family at dimensions 6, 8, 10.
The nine conjugate replays gave the same aggregate costs and outcomes
for each arm. They are paired checks, not nine independent successes.

| Arm | Exact | Other outcomes | Lamp | Physical pairs | Applications incl. rollback |
|---|---:|---|---:|---:|---:|
| Direct extension of tests | 9 | none | 7,690 | 0 | 74,126 |
| Physical meter retained | 9 | none | 585 | 18,060 | 161,208 |
| Learned virtual meter | 6 | 3 caps | 118,693 | 0 | 1,957,390 |
| Analytic programs | 4 | 5 caps | 149,429 | 0 | 2,623,746 |
| Individual powers | 3 | 6 missing | 3,996 | 0 | 51,590 |
| Echo | 0 | 9 contradictions | 130 | 0 | 418 |
| Erase rules | 0 | 9 missing | 18 | 0 | 18 |
| Remove one of four in turn | 0/36 | 36 missing | 696 | 0 | 3,706 |

Every single-rule cut reran from scratch. The virtual meter needs a
rule as soon as the learner tests the corresponding action, so the
cut is weak evidence of general necessity. The direct arm bypassed
the entire mechanism. The powers control reached its depth cap in
L and R during fitting. A missing program under a cap proves no
impossibility.

The twelve training encounters cost 504 lamp and 13,304 paired readings
and 116,344 applications. The learner proposed 447 operator columns
and kept 438 across repeated fits. The powers control shared physical
data and proposed 152, retaining 146. The final rules serialize to
60, 244 and 389 compact JSON bytes respectively, excluding the models
retained for refitting. The early transfer added seven lamp readings
and eight applications to the live arm. The nine final originals
made 14,389 virtual paired calls with 32,640 polynomial contributions.
Each R world exhausted 25,000 lamp readings after reaching real rank
twice its dimension. J used 3,984 lamp readings total. L used 39,709.
The ledger records each arm and the additional mirror costs separately.

**The direct alternative can be fooled even within J.** In a separate
post-census counterexample take V as a four-cycle and all other actions
as identity. Tests of length at most two see no return from V. Direct
extension closed at rank one after 21 readings and missed word 1111.
The learned V adjoint, V cubed, gave a rank-four certificate in 81
readings. This case was selected by proof, excluded from the nine.

**A training certificate cannot license arbitrary transfer.** For the
sink sending both coordinates to the second coordinate, ordinary word
combinations span I and the sink map. Their top-right entry is always
zero while the adjoint's is one. The learner exhausted that algebra
and found no rule. In contrast the scalar zero device taught four
zero adjoints. Applying them to the seven-cycle passed internal checks
and produced a wrong answer after five lamp readings. The first
discrepancy was 0000000. This echoes the [reset coverage failure](../../../../_refactor/handoffs/KBQA-20261221023415.md)
in a different sensor contract.

## What the expensive family suggests

In R the long parts of the learned expressions for actions 0 and 2
are identical. Subtraction leaves the original difference. The same
holds for 1 and 3. Both differences are their own adjoints. The
learner could solve for such combinations from its own rule table
and try building a spanning set from them. This would change which
actions it treats as primitives. Expanding the differences still costs
readings and the resulting span may be too small. Those are falsifiers
for a new mechanism. Stop tuning the present expansion.

## Reproducibility

The first recording stopped after six rows when the observer looked
for a cached single-port measurement on the wrong port. I corrected
the lookup and corresponding coefficient, preserving the recorded
prefix and the original search, budget and cases. The corrected
recording verified that prefix and appended the remaining rows.
Recording took 87.44 s wall and 87.41 s CPU. The full replay matched
all 34 rows byte for byte in 85.65 s wall and 85.63 s CPU. Both runs
peaked at 420,704 KiB process RSS including the generator, symbolic
arithmetic, controls and grading. The separate symbolic script checks
the expressions in the ledger and the four-cycle witness.
