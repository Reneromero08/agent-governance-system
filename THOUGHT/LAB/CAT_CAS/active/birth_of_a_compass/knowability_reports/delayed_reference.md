# What must survive until the next instrument arrives?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B delayed_reference.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, derive a sensor from a memory obstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite decision problem with atomic readings and no hardware claim

Research-Gate: diagnostic finite theorem and counterexamples only

The [Geometry of Knowability](THE_GEOMETRY_OF_KNOWABILITY.md) asks how
a map of ignorance could generate the next instrument. The Catalytic
Singularity asks what must survive a revision of the observer. Here is a
case where a perfect account of what each future meter will say loses
everything needed to act. The missing object is a relationship.

## The four switches again

Choose one of the 16 corners uniformly. Let x0,x1,x2,x3 be the bits for
2,3,5,7. The target is x0. Each early query toggles a pair, compares the
unsigned ratio with the product of the two primes and restores the original
corner. The returned bit is 0 for agreement and 1 for disagreement. This
uses the [divisor experiment](../studies/geometry/divisor_tesseract/README.md). We introduce
a new deadline. Keep one bit, then a uniform independent J in {1,2,3}
arrives with a signed reading of xJ. Guess x0. No more queries.

Write rj = x0 XOR xj. The three r bits are independent fair bits.
Even given all three, x0 is fair. For every specified J, xJ is also
fair. Yet the joint law of (x0,xJ) is concentrated on agreement or
disagreement according to rJ. **A record of how two unknowns relate can
be worth keeping even when neither marginal belief changes at all.**

### Derive the instrument before searching

With a stored message, guessing x0 is predicting rJ and combining it
with xJ. Indeed xJ is independent of the entire r vector for fixed J,
so even an arbitrary decoder gains nothing by using xJ to randomize
the predicted relation. Each of two messages therefore specifies a
three-bit reconstruction. Send the nearer one in Hamming distance.

If the reconstructions differ in d positions, start at 3/2 expected
errors and subtract half the expected absolute sum of d independent
fair signs. For d = 0,1,2,3 the resulting accuracies are 1/2, 2/3,
2/3 and 3/4. Only antipodes attain 3/4. After flipping fixed input bits,
every optimum is majority. No ties occur. A random strategy is a mixture
of deterministic ones and cannot raise the ceiling.

Now ask what it takes to *produce* majority. After the first two r bits,
the remaining function is constant zero, copy the last bit, or constant
one. These are three different instructions. Two register states must
confuse two of them. A nonoptimal code loses at least one of 24 equally
likely relation/index decisions, so the limit is 17/24. Compute
(r1 OR r2) AND r3 to attain it. This proves the bound even with arbitrary
time-dependent updates in the fixed order.

**Change the question to match the register.** Two instructions already
settle the answer. They both say to use r1. The third says to use r3.
Ask only which instruction to execute, deferring the value until needed.

1. Compare 3 with 5. This gives r1 XOR r2 because the common x0 cancels.
2. If they agree compare 2 with 3. Otherwise compare 2 with 7.
3. Overwrite the branch bit with that answer. Later return it XOR xJ.

This is a constructive way to derive a measurement. Pull the branch
condition back into the available sensor language. It happens to be one
legal reading. An interface offering only the three original comparisons
would not supply this branch in a single query.

| Interface | Correct decisions out of 48 |
|---|---:|
| Keep only present confidence in x0 | 24 |
| Any two fixed pair probes, arbitrary one-bit summary | 32 |
| Three fixed star probes, one bit live throughout | 34 |
| Two adaptive pair probes, one bit live throughout | 36 |
| All three relations available together, one bit retained | 36 |
| All three relations retained | 48 |

[Exact check](delayed_reference.py) evaluates the 16 corners and three
late ports. It checks all 256 encoders and 1,024 clocked binary streaming
tables, optimizing every terminal decision directly by its majority label.
It also checks 576 fixed two-probe tables and 216 adaptive choices that
store the second reply. The batch bound covers other adaptive encoders.
Eight optimal one-bit encoders all have layer widths 1,2,3,2 in star order.

The bit budget counts variable state between atomic queries. The fixed
clock, action wiring, original world, restoration inside the pair oracle
and terminal input are external. No transcript, timing signal, readable
query address or mutable scratch survives a call. This is a logical width
result. It says nothing about the physical cost of the router or whether
restoration is catalytic. Revealing J early permits perfect one-bit recall.
Replacing the final sign with independent noise destroys all benefit.

## The principle and its limits

Fix a horizon, resources, legal interventions, and the tasks the observer
must preserve. For each history keep the joint laws of each accessible
future transcript **and the task variable**, including observable costs
and failures. Compare the same continuation rule from either history.
Different legal menus count as a difference. Pull a question back one
step by asking what would have to agree before each action and possible
reply. Include positive-probability branches and the remaining budget.

Equality of all these laws is sufficient for the same decision risks.
With a menu closed under continuation, conditioning on any shared
positive-probability reply gives equality for the remaining experiment.
A difference is witnessed by a specific experiment and event. It need
not change the best action. If the reward always favors the same action,
all these distinctions can be worthless. [Reader 86](../self_expanding_compass/recursive_semiosis/REPORT86.md)
asks when common decisions survive compression. At fixed horizon a given
deterministic code needs exactly as many live states at a layer as distinct
functions of the remaining input. Different functions have a separating
suffix. Equal ones admit the same next transition. This is the principle
used twice above, first to find the obstruction and then to design around it.

For an arbitrary menu of future binary parity requests on a uniform
relative frame, with independent signed side information as above, exact
memory is the rank of the requested rows in bits. Frames may merge exactly
when their difference annihilates every row. Store a basis to attain the
bound. A new row outside that span splits an old class. If the original
frame is gone, software alone cannot recover the lost distinction.
If any future question whatsoever is allowed, exact preservation can
require the whole history. The canon's boundary expansion therefore
needs a commitment about which future uses matter or a way to reacquire data.

## Where the other evidence fits

- [Reader 90](../self_expanding_compass/recursive_semiosis/REPORT90.md)
  showed why current risk fails. On 901000, histories 001 and 010 have
  risk .07 now, then .07 and .43 after either reply. The delayed-reference
  example goes further. Even the laws of *all* future raw readings agree.
  Their relation to the target differs.
- [Reader 71](../self_expanding_compass/discovering_the_phase_law/REPORT.md)
  supplies a phase version. Write z = exp(2πit/q), with shared unit drift u.
  Dividing z^k u by zu gives z^(k−1). A shift s is invisible precisely when
  (k−1)s is zero modulo q. On four phases k=3 leaves a half-turn invisible,
  while k=2 separates all shifts. If the two drifts are independently
  uniform the ratio loses the signal. The sign experiment is the two-phase
  case of common-factor cancellation. Majority itself is nonlinear in bits.
  Relative phase explains the branch probe, not the whole decision theory.
- The Peirce notes in The Unified Architecture of Space, Logic, and Inquiry
  motivate proposing a new relation, deriving a prediction, and checking it.
  Here an observation becomes an instruction for another observation.
  The gauge proposal in Mathematical Semiotics motivates checking common
  changes of frame. Neither analogy proves a universal theory of cognition.
- [Independent alignment replay](../../../../_refactor/handoffs/BOARD-20261214050510.md)
  kept local overlap perfect while paired retrieval changed from 218 to 2.
  [Hypercube replay](../../../../_refactor/handoffs/KBQA-20261220101459.md)
  recovered decisions but lost every direct timing comparison. Check the
  relation at the point of use and separately account for implementing it.

## What would count as endogenous invention?

The human-directed analysis supplied the game, majority argument and
router. OpenCode Go DeepSeek Flash challenged the assumptions and proof.
The checker verifies a construction. The Compass did not invent it.

A decisive future autonomy test would give the learner an anonymous legal
sensor interface and a failed fixed-order program. Require it to exhibit
two merged prefixes and their separating continuation, derive a legal
branch test, and transfer the resulting program to relabeled instruments
with one live bit and two queries. Include a star-only menu with all cross-pairs
removed and require an impossibility witness there. Score the entire
construction and deployment against direct compilation. No new tuning
round or autonomous learning claim follows from this proof.
