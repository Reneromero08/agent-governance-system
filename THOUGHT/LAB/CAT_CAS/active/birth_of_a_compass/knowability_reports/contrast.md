# Two successive experiments without a complete explanation

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_contrast.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, universal control from incomplete experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim

Research-Gate: diagnostic constructive proof, two-link evidence and failed cost advantage

[Goal](GROWTH_TEST.md) · [Protocol](CONTRAST_TEST.md) cb94d53bf ·
[Learner](contrast.py), [independent checker](contrast_proof.py) and
[grader](audit_contrast.py) 57d13dd9c · [Sealed records](contrast_stream.jsonl)
· [Witnesses after scoring](contrast_witness.py)

Run `python3 -B audit_contrast.py check` then `python3 -B contrast_witness.py`
here. The first reproduces the complete ledger byte for byte, including
the programs, measured trace digests, rival examples and deletion tests.
The second checks two explicit alternative laws and a separate cyclic
counterexample. Requires NumPy with assertions enabled.

**38 of 72 boards reached complete control.** Ten solved boards had two
successive links where removing the earlier measurement capability
broke the later proof. Under the additional condition that no physical
route around the parent exists the longest chain was one. A direct
walk with the same compiler solved all the same boards, spending
31,008 readings against 68,274 there. The evidence supports composing
programs under uncertainty. It gives no cost advantage to this active
calibration policy.

## A change in what the learner could prove

On twelve-bit board 71 the first certified word was pulse 3. At read
629 the learner also certified 6. It then ran experiments under both
shifts. By read 691 it could issue the eight-pulse program

    2 3 2 6 2 3 2 6

to change the register by mask 366 without knowing the starting state.
The learner had measured primitive 2 at 36 distinct arguments. There
were still 33 free binary coefficients in its firing law, or 2^33
consistent laws under the contract. Two of them send register 1 to
1 and 367 respectively. They disagree on 2,048 of 4,096 starts. The
same eight-pulse word works on every start in both worlds. The checker
verified it for all compatible laws by linear elimination.

At read 841 the learner used this new control and 6 to certify a
22-pulse program for mask 125. Pulse 0 still had 45 free coefficients.
No additional random background move occurred between the two
certifications. The verified sequence is **3 → 2 → 0**. On this
board the learner eventually controlled all 4,096 states after visiting
493. The direct walk could fit every switch in 1,244 readings, against
4,671 for the active strategy to finish the entire board.

## What qualifies as a link

For each installation the verifier first tests the word by applying
the physical permutations at every start. It then rebuilds the still
possible switch rules from the evidence available before that word's
validation. Verification of a proposed word cannot teach the proof
that proposed it.

| Requirement on each successive pair | Longest path in links | Example board |
|---|---:|---:|
| Delete earlier primitive and break the word, also exclude its shift direction and defeat all substitute proofs in this grammar | 5 | 53 |
| Above, and removing the measurements made with that shift defeats all proofs even with the control still available | 2 | 71 |
| Physical necessity alone, no route to fire the child after banning the parent | 3 | 29 |
| Measurement and physical necessity together | 1 | 70 |

Each maximum also occurs on a completely solved board. The second
test removes direct uses of that shift in surveys of the child. It
retains even indirect evidence from other controllers. The checker
tries all linear combinations, including those exceeding the word cap.
There were 400 word and direction links, of which 100 also survived
the evidence test. Ten boards had paths of two measurement links,
22 had one, and 40 had none. This is dependence within the observed
record and supplied language. A new policy may reacquire the evidence
by another route, as the walk demonstrated. These are successive
acquisitions of controls, not modifications of the learning algorithm.

## Invariant behind the compiler

A pulse moves x to x + v g(x), with binary addition, a fixed unknown
mask v, and an unknown degree-at-most-two Boolean guard g invariant
under translation by v. Calibration starts at zero. The sensor returns
the full current register after each forward action. Deployment provides
no sensor. The task is to apply any requested change to any register.
The observed nonzero masks on these boards are independent. Verifying
the basis words everywhere proves the composed request by induction.

If we have a certified translation by t we can shift, apply a pulse and
shift back. This produces displacement v g(x+t). These programs can be
added because each individual guard ignores changes along v. A successful
program therefore needs a collection of shifts whose guard values sum to
one everywhere, simultaneously for every compatible g.

The learner uses the quadratic feature vector of x. Observed rows and
the invariance equations fix some combinations of its coefficients.
Eliminating those constraints leaves a known constant and a vector of
free coefficients at each x. A proof requires **every free part to
cancel and the remaining known part to equal one**. The checker uses
a different representation. It removes one coordinate by identifying
x with x+v, fits on the resulting quotient and tests raw shifted columns
at zero, singles and pairs. The remaining rank deficiency is exactly the
number of free coefficients in that representation.

For fixed x, g(x+t) is quadratic in the coordinates of t as well.
Shifts involving at most two earlier directions span all shift columns.
An equivalent basis uses the original guard, its first differences
(affine) and mixed second differences (constant). If g is nonconstant,
an odd number of translates retains its highest-degree term. This is
why a disproved constant needs only difference columns. The active
learner surveys pairs at one setting and singles at an affine basis,
skipping observations already forced. A random walk provides background
variation. Proposals are tested and reversed before integration.

I supplied this machinery, the degree assumption, shift language,
validation and budget. The learner got no parent graph, basis mixing,
guard tables, order, worked controller or signal to change stages.
It selected the actual surveys, cancellations, programs and successive
uses. One persistent instance ran per board. Transfer is to arbitrary
unseen settings on that board. This does not establish learning between
boards or autonomous invention of the compiler.

## Fresh boards and controls

The [previous preservation rule](switchyard.md) failed on every earlier
board. The new panel is separate. Each regime has six boards of each
size 6, 9 and 12. Ordered boards use at most two earlier latent inputs.
Dense boards allow quadratic dependence on all earlier inputs. Anchored
boards have two unconditionally moving switches and otherwise allow
cycles. Unrestricted boards have no such anchors.

| Regime | Live full | Unshifted replay full | Walk fit | Walk plus graph full | Walk plus same compiler full | All starts reachable |
|---|---:|---:|---:|---:|---:|---:|
| Ordered | 18 | 4 | 18 | 18 | 18 | 18 |
| Dense | 18 | 1 | 18 | 18 | 18 | 18 |
| Anchored | 2 | 1 | 14 | 0 | 2 | 13 |
| Unrestricted | 0 | 0 | 14 | 0 | 0 | 6 |

The unshifted replay gets all the background moves and unshifted
primitive probes recorded for inference, then compiles offline. It
excludes validation steps and the internals of survey programs. This
is a deletion control with the original sampling decisions, not a
separate planner at equal cost. It certified 146 directions. Bare
primitives offered 77 unconditional movements among 648 switches.
The live learner certified 371, with 140 at the time of unresolved
guard ambiguity. For 122 the unshifted prefix could not justify any
equivalent program in the grammar even given the earlier directions.
All 730,240 start and word pairs passed, including 609,959 pairs with
unvisited starts. Neither issued words nor partial controls were scored
as full control unless they covered the entire space.

The direct walk collected full degree-two feature rank for each switch,
then ran the [earlier graph construction](switchyard_limits.py) extended
to dense inputs and the new compiler separately. On all 64 full fits
the latter and the live learner recovered identical sets of directions.
The two extra full cyclic cases over dependency ordering were boards 8
and 34. A difference can be constant even if another parent is unknown.
For example, on board 8 pulse 5 depends on 3 and 4 by parity. Changing
4 flips the predicate regardless of 3. Waiting for both causes deadlock.

## Costs and walls

| Regime | Live forward reads | Direct forward reads | Live deployed pulses | Direct plus compiler deployed pulses |
|---|---:|---:|---:|---:|
| Ordered | 32,077 | 15,734 | 5,706 | 5,688 |
| Dense | 34,390 | 14,334 | 2,931 | 2,811 |
| Anchored | 417,246 | 414,508 | 402 | 402 |
| Unrestricted | 204,619 | 413,388 | 0 | 0 |

Each n-bit read costs one forward move. A full reverse traversal
checked restoration for each arm. Totals including undo were 1,376,664
and 1,715,928 moves. Six live and eight direct trials used all 100,000
forward moves. On the 64 walks reaching full rank, the matched reads
were 88,055 live versus 57,964 direct. On the 38 full solutions only
one live calibration used fewer readings. One deployment of each basis
word on those 38 cost 8,943 pulses live or 8,805 after direct fitting.
The graph method used 18,811 pulses across all its complete and partial
libraries. The deletion replay would use 3,212. No long word was rejected.
The longest installed live program took 268 pulses.

Live peaks were 777 stored library symbols, 948 independent response
rows, 32,404 cached switch arguments, 3,025 feature vectors and 99,985
logged observation events. Direct peaked at 948 independent rows and
3,004 feature vectors. Both arms used up to 100,000 pulse identifiers
for undo. These logical counts exclude Python object overhead. Record
time was 9.94 s elapsed and 9.90 s CPU, including 3.42 live, 2.21 walk
and its checks, 0.43 deletion replay and 3.23 independent audit. Replay
took 9.93 s elapsed and 9.92 s CPU. Process peak RSS was 420,704 and
60,112 KiB respectively. Post-score witness work is additional.

Seventeen boards had unreachable states. Another 17 were reachable
from zero but unresolved. The 28 closures concern this shift grammar
and the six budget stops prove no impossibility. Stop local tuning of
the active survey. The direct comparison defeats a cost advantage.

## After scoring, a way to start without a reliable initial control

This is my counterexample and proof, outside the scored learner.
On four bits a,b,c,d, use four involutions, named for the bit flipped.
Their guards are A = 1+b, B = c+d, C = b, D = a. None acts everywhere.
The shift compiler has nothing to start from. Yet these three words
all move along the a direction with different predicates.

| Word, read left to right | Predicate |
|---|---|
| A | 1+b |
| B A B | 1+b+c+d |
| C B A B C | 1+c+d |

Their sum is one. Concatenating gives an unconditional A control.
Sandwich twice with D to obtain unconditional D, then use D with B,
then B with C. Explicitly, if U changes the guard of P by one everywhere
and preserves P's target apart from its own restored shift, P U P U
fires P exactly once. The four word lengths are 9, 20, 42 and 86.
[The checker](contrast_witness.py) derived the first word and verified
all four on all 16 starts.

The generalization is to conjugate by any available permutation q
that maps v-pairs to v-pairs, even if q is conditional. For an
involution, q P q acts along v with predicate g(q(x)). Such predicates
can be combined by addition. Keep only independent functions and
propagate their images under each admissible q. Pullback is linear,
so the completed span contains every word generated by those individual
pair-preserving actions. The constant function belongs to that span
exactly when a universal v control exists in this grammar, ignoring
length. The dimension bound is 2^(n−1), potentially expensive. The
argument does not cover composite permutations that preserve pairs
only as a whole. The next test is whether the learner itself can
discover reliable actions from conditional ones on unfamiliar cycles.
