# A conditional skill can create its own prerequisite

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_kindling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive control from conditional actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim

Research-Gate: diagnostic finite closure, intervention tests and counterexamples

[Persistent objective](GROWTH_TEST.md) · [Protocol](KINDLING_TEST.md)
479d84473 · [Learner](kindling.py), [checker](kindling_proof.py) and
[grader](audit_kindling.py) 0dd22bc42 · [Ledger](kindling_stream.jsonl)
· [Separate cycle proofs](kindling_cycles.py)

Run `python3 -B audit_kindling.py check` and `python3 -B kindling_cycles.py`
with NumPy here. The first replays the entire scored stream byte for
byte. The second summarizes it and proves additional facts about the
recorded boards. The first row is the earlier [sanity example](contrast.md)
and is excluded from every fresh tally.

**The learner produced complete open-loop control on six fresh boards
without a single unconditional starting switch.** The strongest simpler
arm solved three. A distinct two-link chain of necessary conditional
operations appeared on a partially controlled board. No such two-link
chain was established for the selected targets on fully solved boards.

## Where all 72 boards went

| Fresh boards | Count | Evidence |
|---|---:|---|
| Some requested settings unreachable | 55 | Exact graph traversal from zero |
| Complete control delivered in the frozen run | 6 | Every program tested at every starting state |
| Additional bounded programs derived after scoring | 4 | Independent construction and exhaustive simulation |
| Additional existence proofs only | 7 | Three-cycle generation, no length guarantee |

The last three rows account for all 17 boards whose full state spaces
were reachable. On these particular boards reachability and unrestricted
open-loop control agree. One does not generally imply the other.
For example, cyclically incrementing a two-bit register reaches all
states but cannot implement the permutation that flips only its low bit.
That example is outside this primitive contract.

The learner had the same request throughout. Produce a program for
every desired register change that works with the starting setting
hidden. During calibration each primitive returns the full visible
register. Each is a reversible binary translation controlled by a
quadratic predicate. The register is scrambled by an unknown invertible
linear map. A paid random walk from zero supplies evidence, with no
topology, controller examples or stages. The learner keeps every law
consistent with its interpolation rows implicitly and withholds synthesis
until full rank. Eighteen walks hit the cap. All eighteen devices lacked
complete physical reachability. The surviving feature deficiencies are
in the ledger. They are deficiencies in unconstrained quadratic fitting,
not a count of admissible reversible models.

## What grew and what I supplied

The learner infers the movement vectors from measured displacements.
It uses those vectors as coordinates. In direction i, represent a
conditional action by its firing predicate g. The condition ignores bit
i by reversibility. Two actions in the same direction compose by XOR of
their predicates. Start the space V_i with just its measured primitive.

Suppose a program P acts along i with predicate g, and Q along j with
predicate h. If h ignores bit i, then executing P Q P Q restores j and
acts on i with predicate

    h(x) · (g(x) + g(x + e_j)).

This follows by comparing the two visits to P. The two visits to Q
have the same result because it ignores changes in i and j. The key is
that **Q may still be conditional**. To find all such Q, take the kernel
of the difference along i on the current space V_j. Two previously
ineligible actions can become eligible together when their responses to
i cancel. The product above is bilinear. Taking all products of bases
of that kernel and the difference image of V_i spans all results of
the operation in one round. There is no need to enumerate all words.

The constant function one is an unconditional control. Each round uses
only the previous spaces. Equality of successive spaces certifies closure
for this grammar. A growing round increases total dimension by at least
one, with a ceiling of n times 2^(n−1). This finite algorithm remains
exponential in register width. I supplied the representation, algebra,
sampling, proof test and stopping rule. The learner discovered actual
directions, compatibility, intermediate predicates, cancellations and
word order. Its new programs were used to derive further programs on
the fitted model. No human intervened between rounds. It did not invent
the algebra or use the new controls to acquire the original calibration
samples. Each board used a fresh learner. Transfer was to unvisited
settings within the board.

## What the feedback controls rule out

All arms received the same paid walk. They could all expand the target
predicate spaces. Only the available changes of coordinates differed.

| Operator library | Any control | Full boards | Directions proved | Directions delivered | Pulses for one use each |
|---|---:|---:|---:|---:|---:|
| Original primitives | 11 | 0 | 30 | 30 | 2,423 |
| Primitives and recovered unconditional translations | 11 | 3 | 40 | 40 | 5,465 |
| All compatible conditional combinations | 15 | 6 | 61 | 58 | 9,757 |

The prior translation-only scheme has no first move on this panel.
On the 24 affine boards both feedback arms solved three. On 24 mixed
boards the recursive arm solved 11, 40 and 57 by index, while the
simpler feedback arm solved none. All three arms failed on all 24
dense boards. Board 37 reached full algebraic coverage but three
chosen derivations exceeded the storage or word bound. These are not
minimum word lengths. The learner keeps a single representation per
independent row and can lose shorter alternatives.

On board 11 the simpler feedback arm cannot synthesize even a first
translation. Its terminal predicate spaces have parity witnesses
21, 19, 7 and 16 as bit masks. For instance, every generated
direction-zero predicate has even parity across learned coordinate
states 0, 2 and 4. The constant one has odd parity there. The full
learner grew its ranks from (1,1,1,1) to (6,7,6,4) in six rounds.
Its first complete action appeared in round three. It emitted words
of lengths 67, 85, 85 and 484. No choice of longer words in the
weaker closed grammar could defeat those parity witnesses.

## Necessary discoveries versus alternative routes

An independent implementation used low pivots instead of high pivots,
coupled predicates and differences to compute kernels, and checked
equality of every space at every round. It replayed every stored
intermediate word and issued control against the hidden device at
all starts. It also checked a separating parity witness for every
missing constant.

For the deepest delivered target on each board, ties by lowest pulse,
the checker made 224 interventions. It removed one direction's new
predicates at one round, left the other discoveries intact and let
subsequent rounds find alternate routes. Credit requires the next
space to shrink and the selected terminal translation to miss its
original deadline. A stricter test let the new predicates remain as
targets and suppressed only their use as operators for the next wave.

* The longest ordinary chain had three links on board 33, all within
  direction 5. This was not full control.
* The longest operator chain had two links on board 9. Direction 0
  grew in round one, enabled direction 1 in round two and regained
  direction 0 as an unconditional 27-pulse program in round three.
  Both operator deletions separately broke the deadline. The board
  has only 14 reachable settings out of 16. It cannot be fully solved.
* Among the six full solutions the selected targets had a longest
  ordinary chain of one and no individually necessary operator link.
  Alternative routes or same-direction growth matter. Removing the
  whole conditional operator class still loses three complete boards.

These are interventions on derivability at a deadline. They are not
proofs of physical necessity, minimum time or self-modification.

## Cost and replay

The shared calibration record cost 1,824,052 forward pulses, 1,800,000
of them on the 18 incomplete walks. Complete fits cost 24,052 in total.
Each forward pulse supplied n bits and required one undo. Validating
the recursive arm from zero added 9,757 pulses and their inverses,
for 3,667,618 moves including calibration. The other arms paid their
respective deployment lengths again in reverse for validation. Every
one of 9,376 recursive start and word pairs passed, including 4,057
at unvisited calibration starts.

The full arm formed 387,585 basis products versus 15,379 for universal
feedback and 13,084 for primitive operators. Its peak basis stored
548 rows and peak word storage was 70,612 pulse identifiers. Across
3,153 retained basis rows, 63 had algebraic records but no stored
bounded word. Walk undo storage was at most 100,000 pulses. These
counts omit Python memory overhead and transient elimination tables.

Recording including the sanity case took 6.14 s elapsed and 6.10 s
CPU. The walk took 2.22 s CPU. Primitive, feedback and recursive
synthesis took 0.056, 0.060 and 0.420 s. Their checks and validations
took 0.315, 0.370 and 0.575 s. Deadline interventions took 1.97 s.
Replay took 6.09 s elapsed and CPU. Process high-water RSS readings
were 420,704 and 37,800 KiB. Witness work below is separate. There
is no speed or scaling claim.

## The larger wall, established after scoring

I found a more general route while looking for counterexamples. It was
not given to the learner. On board 10, every learned predicate space
stayed at rank one. Yet repeating the word 0 1 3 eight times cycles
displayed states 4, 10 and 13 and fixes every other state. This action
moves in multiple directions, so the learner's representation excludes
it as a single intermediate.

[The proof script](kindling_cycles.py) reconstructs the permutations
from the paid walk and checks them against the simulator. For the
unresolved reachable boards it inspects one sweep of the switches and
sweeps omitting one switch, raising each to powers that isolate cycles.
If two permutations move sets meeting in just one point, their
commutator is a three-cycle. The walk's own prefixes provide relabelings
to try for the second permutation. Powers are evaluated from cycle
lengths, without charging an enormous word as if the learner executed it.

Conjugate a three-cycle by all primitive words. To check whether the
supports connect the states, start by equating its three points. Whenever
two classes merge, require their images under each pulse to agree as
classes too. This computes the least invariant equivalence containing
the triple, exactly the connectivity of the conjugate supports.

Three-cycles on a connected family of triples generate every even
permutation. Start with one triple. If an adjoining triple meets the
old set in two points, conjugation by existing even permutations and
taking inverses gives cycles through any two old points and the new
one. These extend the alternating group to the larger set. If it
meets in one point, conjugate to obtain a second old point with the
same two new points. Composing one such cycle with the inverse of
the other gives a triple with two old points. Add the two new points
in succession. This proves the claim by induction. Each nonzero
translation on n bits is an even permutation for n at least two,
being 2^(n−1) disjoint transpositions.

On 10 and 21 I transported the seed through all 560 unordered triples
and paired swaps into products of two oriented three-cycles. Word
lengths were 348–360 and 806–828. For 12 and 33 I identified subsets
of three and four coordinates independent of the remaining leaves,
verified independence on every start and applied the construction
inside that subsystem. Board 12 uses (0 2) twice. Board 33 uses
the first 51 walk pulses projected to the subsystem, cancelling adjacent
repeats and repeating the result four times. The other coordinates
already had certified controls. All four additional libraries passed
exhaustive full-state replay within the per-word bound. They are
post-score constructions, not extra successes for the learner.

On 37, 41, 43, 45, 67, 69 and 72 this proves existence only. Some
seed descriptions alone expand to more than 250,000 actions. The
direct result suggests a larger target for the next learner. Can it
detect that its fixed-direction language is closed and invent a
different representation of movement, while retaining a realistic
cost bound on the programs it produces?
