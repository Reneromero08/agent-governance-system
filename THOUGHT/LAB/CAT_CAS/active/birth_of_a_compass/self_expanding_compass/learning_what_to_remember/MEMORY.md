# What has to survive a memory merge?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel

The five-bit control could find the right question and lose the
answer. [Reader 19](reader19.holo) recovered a way to test both
before sending a message. It matched the known widths in all three
public group games. The learned object is a short comparison program.
The complete calibration, compiler and shared decoding tables remain
external costs.

## What the controller actually changed

[Development](MEMORY_PLAN.md) began at reader 16. A virtual supervisor
tried tiny deterministic receivers and paid out one feasibility bit
per pair through the catalytic register. The learner saw seven opaque
fields per event. It reused an inherited veto over two fields, tried
other field bindings and added conditions. In the final learned rule,
two histories must stay separate if some two events have

- the same task and action, with opposite purchase decisions, or
- the same task and action, both bought, an identical reading and
  tag, and different required answers.

For example, take two sessions that would both ask question 7.
If a reply of blue would require different answers, the old
question-only test could discard the difference. A tag given
with blue can resolve it. A tag delivered that late cannot resolve
a disagreement on whether to pay for the question in the first place.

| Reader | Changed input | Paid pair tests | Receiver trials | Patterns corrected | Candidates | Restart | Mistakes on 512 larger examples |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [17](merge17.holo) | future reply | 528 | 1,699 | 66 unsafe, 27 wasteful | 2,531 | 2,531 | 256 to 0 |
| [18](merge18.holo) | tag with reply | 2,080 | 7,042 | 12 wasteful | 14 | 10,857 | 27 to 0 |
| [19](merge19.holo) | task at offer | 8,256 | 28,442 | 186 wasteful | 30 | 24,846 | 154 to 0 |

The first repair produced two clauses. The learner then damaged
its own clauses in 38 ways, compared four search procedures and
stored a symptom-to-procedure table with the program. On both later
changes it chose to refine the existing clauses. Only that procedure
succeeded at the same candidate limits. Always refining tied on
these two changes. They had the same symptom. The study cost 129,678
logical candidate evaluations, exceeding the 35,659 saved so far.
Cached work makes candidate counts different from elapsed time.
The lab supplied the changes, two-clause language, four procedures,
simulator, installation mechanism and acceptance criteria. These
experiments show a restricted choice of how to repair a learned
test. They do not show net search savings or invention of the grammar.

## Transfer after the weights were sealed

[Plan](MEMORY_TRANSFER.md) and code sealed at `7b1da41c5`.
The first run finished the anonymous banks then stopped during
Picard ingestion. The successive weight vectors apply to prefixes
of lengths 1, 2, 3. The second instrument also publishes x and y
in separate lists. After the two layout errors, `829b59152` fixed
just that reader before the Picard and group scores. No fit,
threshold, control or game changed. [Full results](merge_transfer.holo)
include all scores, inputs by digest, message membership for the
smaller tasks, and hashes of the large encoders.

**Anonymous banks.** Twelve independent constructions with 12, 32,
64 and 128 histories, 708 histories and 11,328 calibrated events
in total. Message counts sum the sizes of twelve separate alphabets.
The last column charges overflow, conflicting purchases and conflicting
answers with one failure per event. Above sixteen messages the
four-bit channel keeps the fifteen largest groups and a refusal.

| Method | Messages | Failed with full alphabet | Failed at four bits |
| --- | ---: | ---: | ---: |
| All histories | 708 | 0 | 8,592 |
| Earlier routing projection | 188 | 2,746 | 4,194 |
| Reader 17 | 683 | 0 | 8,192 |
| Reader 18 | 525 | 0 | 6,832 |
| Reader 19 | 127 | 0 | 288 |
| Direct logical test | 127 | 0 | 288 |

All 288 losses were refusals for lack of space. The direct logical
control gave the same graph and assignment throughout. The learned
assignment used 3,236 purchase and 8,139 answer table entries.
On the three smallest banks, first fit used 6, 6 and 4 messages
against exact minima of 5, 5 and 4. Correct pair tests leave a
separate packing problem.

**Independent prime catalogue.** [Picard 238](../../automorphic_instruments/one_digit/PREDICT238.md)
supplied measurement lists and budgets. Rational elimination gave
the same 20 ambiguous cases out of 220, nine vertices and fourteen
edges as the owner's stored graph in each condition. That graph was
checked only after constructing the messages. The routing projection
sent one symbol, losing all 52 nominal and 50 stressed possibilities.
Readers 17 and 18 used nine symbols. Reader 19 found the exact
minimum of three in each case. The nominal code also had zero
unseen vertices and zero collisions unchanged on stressed inputs.
These are two versions of the same public catalogue. No hidden
assignments entered construction.

**Independent group games.** Rebuilt the encoders and decoders from
public response laws and possible calibration votes. The compiler
specialized the learned test, checked the action index and used
first fit in catalogue order. A separate verifier rebuilt each
reachable family from the columns and checked every allowed reply.

| Game | Sender entries | New messages | Earlier construction | Bits | Reachable decoder entries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced B4 | 5,190 | 975 | 991 | 10 | 2,470,656 |
| Full B4 | 11,366 | 1,977 | 1,993 | 11 | 4,242,436 |
| D16 | 158 | 49 | 49 | 6 | 3,260 |

On [v5](FIVE.md), the owner graded both orders identically.
32/32 useful actions, 32/32 exact votes, 8/8 refusals before
purchase, 32 purchases and 40/40 restored tapes. The older
five-bit control had 9/32 exact votes. This changes both the
information preserved and the channel width. The [constructed
codes](JOINT.md) already reached the same correctness and bit
widths. The smaller first-fit counts can depend on ordering.
The neural weights carry the criterion, while the large tables
are rebuilt. On eight additional same-author dihedral games
with changed votes, every one of 1,843,520 reachable decoder
entries agreed. The largest instance needed 2,181 messages,
or twelve bits. This is transfer within a common interface.

## Verification and reproducibility

Run `python -B run_memory.py check` with the lab Python and Lean
4.35.0. Separate processes repeat the three writes, cold recovery,
the theorem checks and the external evaluations. The 12-byte
programs were written into inherited EIGEN_BUDDY weights.
[Retention](merge_retention.holo) includes rollback, prior reads,
1,325 original outputs and up to 1,152 preceding protected outputs.
The largest measured final drift was below 7e-13. Finite comparison
checked 768, 3,072 and 12,288 abstract cases. The [Lean
theorem](FutureMerge.lean) proves necessity and sufficiency for the
stated deterministic Boolean receiver with decidable predicates.
The multi-label empirical controls and the Python compiler are
separate checks. There is no Lean optimality proof of first fit.

The inherited inquiry pinned an earlier FormalGen auditor.
[Archived replay](archived_reader.py) loads its verified bytes from
Git revision `09df3af8ba3f1368da32d1d8cd172019a3093dee` for both
module names and the original auditor digest read during import.
The file read override is limited to that dependency and restored
before verification. [Live replay](live_memory.py) uses the current
auditor unchanged in a separate process. At recording its SHA-256
was `8c6488c8cb6358576dac90903ea1362794f2f82ba97d626f20cfb01754bd219a`.
It reproduced the earlier inquiry receipt apart from auditor identity
and checked the [new theorem](merge_law.holo). The run requires the
pinned Git object and the public case files.

A deeper limit is the assumed completeness of the possible answers.
Two families can give identical observations under different sensing
laws. Test whether the inherited conflict check can expose that loss
and lead the controller to change what it asks.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with the unresolved records and selected message, read, undo and verify SHA-256 restoration
repro: python -B run_memory.py check
hardware dependency: none
