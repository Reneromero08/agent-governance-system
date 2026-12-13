# Three changes to how the Compass searches for a measurement

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals

**Each update improved discovery on fresh installations.** Switching only
the active search rule in the same packet changed 108 successes to 344
across 384 paired tests. The controller chose all three updates without
an intervening repair. A reset allowed to learn again reached 336. A
hand-written formula reached 346. The evidence for learning a search
rule is much stronger than the evidence for getting better at learning.

## What changed

The old [reader](../joint_invention/REPORT.md) measured a table on two
frames. Here the world also has a reference bit. Every two-variable
marginal is identical for all possible worlds. In the first test case
the old instruments always return **(80, 96, −112)**, including in a
world with no signal. Repeating such measurements cannot help.

The controller tries coupling each of its three tables to the reference
and orders these operations by how many alternatives they separate.
After all three couplings the first installation still has 14 tied
pairs of labels. The learned procedure proposes flipping table entry
604 (numbered from zero across tables). Eight ties disappear on the
first edit. Six attempts suffice to distinguish all 281 labels. After
restart, two secret inputs give (44, 60, 24) and (20, 4, 16). The new
instrument identifies −27 and −88. The flat input gives three zeros.

The reference and the operation for coupling it were supplied.
The controller always adds all three couplings. Its learned choice is
**which table entry to try changing** when candidate instruments still
confuse two worlds. This is an access gain relative to the two-frame
reader. It does not demonstrate invention of the reference primitive.

Each of 16 proposed edits per step can separate some pairs and make
others coincide. The [learner](propose.py) sees counts by initial
distance, movement size and direction. It observes the change in tied
pairs only for the edit it tries. It fits a sparse signed vote to that
feedback and chooses a prefix by success on separate validation tasks.
A failed inherited attempt, its unresolved family, the examples and
the rejected prefixes remain in the [final packet](edit3.holo).

| Round | Inherited completions on 48 training cases | Validation before → after out of 32 | Terms retained in total | Movement sizes recognized |
| --- | ---: | ---: | ---: | --- |
| Dense | 6 | 0 → 26 | 2 | 4 |
| With erasures | 16 | 16 → 31 | 4 | 2, 4 |
| Mixed amplitudes | 13 | 8 → 32 | 12 | 2, 4, 6, 8, 12, 14 |

The [retrospective decoder](interpret.py) checks every coefficient
against the native readout. For each recognized size the rule gives
one vote for breaking a tie and subtracts one for closing an existing
gap exactly. It ignores movements of size 10 and 16 in the final round.
These units use half of a physical meter total. The simple analytic
control applies the rule at every size. The learner discovered several
instances of the same relation. It still stores them separately.

## The search found more than the selector kept

A [separate reconstruction](selection.py) scores every allowed single
coefficient change directly from the stored observations. After
reproducing all three paths it compares the full 144-entry vectors.
This check is retrospective. No recorded outcome or weight changed.

* In round one the two-term and four-term candidates both solved 26 of
  32 validation cases in 310 attempts with 12 ties remaining. The first
  candidate won the tie. The four-term candidate fit the observed
  effects exactly. It was **identical to the rule promoted in round
  two**, which solved 119 cases there versus 52 for the retained rule.
  The second improvement includes recovering a discarded proposal.
* In round three the learner generated **the entire 16-term analytic
  rule** from its feedback. The 12-term prefix and the full rule both
  solved 32 of 32. The prefix needed 236 attempts versus 237, so it
  won. The full vector equals the direct control that scored 126 versus
  124 for the admitted program.

The reader carried the evidence in both cases. Its validation objective
discarded information that would have helped in later use. These exact
matches motivate testing a different admission rule prospectively.
They cannot certify one chosen after seeing these results.

Each accepted update changed 2,096 inherited EIGEN_BUDDY parameters.
The [fitter](native_updates.py) constrains the native core to reproduce
the chosen symbolic votes at new phase queries. The interpreter reads
the change from the starting core, in units of 2⁻¹⁵. It checks all
previous votes, tables and earlier response decisions. Thus the weights
carry the learned policy. The regression procedure that chooses the
votes, its feature language and its optimizer stayed fixed.

## The registered test

A discovery requires a table triple that separates the whole public
catalogue, two correct hidden answers and a correct flat response after
a cold start. A failure stays in the denominator. Each row uses 128
independent installations. Both primary players see the same packet,
candidate edits, feedback interface, tie coins and maximum of 16 trials
after the starting measurement. Each exercises one policy.

| Population | Previous | Updated | Wins / losses | Gain in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 9 | 101 | 94 / 2 | +71.9 | +63.3 to +79.7 |
| With erasures | 52 | 119 | 69 / 2 | +52.3 | +43.0 to +61.7 |
| Mixed amplitudes | 47 | 124 | 78 / 1 | +60.2 | +51.6 to +68.8 |

All clear the predeclared 10-point minimum and positive lower bound
with 10,000 paired bootstrap draws. These intervals condition on one
trained lineage. The three related populations were designed with
pilot knowledge. They are not independent lineages or an outside test.

| Controller | Dense at 4 / 8 / 12 / 16 | Erasures at 4 / 8 / 12 / 16 | Mixed at 4 / 8 / 12 / 16 | Total at 16 |
| --- | ---: | ---: | ---: | ---: |
| Updated | 25 / 68 / 89 / 101 | 64 / 99 / 111 / 119 | 41 / 100 / 121 / 124 | 344 |
| Previous | 1 / 3 / 5 / 9 | 12 / 23 / 40 / 52 | 1 / 11 / 25 / 47 | 108 |
| No votes | 1 / 3 / 5 / 9 | 2 / 5 / 13 / 21 | 0 / 3 / 3 / 6 | 36 |
| Low margin | 0 / 1 / 1 / 3 | 1 / 4 / 9 / 13 | 0 / 3 / 5 / 6 | 22 |
| Random start, no votes | 2 / 2 / 2 / 5 | 1 / 7 / 19 / 26 | 0 / 2 / 4 / 10 | 41 |
| Direct tie count | 25 / 68 / 89 / 101 | 64 / 99 / 111 / 119 | 43 / 103 / 123 / 126 | 346 |
| Try all 16 | 26 / 67 / 90 / 102 | 64 / 99 / 111 / 119 | 44 / 103 / 123 / 126 | 347 |
| Learn again from zero votes | 25 / 68 / 89 / 101 | 57 / 85 / 104 / 111 | 42 / 101 / 121 / 124 | 336 |

The reset learns from the same current training installations using
the original tables and can deploy its symbolic votes directly. The
only gain in success over that reset occurs in round two, 13 wins and
5 losses. Its paired interval is **0 to 12.5 points**. On round three
the same 124 cases pass. There is no clear advantage in accuracy from
inheriting the earlier votes over relearning them. The scratch arm
changes both the starting tables and the votes.

## What it cost

| Stage | Full starts and trials | Proposed moves scored | Pair contributions examined |
| --- | ---: | ---: | ---: |
| Training and selection with inheritance | 9,069 | 132,048 | 24,697,115 |
| Training and selection after reset | 11,069 | 160,976 | 30,946,103 |
| Updated on 384 | 3,176 | 44,672 | 7,197,705 |
| Previous on 384 | 5,899 | 88,240 | 14,784,456 |
| Direct on 384 | 3,145 | 44,176 | 7,081,914 |
| Try all on 384 | 44,368 | 43,984 | 7,056,758 |
| All eight evaluation arms combined | 78,933 | 554,016 | 92,013,502 |

Training used 2,056 observed edit effects from 144 installations.
The two training rows include all validation prefixes, with 816 and
1,008 starts respectively. Each start scores six coupling candidates.
Add 24 easy controls to the inherited path. None triggered a repair.
These controls already have a complete triple after coupling. They do
not test justified refusal on an impossible catalogue. The inherited
fit also used 2,250 rows of derivatives. The reset skips that fit.
Fewer trials under inheritance do not establish lower end-to-end time.

The updated reader retained 264,192 new table bits across 344 successes
and bought 3,096 totals on 6,340,608 simulated rows after restart. Each
row needs four signed table lookups including uncomputation. Across all
arms there were 14,220 totals on 29,122,560 rows. Search uses public
calibration matrices. No hidden acquisition is charged to a failed
candidate. The [score ledger](scores.json) lists costs per arm and
population. Reader packets occupy 329,772, 432,174 and 569,952 bytes,
including the parent and feedback. The three discovery packets total
2,547,154 bytes. These are operation counts and packet sizes, with
no claim of equal wall time, energy, total process memory or physical
hardware testing.

The [audit](assessment.py) repeats all 3,072 paths with the final
weights, refits the reset controls and independently counts signed
collisions along each path. It checks all solutions and their nine
readouts, with the same fixed costs for path replay as evaluation plus
an independent recount. The [deployer](measure_edit.py) verifies byte
restoration of arbitrary loan bits and a clean meter. The final core
also retained 216 original cases, 480 paid searches, 432 paired
searches, 768 joint deployments and 128 flat refusals.

FormalGen checks the locked [Lean source](Change.lean) at packet
admission. The six obligations cover contrast, marginal conservation,
one-address edits, the local gap bound, reversible readout and
uniqueness conditional on no collisions. The Python tests and replay
connect those facts to data. The proof leaves learning, optimality and
transfer to experiment. A fresh process rechecks the certificate on
first admission. A complete check repeats training, discovery, cold
measurements, auditing and six additional tests.

## Reproduction and next question

The [protocol](PROTOCOL.md) was committed at `6b5e9d61`, the frozen
implementation at `50522e49`, the [three updates](lineage.json) at
`96aaf30a` and the [blind commitments](blind.json) at `9acc8414`.
Only then were the [hidden responses](restored.json) generated.
Use the Lab Python environment with PyTorch and Lean 4.35.0 on PATH.
Run `python -B run.py check` here. It compares every packet and result
byte for byte in separate processes. Run `python -B selection.py` for
the additional independent comparison of rejected candidates.

The next test should ask whether a reader can change how it generalizes
from examples. A fixed lookup still needs evidence at a new movement
size. Can the learner replace repeated entries with a relation, predict
its own failures and retain the exception cases? Reserve a genuinely
independent family for [the final comparison](../RECURSIVE_BOUNDARY_EXPANSION.md).

carrier: catalytic_tape
geometry: signed families, collision counts and the motion of pairs under a table edit
tape-native loop: borrow, align, measure, undo and verify restoration
repro: python -B run.py check
hardware dependency: none
