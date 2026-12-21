# Folio | When can a local observation become a new experiment?

FRAME: readout
OFF-FRAME: pure conditional cells with complete read traces
CARRIER: catalytic_tape
REPRO: python3 -B audit_folio.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning local observations into executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: compass-counterfactual/020

[Goal](GROWTH_TEST.md) · [Protocol](FOLIO_TEST.md) at 240030a3a ·
[Planner](folio.py), [meter](audit_folio.py) and [checker](folio_check.py)
at a316fed4b · [Gate result](../../../../_research/gates/compass-counterfactual/020.result.json)
· [Prices](folio_pairs.json) · [Receipts](folio_stream.jsonl) · [Executable memory](folio.holo)

**One learner replaced twelve unfamiliar calculation sheets after 68
full recalculations. The strongest registered rival needed 92.** Both
used the same symbolic planner. The rival forgot each installation.
The gain of 24 runs is evidence of transfer across rewiring within
families. No identifiers were shared across families. Retaining the
program while targeting a single rare question took 106 runs.

## How it earned a local rule

[Cofactor](cofactor.md) needed a supplied law about every configuration.
Here a cell can branch arbitrarily on the values it inspects. The
interface guarantees complete read logs, purity, stable operator names
and public wiring. When a cell returns after reading just ports 2 and
0, for example, we can certify the same path and result anywhere those
two successive readings recur. This remains true inside new circuits.
An unlogged dependency breaks the claim. A hidden copy of an unread
input passes the same initial check as a constant zero at input zero.

The learner reconstructs a program indexed by operator and read history.
The instruction is either to read a named port or return a bit. A blank
instruction admits at least two completions. The planner composes known
instructions into sets of inputs guaranteed to exercise each blank.
It represents these sets with ordered Boolean decision diagrams, selects
a rarest question and intersects compatible regions before committing a
single test. It deliberately targeted several gaps in 55 of 68 runs.
The 484 planned targets include no duplicates within a run. Additional
branches can be learned incidentally.

We supplied the representation, the method of propagating constraints,
the selection rule, the meter and generators. The Compass chose every
input, wrote each executable program from the paid inspections, and
determined which questions to combine and when it could stop. There
were no programmed unlock stages. A checked .holo handoff separated
successive installations. The diagnostics below had no feedback path.

## Frozen results

| Strategy | Mixed | Dense | Short | Calls | Inspected ports | Return bits including paths | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persistent joint | 31 | 25 | 12 | 68 | 14,553 | 46,866 | 0.745 |
| One rare gap | 47 | 41 | 18 | 106 | 22,851 | 73,446 | 0.981 |
| Uniform unresolved | 56 | 51 | 24 | 131 | 28,483 | 91,622 | 1.411 |
| Joint without transfer | 42 | 34 | 16 | 92 | 19,822 | 63,644 | 0.891 |
| Invert and decode | 31 | 25 | 12 | 68 | 14,553 | 46,866 | 0.736 |

The control reproduced all choices, observations and programs. The first
sheet of each family tied cold acquisition, as did the second short
sheet. No score extrapolation beyond these fixed seeds. Every learner
had all port logs. The live run sent 3,096 input bits, read 4,440 cell
responses through a restored two-byte register, used 2,151,574 diagram
operations and peaked at 39,907 nodes per compilation. The live archive
used 166,194 bytes across twelve packets, ending at 22,054 bytes.
The sealed all-arm stream is 1,110,218 bytes. On record, setup used
0.002 CPU seconds, archiving 0.026, checks 5.607 and sealing 0.022.
Peak whole-process RSS was 420,704 KiB on record and 81,492 on replay.
Time and memory are diagnostics. The registered price is full calls.

The independent interpreter checked all 73,728 local assignments per
arm, including shared inputs. Each output depends only on its own group
and the two shared bits. Restricting any global assignment gives one
checked row in each group, including on the 66-bit sheets. The checker
also dated the earliest certifiable activation of each instruction from
the history of all necessary preceding reads and compared every gap
set to the planner.

## How many successive discoveries?

On the third dense sheet the first run learned the return at d18/1111.
Changing that return alone would leave all preceding receipts intact
and prevent **every** invocation in the second test from reaching
d19/0101. Changing that newly earned return in turn removes d17/0011
from the third test. Neither child was certifiable anywhere immediately
before its parent run. The numbers following the slash are values
observed in order. The [log](folio_stream.jsonl) retains the chosen
masks and all witnesses.

There were 97 such target dependencies under individual flips, 83 with
a newly certifiable child. The longest chain under either test is two
links. These are individual interventions along the factual path.

A stricter [post-run diagnostic](folio_twins.py) replayed 80 alternative
worlds, giving each the same prior and random state, then letting it
replan. All 97 affected choices changed input. The altered learner
reached the question on its next test in 69 cases, including 68 where
it deliberately targeted it again. One was already resolved in the
altered parent. Another 27 were delayed or absent. Requiring a fresh
question still missed after replanning leaves 23 links and **maximum
depth one**. This diagnostic used about 1.71 CPU seconds separately.
A changed world can make a question irrelevant. A delayed question
does not prove a performance loss.

## Exact boundary

For a fixed legal sheet and its history, the answer on an input is
certified exactly when every terminal instruction it exercises has
been observed somewhere. A recorded terminal brings every preceding
instruction on its local path. Induction over cells then reproduces
all inspection paths and values. Conversely flip just one unseen
terminal. Every paid experiment stays unchanged, while the first call
using that terminal on the new input changes an exposed output.
This gives a concrete alternative even if an observer tries to guess
what the unknown cell probably does. An offline minimum certificate
therefore covers all reachable terminal keys. The online method has
no optimality guarantee.

[FormalGen and Lean](Folio.lean) verify replay for arbitrary finite
adaptive instruction scripts and the equivalence under prefix coverage
and independently flippable terminal assumptions. The application to
sheets uses the argument above. The Python planner is outside Lean.

## What the saved library can generate

This is a **post-run construction by the coordinator**, separate from
the scored learner. Every branch of all 72 operators was present,
including 766 returns among 1,460 instructions. We checked the loaded
program on all 1,152 operator rows. This certifies arbitrary acyclic
rewirings of those same operators by induction on calls.

Allow repeated wires and no supplied constants. A single Boolean
operator can generate every Boolean function on nonempty inputs exactly
when its all-zero and all-one answers are 1 and 0 respectively and a
complementary pair of input words has equal answers. Otherwise every
composition preserves zero, preserves one, or commutes with bit
complement. In the positive case the diagonal supplies negation. Assign
one signal to the positions marked by the word and another to its
remaining positions. The equal off-diagonal values yield NAND or NOR.
Negation converts one into the other. Either suffices to express a
conditional and constants, hence every finite Boolean table.

Sixteen operators passed. The alphabetically first was d10, with
d10(b,a,b,b) equal to NOR(a,b). The [compiler](folio_basis.py) used
that operation alone to build a [standalone circuit](folio_basis.json)
of 1,882 calls computing all 72 answers and their encoded inspection
paths on a common four-bit input. All 1,152 cases matched. The circuit
encodes the old logs as outputs. It does not perform the original
physical reads. It retains d10 as its primitive. This establishes a
property of the learned library. The learner did not invent the
criterion, the new wiring permission or the compiler.

The next test should remove that last piece of help. Can the learner
derive a smaller language from its own evidence and then use it to
build an instrument under a changed interface?

## Replay from this directory

    python3 -B -W error audit_folio.py check
    python3 -B -W error folio_check.py
    python3 -B -W error folio_twins.py
    python3 -B -W error folio_basis.py
    python3 -B -W error folio_proof.py
