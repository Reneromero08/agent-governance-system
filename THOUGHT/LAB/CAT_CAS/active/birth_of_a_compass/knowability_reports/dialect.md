# Dialect | A group of recognizers can inherit the same blind spot

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_dialect.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing transfer of learned experiments across real text recognizers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software calibration on Python text parsers, no hardware claim

Research-Gate: diagnostic failed transfer margin and failed succession

[Goal](GROWTH_TEST.md) · [Protocol](DIALECT_TEST.md) d5341324c ·
[Learner](dialect.py) and [grader](audit_dialect.py) 691bfb89d ·
[All 122 receipts](dialect_stream.jsonl) · [Independent checks](dialect_proof.py)

**Stop this voting mechanism.** On 4,608 unseen inputs the persistent
learner improved on short tests alone by ten decisions at higher cost.
The rotated control beat the learner by 511. Both reached one useful
transfer link. Neither produced two successive causal links. The failure
is informative because we can point to an entire class of distinctions
that every aligned critic lost.

Replay with Python 3.14.4, standard library only, from this directory.

    python3 -B audit_dialect.py check
    python3 -B dialect_proof.py

## How a discovery became a critic

The learner received an ordered alphabet and a fresh anonymous yes/no
interface for each of nine Python parsers. It chose concrete strings,
grouped prefixes into states, invented suffix tests that split those
states, and built a runnable recognizer. Every response entered memory,
including rejections. This addresses the missing failure evidence in
[Lineage](lineage.md). The last complete recognizer became a critic
that could vote for future experiments. Earlier critics remained available.

I supplied this whole procedure, including finite-state representation,
one-symbol extension, voting, ordering and budget. An old machine
could propose where to look but could never supply a training label.
The learner could not change how votes were used. Only the evaluator
knew the parser names and constructed the long test workloads.
No intervening stages were designed during the stream.

If x and y have identical answers to all current suffixes, challenge
that merger with a symbol a followed by a known suffix e. Here x is a
transition from a representative, y its current representative. The
answer to yae is already in the table because closure tested every
one-symbol transition of y with e. Only xae may need buying. A split
gives a reusable suffix ae. This also shows why testing only one extra
symbol can stall. IPv4 rejected every string of length at most two.
After those 133 calls its one-state model ran out of proposals.

## What the control revealed

Every aligned machine reaches the same state on `0e+` as on `0.+`,
and likewise with a minus. This includes the numeric machines whose
actual parsers accept `0e-0` and reject `0.-0`. In a deterministic
machine, equal states stay equal on every common continuation by
induction. The vector of states of **all** these machines therefore
has the same property. No function of this vector can recover the
distinction. This statement applies to the state vector. The raw input,
stored experiments or a new interaction can still carry it.

The limitation also survives replay of the raw data. Take the genuine
parsers and construct twins that additionally reject any string containing
`e+` or `e-`. They agree on all 6,225 live purchases. Inductively the
same deterministic learner would request exactly the same strings and
build the same critics in either world. The twins disagree on 833
accepted test inputs. Even a randomized decision from that transcript
has expected error at least 416.5 across those fixed inputs under equal
prior weight on the two worlds, since the paired labels are opposites.
This comparison holds the inputs fixed, gives no class counts or parser
identities to the decision maker and allows the artificial twins.
It is not a bound for a learner free to buy a different transcript.

All 833 of those positives were missed. The rotated control recovered
554 of them, broke even on other positives and lost 43 negative decisions.
Its JSON recognizer bought `0e-0` and `0e+0`, both absent from the live
transcript. The control permuted the alphabet consistently within its
critics. It retained structure and changed the questions asked. One
such intervention cannot establish a general benefit of randomization.
The workload deliberately includes many exponents, so the size of the
effect is specific to this sample.

There is a way to propose the missing question from raw successes.
In all five affected jobs, `0`, `-0`, `0e0` and `0.0` were accepted.
Putting two previously successful prefixes before the same tail gives
both `0e-0` and `0.-0`. The latter was already a paid rejection.
The former was unmeasured. **Composition proposes an experiment. It
cannot certify the outcome.** The proof script generates every such
unseen model-rejected combination up to length ten with a nonempty
common tail. It yields 723 candidates on JSON and 11,441 on complex,
exceeding the budget on complex even from an empty ledger. This is my
post hoc explanation, with ten additional parser checks on the two
witnesses across five jobs. No scores use those checks. No new selection
policy was run.

## Why two useful links did not make a chain

Suppressing the float critic alone cost JSON 25 correct decisions.
Suppressing JSON alone cost Fraction 115. Suppressing the identifier
critic alone also cost Fraction 115. These effects need not add.
The complex critic cost Fraction two decisions. All other live
single suppressions tied on score.

Replace just JSON with the version learned without float, reinstate
float and keep every other critic fixed. Fraction's paid questions
first differed at zero-based index 310. Its score changed by zero.
A breadth-first traversal of all reachable state pairs of
the two final Fraction machines found no output mismatch. This proves
identical behavior for **all finite words over this alphabet**.
The rotated control also lost the mediated effect, with first divergence
at index 246. The intervention tests the contribution of a particular
discovery through the next model. Removing the whole next model measures
something different. Three live and four rotated individual links passed,
with no surviving mediated link. Both searches exhausted all eligible
paths in 43 replays each.

## Scores and costs

Each row uses 256 positive examples and 256 rejected single edits, all
longer than the ten-character purchase limit. Results are exact for these
generated examples. They do not certify recognition of any full grammar.

| In stream order | All critics | Short first | Last only | Rotated |
|---|---:|---:|---:|---:|
| float | 333 | 333 | 333 | 333 |
| JSON | 331 | 306 | 331 | 477 |
| int base two | 512 | 512 | 512 | 512 |
| IPv4 | 256 | 256 | 256 | 256 |
| int base ten | 512 | 512 | 512 | 512 |
| Decimal | 319 | 319 | 319 | 507 |
| complex | 298 | 313 | 298 | 376 |
| identifier | 512 | 512 | 512 | 512 |
| Fraction | 408 | 408 | 424 | 507 |
| Correct positives | 1,179 | 1,172 | 1,281 | 1,733 |
| Correct negatives | 2,302 | 2,299 | 2,216 | 2,259 |
| Total | 3,481 | 3,471 | 3,497 | 3,992 |
| Input bill | 27,281 | 25,184 | 26,949 | 27,778 |
| Proposals | 50,722 | 37,814 | 38,008 | 50,164 |
| Critic transitions | 517,341 | 0 | 81,378 | 526,944 |
| Peak candidate count | 5,412 | 3,910 | 3,910 | 4,479 |
| Final states across jobs | 53 | 49 | 49 | 55 |
| Paid contradictions left | 1 | 2 | 15 | 1 |
| Acquisition wall / CPU ms | 99 / 99 | 41 / 41 | 63 / 63 | 110 / 110 |

Each arm used 6,225 calls. Bills add the number of input characters
written. The same number of characters were restored, with full ten-byte
digest and equality checks after every call. Live incorporated 24 splits.
Fraction hit its cap with a witnessed split still pending. Other arms
also returned their last complete model on incomplete closure.
If unrestricted, directly querying all 4,608 long inputs costs 81,014
units and gets every label. The comparator has different access.
The cap protects access to long strings, not overall compute.

The 86 interventions added 131,681 live and 135,751 rotated units.
The complete replay including generation, scoring, controls and checking
took 1.77 seconds wall including startup, 1.62 CPU in the checker and
29,360 KiB peak RSS in one run. Timings include checks and have no
performance qualification. The Fraction generator skips edited inputs
with more than four exponent digits to avoid huge integer allocation.
The acquisition code would stop on such a query. No stop occurred.

The next useful capability is a way for the learner to generate rival
explanations **outside the distinctions shared by all its critics**, and
to test them economically. Reweighting these votes leaves the joint
state collision intact. Retire this panel and the vote rule.

OpenCode Go DeepSeek Flash exploration stopped before dispatch because
the automated turn had no attributable managed Scratch. I designed,
implemented and checked this study locally. No other provider was used.
