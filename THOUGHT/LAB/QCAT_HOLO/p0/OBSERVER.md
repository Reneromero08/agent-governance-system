# P0.3 · How much can a question erase?

Research-Gate: diagnostic infrastructure and finite equivalence checks. Stop the dense method as a workspace strategy.

**A question can erase the need to resolve a history. It can also leave
an outstanding obligation.** On the two width-64 coupled runs Compass
needed six terminal probes for the controller bit and one for the first
cell. Asking both at once cost seven. Deferring the second question until
only the first answer remained still cost seven in total, but doubled the
work to reach the last block. Direct execution could simply keep two bits.

[Goal](GOAL.md) · [Frozen protocol](OBSERVER_PLAN.md) at `a153be6a5` ·
[Compiler](observer.py) · [Independent checks](check_observer.py) ·
[Exact results](observer_receipt.json) · [Host measurements](observer_host.json)

## The distinction a loan can force us to keep

Take the [identity sweep](HISTORY.md#why-order-matters-and-when-it-does-not)
on four left cells. The right tape is zero. After four steps the left
head has reflected back to cell 2. The control, heads, directions and
counts agree in all three cases. Three reads remain, at 2, 1 and 0.

| Initial left | Remaining left reads | Final controller bit | Final cell 0 | First returning bit |
| --- | --- | ---: | ---: | ---: |
| 1000 | 001 | 0 | 1 | 0 |
| 0010 | 100 | 0 | 0 | 1 |
| 0100 | 010 | 0 | 0 | 0 |

If a borrowed bit was toggled by the first returning bit, the last column
is the XOR still owed. The second and third rows have **identical final
answers and different required repairs**. Seeing cell 0 cannot distinguish
them. Likewise, knowing only the first returning bit leaves the first and
third rows ambiguous about cell 0. Compass abstained on the unresolved
components and retained the known controller bit. One binary probe cannot
name the three possible pairs of cell value and repair. Two suffice.

This is the [restoration condition](../../CAT_CAS/active/riemann_holtz_2612/observer_minimum/FORGET.md)
in a concrete program. The menu test asks what follows from a public
summary and specified probes. The original input remains available to the
whole program. An identity-write proof lets the program read cell 0 from
input directly. Neither a cell probe nor this hypothetical XOR debt is
compulsory for all algorithms. No physical loan is used in P0.3.

## Two different certificates

### From the program

For each candidate subset of the two tapes, start with the requested
controller output, then refine classes of controller states until stable.
For every possible read pair compare writes, moves and conditional turns
on retained lanes and the class of the next controller. Reject a subset
if varying an omitted read changes any of these. For a requested cell,
keep its tape unless every transition preserves the left symbol.

The invariant is equality of time, retained heads, directions, tape
values and controller class. The test makes the next retained action and
next class equal. Reflection and the pulse clock then agree on each
retained lane. By induction every permitted future preserves the requested
answer. A representative decodes the original low bit. The new class
number need not have that parity. The forgotten reversal count cannot
affect these questions. Full-output verification uses the original program.

The independent audit substitutes **every** dummy read at every old
state and checks the emitted code. In the four-state control the compiler
kept two classes and the left lane. A second control retained only the
right lane and answered the unchanged left cell from input. Corrupting
class membership or removing a necessary lane failed the invariant.
On the coupled Wall machine **all 120 states and both lanes remained**
for each question. This sufficient invariant can be stricter than physical
reachability. No minimum number of physical states is claimed.

### At the last block

[P0.2](history.py) pays to resolve the prefix. The terminal compiler sees
its public boundary, the program, immutable input and horizon. The packed
rows become available to the probe executor only after the decision table
has been built. For a block of n steps the possible probes are its 2n
read bits in chronological order and the incoming left cell 0. In the
unprojected comparison both questions see the same program and boundary.

For each ordered proposal, if the head visits zero, its first read and
last write fix the entering and leaving values. Otherwise zero lies in
the original left bag. Subtract each distinct inspected member of that
bag once. Every remaining bit value with nonzero multiplicity is feasible
at zero by permuting the unexamined cells. P0.2 enumerates first visits
without replacement and fixes local returns. Together these rules generate
exactly the transcript possibilities **over all orderings compatible with
the summary**. A single fixed input and its exact prefix can rule out
some of those orderings.

For words u and v requiring different outputs, a mask M must hit at least
one bit of their XOR. This is necessary because otherwise the observed
words coincide. It is sufficient because every group agreeing on M then
agrees on its answer. Search allowed masks by size. In each resulting
group [Compass certificates](../../CAT_CAS/active/birth_of_a_compass/compass_policy.py)
test agreement on each signed output column. If even the entire menu fails,
keep the group unresolved on the conflicting bits. At most nine probes
give 512 possible masks. This proves minimum **number of fixed probes
from this menu** when possible. Adaptive probes, address cost, rereading
the input and a richer summary are different problems.

The executor computes the route up to the last probe. Reads to discover
the route are charged even if the decision table never sees them. The
[Compass observation warning](../../_refactor/handoffs/COMPASS-20261226043800.md)
and [Primon alternatives](../../_refactor/handoffs/PRIMONSWARM-20261226052743.md)
motivate abstention. This test uses finite classical records. It makes no
inference about a quantum state from incomplete measurements.

## Replay evidence

| Test | Cases | Answer checks | Menus | Smaller sets refuted |
| --- | ---: | ---: | ---: | ---: |
| All paired inputs at widths 1–3, T = 0, 4–8 | 504 | 4,536 | 5,040 | 884 |
| Sweep and lane controls | 68 | 612 | 822 | 22 |
| Coupled fixtures and fresh 13- and 29-state programs | 24 | 216 | 72 | 11,411 |
| Total | 596 | 5,364 | 5,934 | 12,317 |

Each case compares three queries across the compiled, projected direct
and original direct services with an independent ordinary execution. The
unchanged [Wall oracle](../../CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
also checks the coupled cases. The evaluator separately completes the
unprojected history for full state comparison. It enumerated 794 possible
ordered tape completions at small nonempty boundaries, compared the entire
response tables, and checked the chosen masks by grouping instead of XOR.
There were 722 restricted menus with ambiguity. The zero-step answer
comes straight from initial conditions.

| Coupled width | Possible words, two inputs | Low probes | Cell probes | Joint probes | Actual joint symbol reads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 36 / 1 | 6 / 0 | 1 / 0 | 7 / 0 | 9 / 0 |
| 16 | 66 / 5 | 6 / 2 | 1 / 0 | 7 / 2 | 9 / 7 |
| 32 | 128 / 124 | 7 / 7 | 1 / 1 | 8 / 8 | 9 / 9 |
| 64 | 38 / 52 | 6 / 6 | 1 / 1 | 7 / 7 | 9 / 9 |

## Costs on the two width-64 inputs

Each input is 128 logical bits in 128 immutable bytes. Build the 960-byte
program once per worker. Each joint compilation scans 2,880 refinement
rows, checks three identity rows and 483 independence conditions. It
retains a 960-byte derived program plus 120 class bytes and 120 decoder
bytes. The compiler also allocates signatures, maps, representatives,
intermediate programs and counters. Dummy lanes in a one-lane projection
are still padded in the two-tape engine.

| Work per joint call | First input | Second input |
| --- | ---: | ---: |
| Validation + packing + additional input reads | 128 + 128 + 143 | 128 + 128 + 149 |
| Proposal steps / offers, including the terminal proposals | 116,212 / 28,321 | 117,740 / 28,623 |
| Prefix verifier steps | 21,252 | 20,907 |
| Packed reads / writes before the probes | 84,776 / 8,184 | 84,782 / 8,184 |
| Peak offer / join operand bits | 66 / 138 | 68 / 136 |
| Word pairs / masks tested | 703 / 491 | 1,326 / 502 |
| Compass groups / signed entries | 38 / 76 | 44 / 104 |
| Additional packed reads / local reads / local writes | 6 / 3 / 6 | 7 / 2 / 6 |
| Additional route steps | 3 | 3 |

These are exact rational proposals and integer decisions. The service
skips the global probability product recorded separately by [P0.2](HISTORY.md).
It has no sampling retries or phase precision setting. The verifier
still occupies two packed rows of 64 bits **per call**. P0.2's conservative
prefix slots including controller, indices, six traversal records, block,
arithmetic, rows and full-output reserve are 19,137 and 19,129 bits.
Additional live storage includes the compiled program and terminal tables.
The latter contain up to 512 nine-bit keys with three binary answers,
their requested columns, pair differences, mask lists, groups, verdicts
and probe scratch. The key set depends on the observed prefix and cannot
be treated as a free read-only table. Traced peaks below include Python
storage for these structures. They are separate from logical slot counts.

Late means that after LOW only its bit, the common original program,
request schedule and input survive. A second call for CELL recompiles
and repeats the prefix. Across the two inputs proposal steps increase
from 233,952 to 467,904. This is the cost of **this** retention policy.
With these two questions known as possibilities, direct execution can
always store both final bits for one extra bit and answer either later.

### Host snapshot

Each row measures both cases in one fresh worker. Setup includes importing
the path's dependencies after the common fixture and geometry imports.
Compute includes building the original program, each compilation,
execution and both returned answers. Direct paths skip unused terminal
writes and movement. Each service keeps its original table across cases.
The measurement process does not receive the independent oracle. The
snapshot compares its outputs with the pinned receipt after workers exit.

| Service | Setup ms | Compute ms | Total wall ms | CPU ms | Traced peak bytes | RSS KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct low | 0.004 | 14.358 | 14.361 | 14.361 | 4,028 | 20,584 |
| Direct cell | 0.003 | 10.665 | 10.668 | 10.660 | 4,028 | 20,584 |
| Direct both | 0.004 | 10.041 | 10.044 | 10.043 | 4,028 | 20,584 |
| Direct late | 0.003 | 17.288 | 17.291 | 17.276 | 4,028 | 20,584 |
| Projected direct both | 58.662 | 14.454 | 73.116 | 26.285 | 59,499 | 21,676 |
| Compass low | 602.643 | 1,460.242 | 2,062.884 | 2,620.166 | 105,013 | 39,500 |
| Compass cell | 239.249 | 1,381.748 | 1,620.997 | 2,696.725 | 103,613 | 38,992 |
| Compass both | 313.211 | 1,390.792 | 1,704.004 | 2,820.713 | 101,717 | 39,868 |
| Compass late | 960.742 | 2,901.509 | 3,862.251 | 4,363.165 | 109,197 | 39,784 |

One Python 3.14.4 snapshot. Library threads can make CPU exceed wall
time. Worker RSS is taken before the separate traced replay. Tracing
covers compute allocations, excluding imports. The Compass import alone
loads six NumPy arrays with 2,856,960 bytes of logical payload, even
though the agreement rule uses none of their values. Shared interpreter
startup, fixture preparation and the independent audit are outside
service timing. A separate deterministic replay took 69.587 s wall,
25.222 s CPU and 42,788 KiB peak RSS. The first timing attempt finished
before the reference receipt existed and failed validation. The recorder
now binds its sources before starting any worker. All nine paths were
measured again against the completed receipt. These observations cannot
rank nearby implementations.

## Decision

Keep the equivalence checks, explicit ambiguity and restoration condition.
Stop tuning this dense strategy. Even if every terminal probe became
free, the verifier would still retain 2w mutable bits at T = w². The
[graph-linked Compass work](../../CAT_CAS/active/birth_of_a_compass/knowability_reports/glyph.md)
and [latest allocation control](../../_refactor/handoffs/COMPASS-20261226053706.md)
both point to the cost of reaching the distinguishing observation. Here
that cost dominates. P0.4 must actually use a loan and verify its return
on failure as well as success. No workspace advantage or Wall result.

## Replay from the Lab root

```sh
python3 -B -W error QCAT_HOLO/p0/check_observer.py --check
python3 -B -W error QCAT_HOLO/p0/cost_observer.py --check
python3 -B -W error QCAT_HOLO/p0/cost_observer.py --measure
```

The first rebuilds all deterministic evidence. The second validates
source pins, services, timing sums and outputs. The third remeasures in
fresh workers without overwriting the snapshot.
