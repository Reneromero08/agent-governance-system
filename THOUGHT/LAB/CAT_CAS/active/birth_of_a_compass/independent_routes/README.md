# Can the Compass discover which instruments are independent?

**It can identify shared controls by intervening.** Three anonymous
instruments revealed exactly which of their switches reached the same
register. The local displays alone could never certify that any switch
reached the task. Observing the ordinary task sign during the same
intervention identified all working routes, including the empty set.

This distinction mattered when the wiring changed between inputs.
The Compass assembled a two-input check from two partially connected
instruments. On the 173 solvable transfer worlds it got **165 right,
8 timeouts and 0 wrong** in the layouts requiring this combination.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B routes.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering shared controls and independent routes to the task
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## What independence means here

A route is a control path from a visible switch to a bank of mutable
phase registers. If two switches toggle the same register together,
their effects cancel. Independent banks change separately. This is
a test of **causal coupling for specified operations**. Two physically
separate instruments can make identical errors. Neither independence
of beliefs nor independence under other operations follows.

The [registration](PROTOCOL.md), commit `93ff3999`, removes the
guarantee in [Checking the instrument](../checking_the_instrument/README.md)
that the observer's controls reach the task. The previous learner still
trains on 6,000 honest episodes and sees six anonymous handles. At
four, its two frozen forecasts agree. At two, called A and B, they
disagree. A reference and a disputed input on one channel give a
useful comparison. Such a world is called mixed.

A faulty bank splits each true group by whether the forecasts agree,
copying its realized orientation. The unperturbed signs stay the same.
This creates a precisely targeted false impression that no comparison
exists. Faulty banks may share hardware or be separate copies.

## The intervention the search found

The [search](routing.py) examined 12,869 unordered schedules, including
repeated commands, of length one through eight. Each tick specifies
three on/off switches. Read a frozen event under an unknown constant
sign and at most one corrupted bit per receiver. Restore the registers
after each command. Only the learner's purchases count against 128.

The least expensive fixed schedule for one receiver visits seven
corners of a three-bit cube, omitting the all-on corner. Each column
below is one tick, in order.

| Switch or response | 000 | 001 | 010 | 011 | 100 | 101 | 110 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Route 0 | 0 | 1 | 0 | 1 | 0 | 1 | 0 |
| Route 1 | 0 | 0 | 1 | 1 | 0 | 0 | 1 |
| Route 2 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| Example receiver reached by 0 and 2 | 0 | 1 | 0 | 1 | 1 | 0 | 1 |

The response is the XOR of the rows that reach that receiver, possibly
complemented. Any two different subsets differ in at least three
positions even after sign reversal. One error can be corrected. The
cube comes from allowing three simultaneous binary switches.

Each layout partitions the three controls and task into unlabeled
banks. The Compass retains all compatible layouts. It pays for nine
toggles plus seven samples per receiver.

| Receivers | Cost | What the observer learns |
|---|---:|---|
| Three local displays | 30 | The partition of controls. With k blocks there are k possible task attachments plus a separate task bank. |
| Local displays and ordinary task sign | 37 | The complete four-endpoint layout. |
| Ordinary task sign alone | 16 | Which controls reach the task. Other connections may stay unresolved. |

## Stable wiring

The [simulator](apparatus_routes.py) used 812 worlds, four fresh seeds
per task partition, with all 15 layouts in each. The seeded errors and
ordinary votes are paired across layouts. There are 12,180 layout trials
and 812 independent world seeds. The learner received no bank labels,
correct forecast or promise of a working route.

Local displays recovered the shared-control partition in all 12,180
trials. Every local observation still allowed the task to be separate.
Even given a promise of access, the task attachment was forced in just
812 of the 8,120 reachable trials. Reading all four receivers recovered
all layouts. The single ordinary sign recovered the entire live set in
all trials, with multiple full layouts surviving in 8,932.

The table restricts forecasting to reachable mixed cases, 692 worlds
with ten layouts each. Correctness means recovering the 16-state cut
up to polarity. Each method then uses the previous short intervention
and two-stage vote rule within the same 128 units.

| Route selection | Right | Wrong | False no-link | Timeouts | Mean total cost |
|---|---:|---:|---:|---:|---:|
| Largest local block, ties by index | 3,370 | 0 | 3,460 | 90 | 85.70 |
| Full layout | 6,250 | 0 | 0 | 670 | 112.96 |
| Ordinary sign alone | 6,910 | 0 | 0 | 10 | 92.56 |

For the last row this is 691 right and one timeout by distinct world.
The ten layouts repeat the same downstream decision. The extra knowledge
from mapping every connection used up forecast budget. In 4,060
additional trials no route reached the task. Both task-aware policies
withheld for lack of access. They made no claim about what the task
would reveal if reached. In 1,200 reachable pure trials they established
that no comparison existed.

## Can partial instruments work together?

We switched to **203 fresh worlds** and varied the layouts at A and B
separately. The [evaluator](evaluate_routes.py) crossed 225 layout pairs
per world. The first route found at A failed at B in 20,300 of 30,450
trials with A access. The learner therefore paid for separate task
probes at A and B. It used one route if possible, otherwise one for
each input. It withheld when either input was inaccessible.

| Access at the two inputs | Layout pairs per world | Total trials | Mixed trials | Right | Timeouts on mixed |
|---|---:|---:|---:|---:|---:|
| Common route available | 64 | 12,992 | 11,072 | 10,560 | 512 |
| Both reachable, disjoint live sets | 36 | 7,308 | 6,228 | 5,940 | 288 |
| At least one inaccessible | 125 | 25,375 | 21,625 | Withheld | 0 |

The live sets were correct in all 45,675 trials. On the disjoint cases
only the two-route combination could carry out the full two-input check.
A different policy might succeed with one input alone. There were no
wrong forecasts from the combined policy. Each of its 16,500 issued
answers matched the separately trained controller. The [report](results.json)
includes test loss on the four untouched starts, with 1 for withholding.

### A case you can replay

In [seed 2191200](records.jsonl#L813), use layout indices 8 at A and 6
at B in the reported zero-based order. The ordinary traces are 106 and
19 as integers, earliest bit at the low end. They decode to route 0
alone at A and route 1 alone at B. Together those inputs let the
observer check reference 0 against disputed handle 3. It spent 32
units on routing, 34 on that check and 46 on votes. It chose the right
forecast with 16 units left.

## Failure controls

**Shared fault.** Route all three instruments and the purported task
receiver through the same faulty bank during the interventions. A twin
world uses the split bank as its real task. Ordinary votes, four
displays and subsequent check traces agree in every pair. The live
set is empty in one world and includes all three in the other.
Trusting the display led to false no-link judgments in 692 of 692
mixed worlds. Allowing redirection preserved both attachments and
withheld the judgment in all 812. The intervention needs an observable
effect on a trustworthy endpoint to establish contact with that endpoint.

**Separate copies.** Layouts 0011 and 0122 put the task on route 2.
The two decoys share one bank in the first layout and occupy different
banks in the second. Their isolated checks agree on the same wrong
conclusion in every mixed world. Simultaneous toggles distinguish the
layouts. Agreement alone cannot establish a shared control.

**Unbounded read errors.** At independent 2% corruption per routing
bit, the four-display decoder produced 11,820 correct layouts, 324
invalid panels and 36 wrong layouts. The task-only decoder made 105
wrong identifications, concentrated in seven of 812 worlds, each
replayed over 15 layouts. The one-error bound matters.

## The cost of detecting a second error

This [exhaustive follow-up](redundancy.py) was added after the
registered experiment. For one receiver, 8 subsets times 2 signs
times 8 possibilities for a single error or none occupy **all 128
seven-bit histories**. Every two-error pattern silently decodes to a
different subset.

If the decoder wants to correct one bit, repeat just that command on
the same event. Require the new reading to agree with the correction.
With at most two errors total, a wrong correction after two initial
errors must fail the repeat. A second error on the repeat also causes
a refusal. The [census](redundancy.json) enumerates zero, one and two
actual errors as well as the exact probability mass of all error
patterns at independent 2% flips, including the optional last read.

| One receiver | Mean cost at 2% | Worst cost | Wrong subset | Invalid |
|---|---:|---:|---:|---:|
| Seven commands | 16.00 | 16 | 0.78565% | 0% |
| Add the all-on command | 20.00 | 20 | 0.04072% | 0.99297% |
| Repeat only the disputed bit | 16.30 | 19 | 0.02129% | 1.01240% |

The repeat rejected all 448 two-error histories in its own decision
tree. The fixed seven-step rule silently misidentified all 336 in
its shorter tree. The full cube was the only eight-command multiset
with minimum distance four. These calculations concern one receiver.
They do not rerun the forecast policy or solve a shared wiring fault.

## Reproduction and evidence

[Lean](Routes.lean) proves the distance bound, the attachment implication,
the ambiguity with a hidden or redirected receiver, the composition
criterion and the repeat implication. The [verifier](verify.py) checks
11 theorem dependencies, the numerical replay, and the FormalGen chain
from [response](evidence_unique_response.json) to [attachment](evidence_attachment.json).
The [tests](test_routes.py) cover every layout and ordered layout pair,
the paired denominators and all one- and two-error words. The simulation
compares borrowed bytes after each command and records SHA-256 restoration
receipts. It performed 150,220 and 56,434 temporary toggles respectively
across the two panels, including control runs. Per-policy cost counts
observations and toggles, excluding simulation and search computation.

[Records](records.jsonl) store 812 stable rows followed by 203 transfer
rows. The stable entries contain bounded traces, stress traces and the
three decisions in table order. Transfer rows store the paired task
traces and a digest of all 225 choices and outcomes. Vote streams use
hexadecimal with the earliest bit at the low end. Run here with NumPy
2.3.5, Lean 4.35.0 on PATH, Lab FormalGen and managed disk scratch.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_routes
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Remove exact event replay. Can the observer establish task contact
from a reproducible change in the distribution of fresh outcomes?
Charge for repeated observations and include an unresponsive task
with a convincing but redirected display.

carrier: catalytic_tape
geometry: shared-control partitions and input-dependent sets of live routes
tape-native loop: borrow, toggle, sample, uncompute, restore, verify and compose
repro: python3 -B verify.py
hardware dependency: none
