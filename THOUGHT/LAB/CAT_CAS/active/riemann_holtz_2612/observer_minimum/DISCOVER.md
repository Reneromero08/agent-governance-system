# What can one bit teach a computation about its own states?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B discover.py --verify && python3 -B discover_view.py
Research-Gate: diagnostic trial 026 · exact conditional recovery · stop local tuning

[Step through the splits](discover.html) · [Persistent goal](GOAL.md#persistent-research-goal--discover-the-geometry-from-collisions) · [Plan](DISCOVER_PLAN.md) · [Compass source](../../birth_of_a_compass/knowability_reports/echo.md)

**The learner found the smallest predictive state space in all 144
primary cases.** It started with a binary sensor. It constructed a new
question whenever two histories with the same current description
responded differently to an action. Then it overwrote the questions,
lost access to the sensor and kept computing correctly.

The assumption doing real work here is access to **a set of reset
points that covers the device**. A separate supplier knows the device.
The learner gets 17 shuffled handles, with repeats. It can reset to
a handle, execute a word of its choice and see one terminal bit. It
receives no hidden position numbers, successor identities, number of
distinct positions, reverse actions or future requests. A software
interface enforces this separation by construction within one guest.
The supplied reset set bounds the problem. This is OFF-FRAME for
claims about a complexity crossing or catalytic acceleration.

## Watch the learner encounter a missing distinction

Take [Compass's seven-cycle](../../../../_refactor/handoffs/COMPASS-20261221021803.md).
Every action advances one position. Only position 0 lights up. On seed
28111 the learner found that handles 0 and 6 both read zero. After
one action they gave 0 and 1. Position 6 now needs its own class.
That measurement makes the next failure visible.

| New question | Newly distinguished position | Groups after test |
|---|---:|---:|
| Read now | 0 | 2 |
| Advance once | 6 | 3 |
| Twice | 5 | 4 |
| Three times | 4 | 5 |
| Four times | 3 | 6 |
| Five times | 2 | 7 |

Position 1 is the last remaining member of its group. Once each
group has a well-defined successor under every action, one group
identifier is enough to evolve the current state using the learned
table. The sensor can go offline. The table still costs memory.

Now keep only resets to 0 and 1. All tested transitions out of 1
appear to stay dark. Both learners return two groups. From 0 they
predict darkness even at move seven. The actual bit is 1. Each
incomplete run made **153 errors in 1,105 outputs**. This intentional
failure is outside the primary sample. It shows why a claim based
only on consistency of the supplied handles would be unsafe.

## How Compass enters the computation

The [original learner](../../birth_of_a_compass/knowability_reports/echo.py)
builds a measurement from a prediction residual using candidate adjoints.
I reran its 36-device census and certificate and imported its actual
[device definitions](../../birth_of_a_compass/knowability_reports/echo_plant.py)
from revision ecb39c72c. The [adapter](discover_cases.py) enumerates
reachable vectors in the six finite paths and the ring and erasing
controls. It passes their binary behavior to the guest. The original
learner again gave the same 21-reading transcript on the two controls.
Its adjoint assumption fails on the ring.

The [new learner](discover.c) implements a finite deterministic version
of generating a test from a failed prediction. It needs no adjoint.
Its reset promise is different and can be expensive. It does not
reproduce the dense complex experiments or learn the test language.

| Device | Compass result | New guest result |
|---|---|---|
| 16-position path E | 16 linear directions | 17 predictive states including extinction |
| Reversed path T | The opposite 30-action separator | The opposite 15-action return test |
| Directed seven-cycle | Same transcript as erasure | 7 states with coverage |
| All actions erase | Linear rank 1 | 2 states, lit and off |
| 16-position twins | New control | 8 states, every identical pair merged |

On E the final discriminator was fifteen copies of action 1. Compass
first sends the signal fifteen steps out and then fifteen back.
Here the outward trip is part of the supplied reset and is charged
when replayed. The linear dimension and the number of possible future
behaviors measure different things. Zero takes no basis vector and
still has a distinct future.

## Why it is safe to stop and forget, given coverage

Let two histories share a class exactly while they follow the same
branches in the current decision tree. Begin by testing the empty
word. Cache the class of every reset and each one-action extension,
85 entries in total. If equal reset classes have different successors
under action a, the first divergent branch of the successors supplies
a word q. The question aq separates those resets. The local learner
asks it only inside the conflicting class. The global control asks it
everywhere and accepts all simultaneous splits. Both choose the
same first conflict rule and cache classifications.

Every split has two histories that agreed on all questions on the
old path and disagree on the new one. Deleting that distinction
at that cut without replacement makes a prediction impossible.
This does not prove the specific word is unique. At most 15 binary
splits follow the initial two groups here. A group can never separate
two histories with identical answers to all future words.

When all equal classes have equal successor classes, coverage extends
that statement from reset representatives to the whole reachable
system. Induction on word length proves equality of every future bit
inside a class. Different classes already have separating words.
Together these directions prove minimality in discrete predictive
states. They give no minimum byte count or fastest implementation.

**A weaker sufficient promise follows.** It is enough that every
reachable history has a reset representative with the same answers
for every future word. Such histories take identical branches and
so do their successors. The same induction applies. This permits
omitting one of each pair of true twins. It is a theoretical
sufficiency result. Testing it from a finite silent transcript without
another structural bound remains open.

Compilation replaces the split history with class outputs and
representative indices, then clears duplicate transition rows.
The offline loop has no probe call. This is functional forgetting.
The runtime still reserves its original arrays. There is no claim
of secure erasure, or of recovering bytes from the stack.

## QEMU results and price of discovery

Six headless reduced-priority boots, GCC 15.2.0, QEMU 10.2.1, seeds
28111–28116. Each seed uses six panels per family, both arm orders and
a third control with reversed handles and complemented guard words.
The same paths and rings recur with fresh handle assignments and command
streams. The 144 cases are not 144 independent device designs.
Every primary panel required more than its current bit. There were
**954,720 correct primary output checks** across all arms and orders.
The erasing control remained at two classes without a split.

The [audit](discover_audit.py) reconstructed 6,300 individual splits
and their witness pairs from explicit decision paths. It checked
probe counts, letters, transcript fingerprints and every published
model byte. A separate search propagated distinguishability backwards
through pairs of actual states. All equivalence classes, outputs and
four transitions per state matched. That structural check covers
all future words beyond the 64 commands tested from each handle.

| Family | Global reads | Local reads | Global ticks | Local ticks | Paired saving | Spread |
|---|---:|---:|---:|---:|---:|---:|
| Compass paths | 28,560 | 17,444 | 594,059 | 463,954 | 19.7% | 21.5 pp |
| Directed rings | 28,560 | 16,999 | 526,077 | 370,395 | 29.8% | 2.0 pp |
| Mixed transitions | 16,235 | 10,975 | 290,622 | 280,410 | 3.0% | 6.0 pp |
| Twins | 11,050 | 7,736 | 230,102 | 210,931 | 8.8% | 5.2 pp |

Reads sum one order-averaged pass. Guest ticks are means per device.
Savings use the median of the six within-seed ratios. Spread is the
maximum absolute deviation in percentage points. Cold starts remain
in the path row. Local testing saved 37.0% of reads and 48.5% of
replayed actions (391,977 versus 761,119). Only rings cleared the
5% timing requirement after spread. The [decision](../../../../_research/gates/observer-minimum/026.result.json)
stops local tuning. No general speed advantage follows.

- Times include initialization, replay from source, tests, decisions,
  measurement counters, compilation, erasure, fresh requests, output
  publication and checking. The direct arm has the same access and
  workspace. The [ledger](discover_costs.json) separates learning,
  compilation and checked inference. Model logging and post-run grading
  are outside the timed task.
- Solver arrays 119 bytes, general registers 32, maximum nested stack
  88 including the probe and reset. **239 of 256 clean bytes, zero
  dirty bits**. The paired image uses 12,288 of 61,568 read-only bytes,
  including 9,724 fixture bytes. The separate harness provides inputs,
  answers, counters and a 16 KiB stack reservation. The writable
  segment including solver and reservation spans 18,784 bytes. No
  probe accesses the guard tape. The harness checks all 1,024 words.
- Host fixture generation including privileged graph enumeration,
  reset construction and serialization took 0.023 seconds total.
  Building and static checks took 0.710 seconds and launching through
  exit 0.907 seconds. These shared costs, guard checks, extra controls
  and independent oracle work are outside the solver ratios. There
  is no comparison to a solver given the supplier's private graph.
- [Plan](../../../../_research/gates/observer-minimum/026.plan.json)
  frozen at 03a621d84. [Runner](discover_run.py), [instrument](discover_guest.c),
  [serial records](discover_boots.json), [replay](discover.py) and
  [paired evidence](discover_pairs.json). Run the REPRO commands above
  here. The visual replay uses seed 28111 and the first local order.

## Next research decision

Keep the program open. Stop tuning this implementation. The next
question is whether a learner can replace the prepared reset set
with a cheaper, checkable source of counterexamples. Charge whoever
finds the missing history. Include a long ring and a genuinely dead
signal. Refuse an unconditional certificate if those observations
can still agree.
