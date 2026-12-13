# What does it take to act without learning the wiring?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 separate quoting, placing and using a minimum observer bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration

**The Compass can recover the setting while different pairings remain
possible, even after the last reply.** In a perfect eight-family panel
there are 315 possible wirings. After at most eight calibration answers,
one controller recovered every setting in every wiring with a single
arbitrary bad deployment reply. On 218 wirings it went into deployment
without knowing all the pairs.

In 3,468 of the 3,488 clean runs on those 218 wirings, at least two
wirings with different pairings still gave exactly the same transcript
for the recovered setting. The answer to the task was unique.

The [wiring invariance follow-up](../wiring_invariance/README.md)
checks whether every surviving wiring can give the same transcript
even under faults. It keeps the original placement and adds a reliable
question at five calibration endpoints.

[The earlier experiment](../unknown_geometry/RELAY.md) asked how much
shared evidence determines the price of recovery. Here even the shape
is supplied. Its price is known in advance. We hide which family
occupies which leaf. The [protocol](PROTOCOL.md) is at `3bfb7ffa`.

## Different jobs have different evidence costs

A family has two private settings. Its other letters group together
the settings from each sibling branch on the way to the root. The
controller knows each family's local frequencies and local names.
It can ask one family to present either private setting to another.
The recipient sends one reliable bit about the size of the class
containing that setting. Only that reply conveys information about
the correspondence. Families are individually addressable across calls.

After calibration the controller installs single-use copies. Each
copy can answer one binary question about its letter during a run.
The target is the exact family and private choice. Calibration ends
before installation. Up to one deployment reply may be inverted.

| Task on eight families | Minimum worst-case calibration answers | Worst deployment replies |
| --- | ---: | ---: |
| Quote the fully informed bill of 28 copies | 0 | No deployment |
| Place 28 copies for a controller later given the wiring | 6 | 8 with informed handoff |
| Place and run 28 copies without a handoff | 8 | 9 at this calibration budget |
| Place and run 28 copies at the fastest possible depth | 9 | 8 |
| Identify the four sibling pairs | 9 | No deployment |
| Identify the entire wiring | 9 | No deployment |

**Seventeen answers in total are necessary and sufficient** for
autonomous recovery at 28 copies when calibration and deployment are
charged equally. A controller can shift one answer from calibration
to deployment. Even choosing the stopping time separately on each
calibration branch cannot guarantee sixteen. This combined bound
was an exploratory follow-up to the separate costs in the protocol.

### How the Compass acts under uncertainty

It keeps all wirings compatible with the calibration answers. An
adaptive deployment tree carries each possible setting in each of
those wirings, with its remaining allowance for error. A candidate
that disagrees once survives. A second disagreement eliminates it.
The tree can finish as soon as all remaining candidates name the
same setting. Each question has to be executable on the same bank
for every surviving wiring.

The eight-answer strategy had 203 calibration endpoints. Of these,
97 identified one wiring, 102 left two, two left three and two left
four. Every ambiguous endpoint still had different possible pairings.
One shared policy was compiled per endpoint. The test included every
setting, no error and each possible faulty copy, including unused ones.

| Same 218 uncertain wirings, same purchased copies | Clean failures out of 3,488 | Failures out of 101,152 assignments |
| --- | ---: | ---: |
| Carry every candidate, nine replies available | 0 | 0 |
| Assume the first candidate, nine replies available | 746 | 21,290 |
| Assume the first candidate, eight replies available | 679 | 20,001 |

The controls were added after observing the ambiguity. Each assumed
policy was checked on its own selected wiring. These are exhaustive
counts under a specific deterministic ordering. They give no error
probability for other populations or other guessing rules. All 315
wirings together gave 146,160 successful assignments for the shared
policy. In 98,583 of those the wiring remained ambiguous at the leaf,
allowing for the possibility of one bad reply.

## A four-family example

Call the families A, B, C and D. Two of them form one sibling pair.
The remaining two form the other pair. Each family sees local counts
1, 1, 2 and 4. All three pairings cost 14 installed copies when known.
Give every family three and add one to either member of each pair.

Ask whether A and B are partners. A yes settles both pairs. A no
leaves AC with BD or AD with BC. Giving the two extras to A and B
works for either pairing if an informed controller takes over.
But consider C in the first wiring and D in the second. A sees a
partner in both cases and B sees the other pair in both cases. C and
D each lack the extra copy. An adversary can keep a private setting of
each alive on the same transcript. A shared controller cannot succeed
on that bank. Reversing the purchase gives the same obstruction.

| Calibration answers available | Minimum worst-case copies for autonomous recovery | Minimum worst-case replies at that bill |
| ---: | ---: | ---: |
| 0 | 15 | 9 |
| 1 | 15 | 8 |
| 2 | 14 | 7 |

One bit can reduce the time to act even when it saves no equipment.

## The law for repeated hidden pairings

Take m **known** four-family groups under a fixed binary tree. Hide an
independent pairing inside each. Let f be the maximum number of bad
deployment replies and k the available reliable calibration answers.
The minimum worst-case number of installed copies is

$$
M(m,f,k) = (8f+6)m + \max(0, m-\lfloor k/2\rfloor).
$$

Quoting the fully informed minimum takes zero shared answers.
Placing that minimum for an informed handoff takes m answers.
Using it autonomously takes 2m. The second result uses one
partner test per group. Without a test in a group, every pair
of its families could be siblings and two extras cannot cover all
three matchings. A test across different known groups gives a size
fixed by the top tree.

For one fault and four groups this gives 60 copies without shared
answers, 58 with four answers, and 56 with eight answers. At four
answers it is already possible to place 56 for an informed handoff.
The eight-family table above removes group membership as well, so
its calibration costs differ.

The [Lean proof](Action.lean) establishes the general lower bound
even for adaptive calibration and adaptive deployment. The matching
upper bound follows from an explicit fixed code in [stacks.py](stacks.py).
It concerns the number of copies. The fixed code can take more
replies than a latency-optimized policy.

## Evidence and limits

[How the bounds were checked](AUDIT.md) explains the obstruction,
the fixed code, the independent exclusion search and the total-cost
test. [Numerical record](results.json) and [FormalGen record](proof.json)
are separate. The finite depth comparisons are computational.
These experiments use synthetic letters on the catalytic tape.
They assume stable addressable observers, trustworthy calibration and
known local frequency lists. The repeated-group law requires known
group membership. No result here asserts a universal limit on what
arbitrary observers can learn.

Run in this directory using the managed disk-backed Scratch settings,
NumPy, rustc, Lean 4.35.0 and the Lab's FormalGen installation.

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
python3 -B -m unittest -v test_decisions
```

carrier: catalytic_tape
geometry: unknown sibling assignments and binary replies under bounded errors
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
