# Can phase make a geometry generative?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube

**A reader can generate new observations from a history of relative
phase changes. Its final phase alone can lose the best next move.**

In this experiment the sender tracks directions and nulls. The
recipient gets a message of at most three bytes, a shared clock and
a large codebook. Without seeing the original readings or the actual
hidden world, it generates the exact distribution of the next three
draws. We tested eight histories with two policies. All **30,882**
public transcript probabilities matched direct enumeration.

This is an explicit construction in the [20-draw game](../frequency_memory/README.md).
We supplied the update law. The same probability model also works
using ordinary integer counts.

[Protocol](PROTOCOL.md) · [Codebook extension](CODEBOOK.md) ·
[Generation extension](GENERATION.md)

## A complete turn can hide evidence

Each world is a box containing four distinct three-bit cards. Draw
one uniformly with replacement and hide one random bit. The two
visible bits specify an edge of the cube. Once in 20 draws, the
reader can pay to see that edge's actual endpoint. The goal is to
prove whether the box contains all three singleton cards. The
reader keeps collecting pairs after purchase and defers whenever
the consistent boxes disagree. The 41 protected readings cost 287
attempts under the earlier independent measurement law.

Write X for `*00`, Y for `1*0`. The next offer is `0*0`. The star
marks the missing bit, with A, B and C in that order.

| First ten readings | Buy now | Wait | Optimal choice |
|---|---:|---:|---|
| Nine X, then Y | 54.64% | 50.60% | Buy |
| Nine Y, then X | 46.74% | 49.47% | Wait |

Every prior wait was strictly optimal. Both records leave the **same
45 boxes**. All 45 final directions agree, even before discarding
a common phase offset. The weights of 20 of those boxes differ.
We compared each of 66 unordered edge pairs with all 12 next offers
in this nine-versus-one design. **72 of 792 comparisons** gave a
strict reversal with both histories still unspent. This is a
constructed test, not an estimate of how frequently this happens.

For the box `{000,100,010,001}`, X has two possible explanations
and Y has one. Against the even parity reference, X adds 45 degrees
and Y subtracts 90. The two final directions are both 315 degrees.
The number of hidden paths explaining those readings is **512 versus
2**. These are likelihood weights before normalization. The policy
uses all 45 weights. [Ordered histories and exact values](loop.json)

## How relative phase generates the weights

For each candidate box give an endpoint sign +1 if present, −1
otherwise. These are phases 0 and π. Adding each to a fixed reference
and dividing by two gives 1 or 0. Mix the two branches a quarter
turn apart. For endpoints x and y of the current edge, the factor is

```text
z = (1 + sign(x))/2 + i (1 + sign(y))/2.
```

| Compatible endpoints | Factor | Direction | Squared magnitude |
|---|---:|---:|---:|
| Neither | 0 | Null | 0 |
| First only | 1 | 0° | 1 |
| Second only | i | 90° | 1 |
| Both | 1 + i | 45° | 2 |

The squared magnitude counts the ways to observe this edge. A
new reading multiplies the factors. The sender can avoid measuring
magnitude entirely. A null excludes the box. For each survivor,
count transitions between an axis and a diagonal. An axis-to-axis
turn or diagonal-to-diagonal turn adds nothing. Each change of class
doubles the likelihood. After c changes it is proportional to
`2^c`. This is a count of transitions, not just the number of full
turns. The log weight is stored separately from the current direction.

The even parity box contains exactly one endpoint of every edge.
Referencing it removes arbitrary common phase rotations on our
eight-ray grid. The other parity box works too. Changing the
reference independently by 45 degrees corrupts every non-null tick
in the local test. Mixing the two branches half a turn apart instead
of a quarter destroys all 180 double hits among the 840 box-edge
cells. In-phase mixing gives squared magnitude four for those cells.
Both quarter turns give the correct counts everywhere. The reversible
sign table uses 1,680 borrowed bytes. We verified restoration by
SHA-256. [Phase tests](rays.json) · [Update code](rays.py)

## What can a second observer recover?

The sender sees 840 exact pairs of anonymous partial readings and
full cards across the calibration ensemble. The recipient sees only
10,080 ordered pairs of anonymous partial readings from the same
box within each pair. No endpoint names are shared. The two local
alphabets are independently shuffled. The recipient recovers which
readings touch by counting their co-occurrences. Three mutually
adjacent readings identify a vertex because the cube has no triangles.

There are 48 incidence-preserving dictionaries. One shared reading
leaves four. Of 66 possible pairs of distinct matches in each frame,
48 identify the dictionary, 12 leave two candidates and six leave
four. We use two adjacent matches outside the four earlier challenge
prefixes, the wraparound pair and their test offers. The recipient
learns its task corner after transfer. The sender has no policy,
target corner or next edge. Registration uses exact aggregate data
outside the 287-attempt game. [Registration audit](incidence.json)

| Transfer cases | Trajectories across 48 frames | Disagreements with replay | Changed choices using wrong maps |
|---|---:|---:|---:|
| Four earlier challenges | 8,544 | 0 | 288 / 576 |
| Two matching phase records | 4,224 | 0 | 96 / 288 |
| Two matching forecasts | 1,440 | 0 | 144 / 288 |

The last two histories were found later and share some registration
symbols. Each case tests all 12 possible next actions and one sampled
suffix for every compatible box and current endpoint on its designated
offer. The trajectories reuse the same suffixes across coordinate
frames. We compare purchase time, exact remaining family and final
answer or deferral. The wrong maps match the first calibration and
fail the second. Separately, all 40,320 frame, box and edge combinations
preserve the compatible endpoints, so every subsequent observation
update commutes with the fitted translation. [Transfer record](relay.json)

## The cost of sending a belief

The sender can group histories by their complete posterior. A
positive box weight is a power of two. Both parity boxes always
have weight one, so normalization cannot identify different exponent
vectors. For the surviving family, each exponent is a linear function
of the six independent vertex-touch totals and the clock. The
[compiler](book.py) selects at most six independent box rows, checks
reconstruction on each input edge and assigns a dense address to
every reachable exponent vector within its family.

Across the 20 public times, **141,120,525** possible histograms
reduce to **44,159,047** distinct time-indexed posteriors, with no
conflicting actions in any class. At the peak, 13,756,791 addresses
need **24 bits**. This is the minimum fixed width at that time for
exact posterior transfer. Four prior readings require 11 bits. The
wire format rounds up to two or three bytes for the test histories.

The codebook costs **264,954,282 bytes** for the compiled key and
action arrays alone, excluding indices and working memory. A
[separate MEM-02 calculation](../../../../HORMIGUA_MESSAGE_BOARD.md)
reports 23 bits at peak when preserving only the surviving family
and future policy with a delayed task. The policy can forget
differences a generator still needs. [Codebook counts](book.json)

## Identical forecasts, different futures

Two records agree on all eight probabilities for the next **full**
card and all 12 probabilities for the next partial reading. Each
has 20 surviving boxes. On seeing `01*` the best actions differ.

| First five pairs | Buy now | Wait |
|---|---:|---:|
| `*00 *00 1*0 0*1 1*1` | **90.64%** | 89.90% |
| `*00 *00 1*0 *01 *11` | 58.40% | **79.99%** |

For instance, both predict `*01` next with probability 44/480.
The probability of `*01` twice in a row is **68/5760** in the
first history and **52/5760** in the second. All earlier waits are
strict. [Forecast witnesses and scan limits](forecasts.json)

**Predicting each edge and its immediate repeat suffices to recover
the entire posterior under this law.** This uses exact probabilities,
not estimates from a pair of observed draws.

1. Let k be the number of compatible endpoints of edge e in a box.
   The one-step probability gives the mean of k divided by 12. The
   immediate-repeat probability gives the mean of k squared divided
   by 144, since the same box persists. For k in {0,1,2}, the expression
   `2 + k² − 3k` is two exactly on a miss and zero otherwise. Thus the
   forecasts identify every edge that all surviving boxes must meet.
   Intersecting these constraints recovers the exact family. Every
   previously observed edge is among them, and none exclude a survivor.
2. On this common family the two histories have log weights f and g,
   each a sum of earlier `k − 1` values. Equal one-step forecasts
   imply equal posterior means of both f and g. For each ordered pair
   of boxes i and j, put `u = f(i) + g(j)` and `v = g(i) + f(j)`.
   The product `(2^u − 2^v)(u − v)` is nonnegative. The mean equalities
   make their sum zero. Thus u equals v on every pair. Taking j to
   be a parity box gives f equal to g everywhere.

## Generating the next three draws

From each of the eight transferred records in one frozen frame, the
recipient constructs the full distribution for the next three draws.
It can sample a path with an integer ticket. For a purchase, it
conditions on the actual endpoint starting with the weight **before**
the pair. Counting the pair again biases the answer.

The [generative test](generation.json) checked 13,824 passive and
17,058 adaptive public transcript probabilities against 1,002,240
literal continuation evaluations, including both modes. Redrawing a
new hidden box from the initial posterior at each step preserves
the first forecast and misses all 96 tested repeat probabilities.
The persistent world and update rule both matter.

## Verification and scope

[Phase.lean](Phase.lean) checks the local phase law, accumulation,
transport by induction, both numerical reversals and width inequality.
[Repeat.lean](Repeat.lean) checks the missing-mass identity, transfer
of forced edges, and uniqueness on the common support using a parity
anchor. [FormalGen and Lean 4.35.0](proofs.json) checked the files.
Python supplies the finite search, witness construction, codebook,
mapping and generated probabilities. The proofs do not verify the
Python implementation. No physical system, neural oscillator,
computational speedup or universal ontology was tested.

Run from this directory with Python, NumPy and Lean 4.35.0 available.
Use `--formalgen` with the Lab's managed disk-backed TMPDIR to repeat
the wrapper's separate kernel invocation.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B run_phase.py check
python3 -B run_phase.py replay --formalgen
```

## Next step

Give the recipient finite, noisy samples in place of exact calibration
counts. Require it to withhold transfer if two surviving dictionaries
give different next actions. Measure the extra observations needed
to choose correctly, with the sender's task and next offer withheld.

carrier: catalytic_tape
geometry: relative phase changes, posterior equivalence and future observations
tape-native loop: borrow, shift signs, extract phase classes, restore and verify
repro: python3 -B run_phase.py check
hardware dependency: none
