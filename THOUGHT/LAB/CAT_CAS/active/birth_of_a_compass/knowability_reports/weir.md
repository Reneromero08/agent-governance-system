# Weir | A failed correction becomes the next instrument

FRAME: readout
OFF-FRAME: inferring a reachable interference space and constructing a complete correction
CARRIER: catalytic_tape
REPRO: python3 -B audit_weir.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating measurements from the geometry of failed controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact linear software bench, no hardware claim

Research-Gate: diagnostic closure proof, feedback lower bound and silent failure

[Moonshot](GROWTH_TEST.md) · [Keel](keel.md) · [Protocol](WEIR_TEST.md)
59145734e · [Learner](weir.py), [bench](weir_check.py) and
[replay](audit_weir.py) e1df8a6f9 · [Ledger](weir_stream.jsonl) ·
[49-direction controller](weir.holo) · [Post-run verifier](weir_limits.py)

**The Compass worked out when it had enough directions to stop.**
It certified and canceled every reachable disturbance on 57 of 57
in-contract devices with the dimension hidden. On the largest, it
started with one preparation and installed 48 additional corrections.
Its predictions about unseen actions depended on a physical assumption
we supplied. One broken assumption produced exactly the readings of a
working device and a wrong certificate.

There is a separate result about who must choose the next experiment.
On a family from this test, **eight adaptive batches are necessary
and sufficient** for guaranteed control under the reading budget.
The lower bound allows arbitrary algorithms, unlimited reasoning
and any order of questions. It rules out substituting one fixed
experiment list. It gives no special status to our learner's algorithm.

## What the learner actually did

The only sample is a unit vector b. Four anonymous operations act on
a hidden finite real space. A word w generates v(w) by applying its
letters to b. The only calibration reading is the signed scalar
bᵀv(w). No intermediate readouts or mixed-word calibration calls.
Disturbances are arbitrary linear combinations of generated vectors.
The external job is to report their dimension and cancel any such
disturbance. The device supplies no success signal during learning.

Each operation is self-adjoint. Consequently one word followed by
the reverse of another measures their inner product. Reversal need
not undo a physical action. A read with the same word on both sides
gives its squared length. Let u_i be the mutually orthogonal
corrections installed so far. For candidate preparation v measure

    remaining energy = ⟨v,v⟩ − Σᵢ ⟨v,uᵢ⟩² / ⟨uᵢ,uᵢ⟩.

If the value reaches zero, every remaining term must vanish. The
learner skips those readings. If positive after all corrections,
the surviving vector v − Σᵢ uᵢ ⟨v,uᵢ⟩ / ⟨uᵢ,uᵢ⟩ becomes a new
instrument. Its recipe is a linear combination of actual preparations.
Every overlap used to build it is paid for by individual word calls.
The newly retained word generates another set of experiments. A device
change retains only a preference for previously useful routes. All
scalar evidence must be bought again.

**Why stopping is sound.** Every tested extension lies in the final
span, either because it already lay inside or because it was added.
Testing all four extensions of every retained word therefore proves
invariance under every action by linearity. The span contains b.
Induction covers all finite future words. The retained words themselves
are reachable and independent. This supplies both bounds on dimension
without receiving an upper bound. For rank n the construction uses at
most 4n(n+1) terminal calls and words of length at most 2n. These are
guarantees conditional on fitting the resource caps. With no finite
closure a cap must terminate the search as unresolved.

At deployment the controller measures the unknown state along each
retained word via reversed operations, combines those scalar values
and subtracts the projection by injecting multiples of stock words.
The independent grader closes the actual matrices forward using integer
elimination. It verified every proposed residual and executed the saved
controller on that independent basis and one dense mixture per device.
Linearity extends the basis check to every mixture. The implementation
uses the checked adjoint identity to evaluate the sensor and charges
the full reverse path. Only the scalar return buffer and archive use
restored byte loans. State preparation and copies are supplied primitives.

## Why a fixed experimental script cannot cover this family

Consider paths whose successive edges carry different neighboring colors
from four names. A color swaps the endpoints of every edge of that
color and annihilates each unmatched axis. Stock is the root. There
are N = 4 × 3^47 = 106,355,257,435,830,013,151,148 length-48 routes.
Pair each with its truncation at 47 edges. Even if told this promise,
a planner must distinguish the two dimensions, 49 and 48. We tested
one such pair in the stream. The following proof covers the family.

1. **A word tests at most one prefix.** Walk from the root. If the
   next letter matches the edge just behind you, step back. Otherwise
   it must describe the next forward edge. Revisiting a position with
   inconsistent requirements kills the signal. A word ending away
   from the root also returns zero. Every other word returns one
   exactly when the route begins with its deepest required prefix.
   The post-run checker compared this rule to 289,433 small walks,
   including every word of length at most six and route through depth three.
2. **One batch of q words has at most q+1 answer patterns.** True
   prefixes on the same route are nested. The longest true prefix
   determines all other answers. Include the all-negative pattern.
   Repeated and impossible questions cannot increase this bound.
3. **Every long route needs its own transcript.** Until a question
   tests the entire long route successfully, it and its truncation
   have identical answers. The successful full-length test identifies
   that one long route uniquely. A fixed list therefore needs at least
   N words even to guarantee the correct dimension. Allowing arbitrary
   long single words leaves this argument unchanged.
4. **Adaptive budgets also have a bound.** At a node spending q,
   multiply q+1 by the largest possible subtree capacity with the
   remaining budget. Induction bounds the leaf count by the largest
   product of (qᵢ+1) over a single budget-feasible path. This covers
   answer-dependent batch sizes. Balance the factors since transferring
   one unit from a factor exceeding another by two increases the product.
   Seven batches spending at most 10,000 have capacity at most
   12,202,275,782,968,589,890,000, below N. On a uniform route and
   fair choice of long or short, seven batches achieve at most 55.74%
   accuracy, even with randomization. Each pair correct on both sides
   consumes a distinct long transcript. Average over random seeds.
5. **Eight suffice.** Test extensions in six-edge blocks using each
   proposed prefix followed by its reverse. The first costs 972
   queries, subsequent blocks 729 each. This decides the length in
   6,075 calls. For full control also test the 243 five-edge extensions
   in the last batch, recovering the missing short prefix if needed.
   Total 6,318 readings and 340,686 letter applications. All prefix
   samples are then unit axes, so they directly furnish the controller.
   Longest query 96. The verifier checks both final outcomes.

The eight-batch solver is a separate path-specific construction. The
live learner received neither the path model nor this scheduling rule.
For both lengths its general bound is at most 9,800 queries and 98
letters. For variable depth k the same argument compares 4 × 3^(k−1)
against (1+B/r)^r for r adaptive batches and B calls. A quadratic
budget eventually defeats every fixed batch count as k grows. This
scaling statement allows the word and bank caps to grow as well.

[Lean](Weir.lean) and [FormalGen](weir_proof.py) checked five supporting
results. They cover encoding by a common strongest positive test,
product bounds including seven budgeted factors, and the length-only
upper bill. An altered inequality was rejected by the statement lock.
The walk reduction, decision tree argument, Euclidean closure and
experimental code are outside Lean.

## Which discoveries were necessary?

On the long route every raw word gives zero or a single axis. The
first possible preparation of axis j requires at least j operations.
The 49 preparations installed were exactly the successive prefixes.
Every route to the next axis passes the prior one. Removing the
availability of any such raw direction leaves a dimension that no
other raw direction can sense. This physical dependency does not
force a planner to learn or store each intermediate word first.
A long query can traverse many without separately identifying them.

Deleting any of the 465 matched correction terms leaves its own
orthogonal direction uncorrected. With a ban on every proportional
**raw sensor** and unrestricted replacement, 357 were indispensable
on paths and the unit device. All 108 on dense and padded devices
had alternative spanning sets within one extension of the installed
bank. These figures answer different counterfactuals. Replacing the
whole learning rule by direct adaptive Gram calculations retained
every basis. There are 48 successive preparation steps, a worst-case
requirement of eight batches on the pair family, and **zero certified
irreplaceable autonomous inventions**. We supplied the self-adjoint
interface, projection rule, word operations and search order.

## Costs, transfer and falsifiers

| In-contract policy | Solved | Readings | Letters | Compact log bytes | CPU seconds |
|---|---:|---:|---:|---:|---:|
| Live | 57 | 9,436 | 265,489 | 334,301 | 0.180 |
| Cold | 57 | 9,436 | 265,489 | 334,306 | 0.181 |
| Adaptive Gram, all coordinates | 57 | 16,716 | 527,448 | 647,220 | 0.254 |

CPU columns include the negative twin. The direct arm uses the same
orthogonal update code with early termination disabled. A direct solver
with the same early exit can duplicate live. Live used 27,193 dot terms,
19,590 coefficient updates and 3,891 divisions during calibration.
The continuous bank changed 43 logs and saved zero calls on every
device. Transfer of an experiment order has no demonstrated benefit.

Across the 44 paths a specialist that knows the graph family can just
test the next legal colors until none succeeds. It needs 1,112 calls
and 25,408 letters versus live's 7,162 and 256,267. On the deepest
case that specialist uses 148 calls in 49 batches versus live's 1,954
calls. Fewer rounds and fewer total calls are different objectives.

The 522 live deployment checks used 9,594 scalar readings with 156,156
reverse letters, 934 nonzero injections with 8,019 forward letters,
14,772 projection terms and as many coefficient updates. Calibration
transport used 108,828 bytes in contract, 3,592 peak. Record CPU
seconds including the broken twin were 0.027 for transport, 1.912 for
verification across arms and 2.587 total. Peak process RSS 420,704 KiB
on record. The separate post-run checks took 0.250 seconds. These
software costs are descriptive.

All six padded controls retained their original reachable dimension
despite three extra hidden coordinates. A first post-run assertion
expected identical warm logs too. It failed on device 45 because the
incoming route preference changed. With the same empty bank all six
pairs have identical logs. The scored experiment was unchanged.

Finally compare a single identity coordinate to a device adding an
unseen second coordinate on action 0. The lower shear sends (x,y)
to (x,y+x). All words still read one on stock. The controller stopped
at rank one on both, missing the second basis vector and the dense
mixture on the broken twin. No amount of the same scalar calibration
can detect this leak. The danger is a missing return path.

**Stop this panel.** A next mechanism would have to earn access to a
return path or certify which part of the external task is still possible
without it. Changing the order of familiar questions cannot resolve
the identical traces.

```sh
python3 -B -W error audit_weir.py check
python3 -B -W error weir_limits.py
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B weir_proof.py
```
