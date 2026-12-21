# Harbor | The same belief can require two memory states

FRAME: readout
OFF-FRAME: deciding which pooled sensor to buy after a stream of readings
CARRIER: catalytic_tape
REPRO: python3 -B audit_harbor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated control distinctions and transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software relay, no hardware claim

Research-Gate: diagnostic finite synthesis and exact counterexamples, no tuning

[Moonshot](GROWTH_TEST.md) · [Protocol](HARBOR_TEST.md) 7c5cec78e ·
[Learner](harbor.py), [relay](harbor_relay.py), [audit](audit_harbor.py) and
[verifier](harbor_check.py) a026bcf3c · [Ledger](harbor_stream.jsonl) · [Packet](harbor.holo)

**The Compass compiled an optimal nine-state controller. Every correct
deterministic controller of that size must encode two identical beliefs
differently.** Here belief means the joint distribution of the original
and surviving signals. Even adding the time and any fixed window of recent
observations to that distribution cannot give a unique encoding at this
size. The controller can use either of two equally good actions in the
shared situation. It needs the freedom to arrive there in two ways.

This concerns a stationary machine with a fixed initial state and no
external clock or side channel. It must work at every positive stopping
time. The distinction saves **states**. Nine and ten both fit in four
bits. There is no information gain once the full belief is known.

## What it chose

Start with [Estuary](estuary.md). Each encounter replaces three binary
junctions with three new ones. Record only the sum of the outgoing and
incoming counts. For example 2122 means four successive readings
2, 1, 2, 2. At an unknown time the job ends with a choice between two
experiments. An experiment (k,r) counts k current bits and r of two
independent fresh bits. Fill unused slots with bits revealed by the
final reference. A separate decoder will use the complete readings to
certify as many initial subset totals as it can. Only the controller
making the purchase is memory limited.

Every two-experiment menu can arrive. Score uniformly over distinct
supported (initial,current) word pairs, with the four possible extra-bit
settings equally weighted. This measure follows Estuary. It can differ
from weighting by the number of whole trajectories. At the two histories
below even those two measures agree.

| Initial count | Counts after 2122 | Counts after 3211 | Whole trajectories per route |
|---:|---|---|---:|
| 1 | 1,0,2,0 | 2,0,1,0 | 27 |
| 2 | 0,1,1,1 | 1,1,0,1 | 81 |

There are exactly 12 possible pairs of initial and current three-bit
words. Each pair occurs nine times along **each** route. The Compass
finishes in codes 1 and 4 respectively. Offer (1,0) versus (3,2).
One code chooses the first and the other chooses the second. Each
would certify 12 answers summed over the same 48 equally weighted
possibilities. Offer (1,0) versus (2,2) instead. Both codes choose
the first, which certifies 12 versus 6. So this is still a useful
decision point. The forced disagreement occurs on a tie.

## Why the split is compulsory

I extracted the following proof after freezing and scoring the controller.
[Independent replay](harbor_split.py) expands bit histories directly.
Its [certificate](harbor_split.json) lists 75 pairs, each with a feasible
common continuation and menu that force opposite choices. No controller
can give both histories in any such pair the same code. Replaying the
nine-state table reached 163 support/code pairs and checked all 36 menus
after every possible transition. Closure covers arbitrarily long histories.

1. The nine histories **1, 11, 2, 4, 12, 22, 33, 112, 223** conflict
   pairwise. All 36 pairs separate immediately or after one more reading.
   Nine codes are necessary. Name them by these histories.
2. Write A for the code after 1 and B for the code after 11. The other
   39 exclusions force 32 to use the code of 2, force 21 into {A,B},
   and force 111, 122, 1122 into A, A, B respectively. These implications
   use only conflicts against the nine anchors, with no assumption that
   the controller encodes beliefs uniquely.
3. Reading 1 swaps A and B. Reading 22 leaves either unchanged. Starting
   from the common code after 2 or 32, both read 1 to enter the same
   member of {A,B}. One route then reads 22, the other reads 1. Thus
   **2122 and 3211 must end in opposite codes**. Menu (1,0) versus
   (3,2) forces opposite actions at the anchors, with scores 28 versus
   24 after 1 and 12 versus 16 after 11.
4. Append 11 any number of times to both routes. Each pair of readings
   returns each code to itself. The current count alternates between
   zero and one. Each current word in the final distribution has exactly
   three times the previous multiplicity after each pair. The common
   distribution is unchanged. The last N symbols can therefore agree
   for any finite N while the codes remain different.

This is a two-state cycle inside a learned controller. We can give
phase a precise meaning here as position in that cycle. An update can
preserve the distinction long after the evidence that put the controller
there has disappeared from its recent input. There is no claim of a
physical phase, or that every observer needs this distinction with
unrestricted resources.

[Four Lean lemmas](Harbor.lean) establish separation, exclusion at
saturation, the conditional split for arbitrary shared repetitions
and the multiplicity arithmetic. [FormalGen](harbor_proof.py) rejected
a changed swap premise. The finite exclusions, probabilities and
deployment check are independent Python enumerations outside the kernel.

## What the learner generated

I supplied the reachable transition diagram of its own possible-world
sets, anonymized as numbered handles, and access to pairwise scores
through a comparison service. The model generator uses population
symmetry. The learner receives no count formulas, anchor list, cycle,
stage count or code assignment. It starts by attempting a single code.

When decisions conflict it adds that menu as a test. When an update
would put incompatible successors together it prepends the offending
reading to a previous test. Each new test also looks for disagreements
elsewhere. Greedy grouping permits a support to occur in several groups.
The selected group after each reading is deterministic. Only transitions
and purchases are needed to run the controller. I supplied this whole
repair strategy, the menu, the operation of prepending and the termination
criterion. The learner chose which tests, which continuations, when to
rebuild, which overlaps and what to buy. I recognized and proved the
two-state invariant afterward.

The library persists through .holo. Its recipes are strings of symbol
indices and a menu index. When d changes, a menu index can denote a
different physical comparison. The controller checks each proposed
reuse locally. The archive has 65 recipes. It selected 158 prior
recipes among 223 test promotions. On sum4 a new comparison at slot
54 generated continuations 1 then 11. All three tests were shortest for
their respective witnesses. Cold replay of fresh3 achieved four such
levels. These lengths measure dependence inside the procedure.

**Zero irreplaceable autonomous inventions.** Cold synthesis reproduced
every deployed table byte for byte. On the 17 fresh completions live
synthesis installed 45 tests versus 51 cold. Both asked every one of
47,880 available comparisons. The archive changed which internal tests
the Compass pursued and saved no external evidence. This is a compiler
for a supplied model. Its private experiments do not grant new physical
access.

## Entire frozen stream

| Group | Completed | Full handles | Preserve feasibility and all signs | Learned codes |
|---|---:|---:|---:|---:|
| Exact sums d=2..6 | 4/5 | 298 | 124 | 91 |
| Binary laws d=2 | 256/256 | 3,067 | 1,080 | 350 |
| Fresh ternary laws d=3 | 17/24 | 1,347 | 172 | 54 |

Totals sum over completed devices. The 160-handle cap refused sum6 and
fresh indices 5, 6, 8, 10, 11, 12, 13. No controller result on these
eight. All 277 returned tables passed the independent word-level and
symbol-renaming checks. Preserving feasibility and ties is a harder
job than selecting an optimal experiment. It used 19 states on sum3
versus 45 raw handles and 9 learned states.

For the 256 binary response laws with first cell fixed to zero,
170 allow a constant purchase policy per menu, 80 need two states and
six need three. All 16 binary two-code transition tables were checked
per law with arbitrary optimal output choices. The learner returned
three states on binary69 and binary81 where two suffice. Its other
254 sizes are optimal. On 12 laws every successful two-state table
requires overlap. The learner found ten. A post-run reachability audit
found **all** overlap in those successful two-state tables occurs
where no future comparison can ever have a strict preference. That
weaker effect motivated the stronger exact-sum analysis above.

## Full bill and stopping rule

Diagram generation considered 110,021 count extensions including the
eight refusals. Both compilers used 32,556 individual probe scores and
112,854 pair comparisons each, including byte loan and restoration.
The service is a model computation. No experimental hardware was run.
The live and cold columns include compilation, excluding .holo and
verification.

| Work | Live | Cold |
|---|---:|---:|
| Compilations | 500 | 506 |
| Pair checks during test promotion | 703,154 | 728,793 |
| Symbol steps evaluating tests | 18,541 | 15,605 |
| Prior recipe trials | 1,536 | 0 |
| Record CPU seconds | 1.035 | 1.054 |

The packet cost another 0.157 CPU seconds, 621,490 cumulative bytes,
14,617 peak bytes. Diagram cost 0.020 and the reference checks 0.663
CPU seconds. Process peak RSS 420,704 KiB on record. The verifier
covered 6,884 reachable support/code pairs for live alone. Timing is
descriptive. Sum3 has 9 × 7 transitions and 9 × 36 action bits, or
576 bits in a direct four-bit transition encoding plus a four-bit
runtime register. The complete device diagram, training, memory and
independent audit dwarf this deployed register. No speed claim.

Stop this census. The next barrier is whether a learner can discover
the need for a second encoding when it must acquire its own diagram.
A convincing test would require a self-chosen observation to affect
which future observations are accessible, with the cold alternative
given the same total resources.

```sh
python3 -B -W error audit_harbor.py check
python3 -B -W error harbor_split.py check
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B harbor_proof.py
```
