# How much of the map does the Compass need to remember?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh memory242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure prior information for reliable 94-sample navigation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds

**A 39-byte map learned during the ordinary 109-reading run brought
every replay down to 94 live readings.** It preserves a few local
rules about which levels can safely arrive together. The Compass
still measures all 76 levels and certifies the island map after each
arrival. It can forget the actual wave readings between runs.

![Levels used for refitting and the cost of keeping each kind of prior](MEMORY242.png)

## Learn once, then replay

In the [previous comparison](RELIABLE242.md), calibration used a
dedicated pass over all 76 first sites. This time the [learner](learn_prior242.py)
takes the first reading of each level from a completed spectral run.
It sees neither the later sites nor any cost, membership or gas labels.
The first run costs 109 and already answers the live task. Learning adds
zero wave queries. Two complete deployments cost 203 instead of 218
for two spectral runs.

The learner checks which uncertain triples can be resolved by certain
paths and which competing bridges must be considered first. It retains
four groups of 10, 10, 7 and 7 IDs. The [encoder](prior_codec242.py)
turns their relationships into the [39-byte file](compass242.prior).
The [planner](compass_reliable.py) uses the decoded rules only to schedule
arrivals. It preserves the first choice, tries to honor the second,
and rearranges the rest within each group's own slots. The live reader
resolves simultaneous disputes in order of increasing midpoint spread.
Only its own paid, nested observations certify membership.

For example, ask for 6 followed by 49. Both 49 and the next proposal,
50, would make 94 impossible. The planner moves them to the back before
sampling either one, takes 51 second and finishes at 94. This example
is reproducible from the packed file and the live instrument alone.

~~~bash
bash ../compass_cpu.sh memory242.py --propose 6 49
~~~

| Replay panel | At 94 | Original second choice kept |
|---|---:|---:|
| Every start, both directions | 152 / 152 | 152 |
| Same test with matched within-role permutations | 152 / 152 | 149 |
| Every ordered pair proposed first | 5,700 / 5,700 | 5,676 |

The 24 exceptions in the last row are the two orientations of the
[12 blocked openings](RELIABLE242.md). Twenty-three required one
postponement and one required two. Forcing both choices in those cases
still rules out 94 under the fixed site order. No start or direction
was selected by comparing completed costs.

The [run ledger](memory242.json) seals the query traces before grading.
An independent integer interval checker and the archived reference
verified all 456,304 replay prefixes. These are repeated tests of the
same levels, with overlap between panels. Each final map has 10 islands
and 13 isolates. A single gas replay of the common final map under each
of the nominal and stress conditions recovered 30 warnings and 14 actual
ambiguities in 1,356 gas scalars per condition.

## Which prior readings are essential?

If given the addresses, the Compass can reconstruct the exact same
packet with **34 first-site measurements**. We withheld all other sites
from this refit. A known list thus gives a separate 34 + 94 = 128 option.
The list itself fits in 72 bits as the rank of a 34-element subset of 76.
The first deployment used all 76 first sites to discover that list.
The refit does not give a blind 34-reading way to discover it.

The minimum depends on the interface. We fix the [existing planner](compass_reliable.py),
its refinement rule and its fixed site order. A mask chooses the IDs
whose first-site intervals the planner receives. Each omitted ID gets
its own isolated sentinel during planning and stays in its requested
slot. Require exact acceptance of all feasible first pairs and refusal
of exactly the blocked ones before any live read. The suffix following
a feasible opening can be arbitrary.

The [lower-bound checker](check_memory242.py) accounts for 34 IDs.

1. **15 IDs** occur in the blocked pairs. Omitting an endpoint makes
   the matching pair indistinguishable to the planner from an opening
   with an unrelated outside ID.
2. **15 more IDs** have a feasible opening that makes them risky in
   third place. Omit one and request it third. The reader then spends
   a refinement outside the pairs already required by the
   [94-sample bound](GAP242.md). For instance, request 65, 74, 1.
3. **Four more** are needed in three independent regions. The regions
   of size 23, 7 and 8 already require 18, 6 and 6 of the IDs above.
   Exhausting the cheaper local choices requires at least 2, 1 and 1
   more respectively. The learner chose 21, 75, 62 and 33. This
   counts required slots without assuming a unique solution.

The matching upper bound uses local checks. In the regions of size
13, 10 and 7 with internal disputes, the checker inspected 6,557, 451
and 42 permitted subsets of size at least three. Every internal
dispute had a certain path when needed. Only one possible bridge
remains between the first two regions. The six orders of its three
members all cost one extra reading. The other unresolved regions
cost seven, four and six extra readings in all 10,368, 24 and 120
admitted local orders respectively. Their total gives
**76 + 1 + 7 + 4 + 6 = 94**. This finite check uses the fact that
narrowing an interval never creates a possible triple across regions.

### Do the same 6,004 trials alone rule out smaller masks?

Yes, with the same opening requirement. A separate
[search](panel_memory242.py) starts over using only the 15 veto
endpoints as mandatory. It projects the actual feasible requests
into each possible region. Fitting a subset can only remove possible
triples. Every rule and every live dispute therefore stays in one
region. Interleaving other regions preserves the order of that
region's slots and cannot reduce its share of the five disjoint
[GAP242 pair costs](gap_witness242.json).

Any mask of size at most 33 must fall short in at least one of the
three regions. The [search ledger](panel_memory242.json) covers all
15,914 choices below 20 in the first, one below 7 in the second
and 247 below 7 in the third, after requiring the veto endpoints.
Of these 16,162 local masks, 5,815 split the endpoints of a required
veto across independent rules, 2,613 rejected a feasible request
and 7,734 spent extra readings. A split cannot single out the blocked
pair, since each endpoint must be accepted when paired with an
unrelated outside level. The search records the first failure per
mask and hashes the witnesses for reproduction. It retries deferred
searches where necessary. A search cutoff never counts as a failure.

The local alternatives reuse the archived wave observations. This minimum
assumes the planner must also handle arbitrary proposed openings.
A planner required to handle only the 152 unpermuted ring requests
would have a weaker task.

## Counting stored bits

The [standalone map](compass242.prior) contains 24 bits for the
header and block boundaries, 200 for the ordered IDs, 84 for the
last certain and possible neighbor positions within each block,
and 3 for bridge priority. That gives 311 bits plus one padding bit.
The neighbor positions are monotone in the selected contrast order.
The decoder reconstructs the triples using the public roles. The
39 bytes exclude the decoder, the public instrument and working memory.
This is a tested upper bound on stored advice.

For a different question, suppose both sides already know an anonymous
pattern. How many fixed-length bits identify the right assignment of
names under **all** permutations within the 43 earlier and 33 later
roles? Write `(n)_k` for the number of ordered selections of k different
names from n. Count assignments, divide by name swaps preserving the
relation, then round the base-two logarithm up.

| Shared pattern | Distinct assignments | Exact bits |
|---|---:|---:|
| Opening veto graph only | `(43)_7 (33)_8 / 8` | 74 |
| Full reduced relation of viable arrival sets | `(43)_15 (33)_19 / 16` | 160 |

A viable set obeys the local rules and admits a continuation to the
full block. The four factors can be recovered from the relation itself.
Join two IDs if, from some viable set, flipping either membership alone
preserves viability while flipping both breaks it. The checker finds
four connected factors with different (size, viable set count) pairs
(10, 831), (10, 501), (7, 66) and (7, 98). Therefore no two factors
can exchange places. Exhausting swaps consistent with role and subset
frequencies leaves four independent interchangeable pairs, (1, 19),
(15, 31), (49, 50) and (44, 46). The [binding code](learn_prior242.py)
packs these pairs as unordered choices and the other IDs as singletons.
The resulting 20-byte word decodes to the same viable sets. The veto
graph has eight symmetries by a separate enumeration.

The practical distinction is that IDs 65 and 74 can safely open a
run, yet letting 1 arrive immediately afterward can waste a reading.
An observer that remembers only which pairs to veto has no instruction
about this third choice.

The 74-bit code would answer only the opening question. The 160-bit
word requires the shared pattern. Neither length is added to the
standalone file. A different planner could preserve the 94-reading
outcome with a different relation. These counts do not establish a
universal minimum across programs or a bound on computation time.

## Scope and reproduction

This retrospective calibration uses the [same numerical Picard packets](SPATIAL242.md).
The site order remains 0, 1, 3, 2 with the 0.0016 residual allowance and
rounding bounds. A triple must include a Study 242 member and fit within
a contrast spread of 0.088300495313. Correct identity binding matters.
There is no independent band, physical black-hole measurement, new wave
fit or Lean claim here. All proofs above use executable finite checks.

Use the existing Study 242 environment and disk-backed managed Scratch
from this directory.

~~~bash
bash ../compass_cpu.sh memory242.py --check
bash ../compass_cpu.sh panel_memory242.py --check
bash ../compass_cpu.sh -m unittest -q test_memory242 test_reliable242 test_arrival242 test_gap242
bash ../compass_cpu.sh figure_memory242.py --check
~~~

carrier: catalytic_tape
geometry: which arrival sets admit a continuation at the final sample budget
tape-native loop: borrow the role column, mark arrivals, extract the trace and verify restoration
repro: bash ../compass_cpu.sh memory242.py --check
hardware dependency: none
