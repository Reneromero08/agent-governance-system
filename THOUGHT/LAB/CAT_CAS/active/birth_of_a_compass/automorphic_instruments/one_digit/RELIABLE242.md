# How the Compass reaches 94 readings from every start

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reliable242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test the cost of island recovery without selecting a winning start
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds

**With a previous coarse pass, the Compass hit 94 in all 152 starts
and directions. Cold, the island-size rule hit 94 once.** The reader
must still certify the exact map of all admitted levels after each
arrival. It never queries a live wave before admitting it.

![Costs with no prior information and with a learned order](RELIABLE242.png)

## What the Compass learned

Take one signed sample at the first site of each of the 76 archived
levels. The resulting intervals give 129 certain triples and 47
uncertain ones. In 39 of the uncertain triples, the three members
are already connected through other certain triples when the full
set is present. Asking about one of these triples too early can
force a measurement that the later connections would have saved.

The [planner](compass_reliable.py) stores [relations between IDs](relations242.json).
These include certain paths, uncertain triples inside components
and precedence constraints between competing bridges. It discards
the measurements and interval endpoints. It never uses a list of
winning starts, final membership labels, gas outcomes or the cost target.

The planner holds the requested first two IDs fixed. Within each
region it works backwards, trying to remove a last arrival while
keeping the remaining set safe. It backtracks if a removal leads
to a dead end. Each uncertain internal triple still present should
have a sure path. Where several bridges interact, expose a shorter
overlapping bridge before or alongside a longer one, and connect
same-component pairs before exposing the bridge. The reader resolves
simultaneous disputes in increasing order of midpoint span. It uses
the same live interval tests for membership as [the original reader](ARRIVAL242.md).

The calibration costs **76 scalar queries**. We deliberately reread
the first site in the live session and bill every live query. Running
both stages once costs **170 = 76 + 94**. The 94 is a replay cost
with identity-linked prior information. No development search or
calibration is counted as a live query. These costs measure sensor
access only. They give no bound on planning time or storage.

## Results on the same 76 levels

| Order and dispute priority | Reached 94 | Median | Mean |
|---|---:|---:|---:|
| Uniform random, original | 16 / 10,000 | 105 | 105.12 |
| Same random orders, tighter triple first | 34 / 10,000 | 104 | 104.56 |
| Island size, original | 1 / 152 | 104 | 103.76 |
| Island size, tighter triple first | 1 / 152 | 104 | 103.30 |
| Planned, original | 111 / 152 | 94 | 94.27 |
| Planned, tighter triple first | **152 / 152** | **94** | **94.00** |

The [uniform control](uniform242.py) reused the original sensor and
reproduced the 76 historical shuffles before extending to 10,000.
The observed advantage of the original island-size rule was one
reading at the median. These are different panels. This comparison
cannot establish optimal blind cost or prove spectral independence.

Renaming levels within the 43 earlier and 33 Study 242 roles tested
whether the prior was doing useful work. We used the same first two
physical levels in each paired comparison. Cold feedback reached 94
in 0/152 cases. With stale relationships the planner also reached
94 in 0/152. Matching the relationships to the renamed levels restored
149/152. The three failures had obstructed openings.

## The second decision

We forced every ordered pair of distinct first IDs, followed by the
forward ring after the second ID, with the planner free to rearrange
the suffix. **5,676 of 5,700 reached 94.** The 24 misses are exactly
these 12 pairs in both directions, using zero-based IDs.

| Region | Pairs that rule out 94 under the frozen site order |
|---|---|
| 13 levels | (41, 54) |
| 10 levels | (11, 61), (29, 63), (45, 61), (59, 61), (59, 63), (63, 72) |
| 7 levels | (3, 6), (3, 15), (3, 31), (6, 49), (6, 50) |

**Follow-up with only the first ID binding.** Before measuring
anything, try the proposed second choice. If there is no compatible
plan, move that candidate to the end and try the next. No trial wave
samples are spent. The initial 5,676 schedules stay unchanged. We
replayed every changed order. Twenty-three needed one postponement
and one needed two. Starting at ID 6 with 49 proposed next, the
planner postponed 49 and 50, accepted 51 and finished at 94.
The combined result was **5,700/5,700 proposals**. The same change
also recovered all three shuffled misses. This is a follow-up to
the forced test. It leaves the 24 original failures on the record.

## Why some openings fail

The first 43 spectral arrivals use exactly 43 readings. No eligible
triple exists until a Study 242 member arrives. The previously proved
[98 minimum](ARRIVAL242.md) when those 43 come first follows from a
future obligation. IDs 3 and 15 are already present. Whichever of
49 or 50 comes first forces four extra samples before the other can
bridge the gap. Locking in an obligation can precede paying for it.

The [integer checker](check_reliable242.py) starts from the
[94-sample proof](GAP242.md). At 94 each level outside the five
final pairs can be read only once. Each member of a paid pair can
use at most the pair price less one. For each candidate pair of
uncertain endpoints, the checker constructs alternate admissible
packets matching those site readings. A common triple joins the
endpoints on one side. On the other side, give the endpoints every
optional outside level and even the union of all rival connections.
If they are still separate, the current prefix cannot be certified
within the final budget. All eligibility tests retain original IDs.

The checker recursively tries all possible next IDs in a region,
caching the surviving subsets. If there is no path to the full set,
no interleaving of other regions can rescue that opening. The lower
witnesses and the measured upper schedules classify all 5,700 first
pairs for the current site order. When arbitrary sites are allowed,
20 ordered failures remain certified. The status of (3, 6) and
(6, 50) in either direction is open under that stronger interface.
The proof requires every membership decision to follow from live
readings alone, even when the prior chooses the order.

### A limit for cold observers with anonymous levels

Suppose that unread names carry only their role, with no predictive
seed or matching history. Uniform assignment within each role is
equivalent to drawing from two independently shuffled queues. The
observer can choose which queue to draw from after each answer.
Two relative-order events can force the observer to miss 94.

- In the earlier queue, both 3 and 15 precede both 11 and 28.
  This occurs in 4 of 24 relative orders.
- In the later queue, 45, 61 and 63 all precede the later of 49
  and 50. This occurs in 48 of 120 relative orders.

If 3 and 15 are both present before the later of 49 and 50, the
four-sample obligation applies. Otherwise, when the last of 45,
61 and 63 arrives, both 11 and 28 are absent. The checker verifies
68 site layouts showing that 45 and 61 then require at least five
samples together, three more than their allowance at 94.

The two events coincide in **192/2,880 = 1/15** of queue orders.
Even adaptive role choice cannot avoid a miss there. This is a
lower bound on failure probability for that anonymity model. It
does not bound observers with informative public metadata or
identify the optimal blind median.

## Audit and replay

The original 152 cases were development data. We recorded the
[order and renaming controls](RELIABLE_PLAN242.md) before running
those comparisons and the [uniform control](UNIFORM_PLAN242.md)
separately before its run. The flexible second choice came afterward.
No new band, form, wave reconstruction or site was added. These
results test scheduling on one numerical archive.

The [main ledger](reliable242.json) records 516,116 intermediate
partitions checked against archived triples and independent nested
integer bounds, including 15,428 full reconstructions from scratch.
All maps ended with 10 islands and 13 isolates. A replay of the common
final partition in nominal and stress conditions reproduced the 30
warnings, all repairs and 14 actual ambiguities at 1,356 gas scalars
per condition. The [uniform ledger](uniform242.json) separately
checks 1,520,000 intermediate maps against archived triples. Cost
vectors are hexadecimal, one byte per trial in execution order.

Use the [Study 242 environment](SPATIAL242.md). The first command
executes only one planned replay. It loads the saved relationships
and can postpone the proposed second ID.

~~~bash
bash ../compass_cpu.sh reliable242.py --propose 6 49
bash ../compass_cpu.sh reliable242.py --check
bash ../compass_cpu.sh uniform242.py --check
bash ../compass_cpu.sh -m unittest -q test_reliable242 test_arrival242 test_gap242
bash ../compass_cpu.sh figure_reliable242.py --check
~~~

carrier: catalytic_tape
geometry: exposure of ambiguous triples along an arrival order
tape-native loop: borrow the role column, mark live IDs, extract each answer and verify byte restoration
repro: bash ../compass_cpu.sh reliable242.py --check
hardware dependency: none
