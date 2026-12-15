# Study 250. What a quiet transcript must rule out

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh swarm250.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 challenge the binding of a learned rule across observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact bounds for a finite simulated point-query instrument
OFF-FRAME: separate a stable law from a hidden exception

See the [experiment](SWARM250.md) for the scope of the result. These
are finite arguments with executable checks. They have not been
formalized in Lean.

## A model and two tasks

The calibrated function on row i is one at and above threshold tᵢ.
The reader learns the order from the eight active reply columns.
On this panel the ranks coincide with the numeric setting codes.
A query buys one bit at row i, active singleton a in {1, 2, 4} and
nonempty spare pattern h among 2,047. The stable response is

~~~text
response(i,a,h) = [q ≥ tᵢ]   if a is the changed button and h activates it
                  [a ≥ tᵢ]   otherwise.
~~~

The changed button, replacement q and activation set are common to
all rows. No activation is clean. A fault complements this response
at one fixed row and button on a set of patterns. We state which
supports are allowed. A fault overlaid on an active replacement can
cancel its change.

**Trust** must distinguish stable from faulty with zero error.
**Joint diagnosis** must also recover the active button, q and full
activation set on every changed stable panel. A clean panel has no
unique q. No cause attribution is required after rejection. A pair
of calibrated copies disagreeing at the same request suffices. All
thresholds have at least two rows.

These lower bounds apply to adaptive point queries. Fix the path
followed on an ordinary clean instrument. Another permitted instrument
giving the same bits on that path follows the same path. Exactness
requires separation on that transcript too.

## The shape of an error determines the cost of trust

Suppose a fault can occur at any of 62 times 3 locations and its
support must contain a member of a known family F of nonempty sets of
patterns. Let τ be the least size of a set meeting every member of F.
Then the exact trust cost is **186τ**.

For each location independently, its queried patterns must hit every
allowed support. Otherwise put a flip on an untested support over a
clean background. Conversely, test every row and every button at one
minimum hitting set. At a hit, the flipped row differs from a calibrated
copy. This also works if the background is active.

| Support contains | τ | Trust cost |
|---|---:|---:|
| Any singleton | 2,047 | 380,742 |
| Any two distinct settings | 2,046 | 380,556 |
| Two settings differing by one button | 1,023 | 190,278 |

For the second line one may omit exactly one pattern. For the third,
regard the patterns as the nonzero vertices of the eleven-dimensional
Boolean cube. Every edge joins opposite parities. There are 1,023
nonempty even vertices. Taking all of them suffices. The 1,023 disjoint
edges (2,3), (4,5), through (2046,2047) force at least that many.
The [controls](controls250.json) verify all 2,094,081 pairs and all
11,253 edges. The gain from adjacency at fixed cardinality is exactly
a factor of two.

**Uniqueness matters.** The even vertices are the only cover of size
1,023. Restore the empty vertex and add it to any such cover. In the
full cube the complement is independent and contains half the vertices.
The cube is regular. Counting edges from this half accounts for every
edge. Therefore the other half is also independent. A connected
bipartite graph has only one bipartition up to exchange. The half with
the empty vertex must be even.

## The extra 1,034 replies for joint diagnosis

For each button a, consider changing its rank to the immediate rank
above or below. The only changed rows are the copies of the intervening
threshold. This makes six disjoint required classes of (row, button)
pairs of sizes 2, 27, 27, 6, 11 and 7. Each class must be visited at
every h on the clean path. Otherwise an exact activation there is
invisible. This is the 6 times 2,047 bound from [249](SWARM249.md).

Inside a required class, call an observation paired if another copy
was also queried at that same pattern and button. For each row, the
patterns with paired observations must cover every edge. If an edge
has no such endpoint for that row, activate the adjacent substitution
only at endpoints where that row was queried alone. Flip the row at
both endpoints. Unobserved flips remain hidden and every observed flip
cancels. The transcript is clean even though two copies disagree. This
construction explains why a solo observation cannot always be trusted.

* In the size-two class at least 1,023 patterns must be queried twice.
  All 2,047 need at least one visit. This costs 3,070, adding 1,024
  over its trust-only cost of 2,046.
* In a class of size d at least four, every row needs 1,023 paired
  visits. With at most one extra reply, all but at most one row have
  exactly the unique minimum cover and hence visit only even patterns.
  A single remaining row cannot pair with itself on an odd pattern.
  It therefore needs all even patterns too, leaving room for at most
  one odd visit. This cannot cover 1,024 odd patterns. **Two** extra
  replies suffice. Two copies visit every odd pattern. All remaining
  copies visit every nonempty even pattern. Both groups have partners.
* All other locations retain their trust-only bound.

The total lower bound is 190,278 + 1,024 + 5 times 2 = **191,312**.
The schedule first performs 190,288 paired checks. A difference rejects.
If a change occurs in a fully scanned required class, every firing
pattern is visible there. The reader locates q by binary search on
the other thresholds at one firing pattern, with at most three more
replies. Otherwise finish the 1,024 odd questions at the size-two
class. Its only possible change is 1 to 0, requiring no further
comparison. This achieves the lower bound, including diagnosis.

This proof prices the original 62 rows. It uses the particular sizes
and the unique replacement in the last class. The later repaired
panel requires a different ending.

## Protecting only the most localized substitution

Suppose the only permitted drift is on either of the two copies at
A with arbitrary nonempty support. Every one of their 4,094 cells
must be queried. The other five necessary classes still cost one
reply per pattern on clean. This forces 14,329 on the quiet path.
A stable change in the final class among those five can force one
additional query. If the quiet path already costs more the bound
holds. Otherwise each of those five classes has just one observation
per pattern. Consider the last one visited.

Every one of the five classes admits at least two replacements in
the same direction. Let either replacement activate at that final
site alone. Both agree on the earlier path and give the same change
there. Both leave the two protected copies at A unchanged. Those
copies must still be fully checked on the changed path because an
unqueried flip there could hide over either stable background. At
least one more comparison is needed to distinguish the replacements.

The selected schedule checks the protected pair first. It orders
the other directions by decreasing number of possible replacements.
Any early activation saves a full later block. The last direction
has two options, so one further reply achieves **14,330**.

## A complete audit of already paid bits

The [audit](proof250.py) works under the learned threshold order.
An observed change forces the button and makes its pattern active.
Changes at two buttons contradict the single-button rule immediately.
Otherwise each active pattern imposes constraints on the same q.
A one at threshold t implies q ≥ t. A zero implies q < t. The greatest
lower bound and smallest strict upper bound suffice.

If they are compatible, choose an admissible q and activate only
patterns with an observed change. This exactly reproduces every paid
bit. With no changes the clean law is a completion.

If they conflict, take the two extreme replies. At least one differs
from baseline, since the baseline rank cannot satisfy both. An unchanged
extreme at another pattern may also require the change that proves
activation there. Thus **at most three** paid replies refute every
stable rule. The example in the [report](SWARM250.md) needs all three.
The verifier tries all replacements with independent activation choices
at the indicated patterns. Tests also compare all 2,187 partial records
on a seven-cell synthetic restriction to direct enumeration.

Compatibility says that at least one model fits. The [decision
wrapper](trust250.py) separately checks whether there is enough
duplicate coverage for the requested guarantee. It can abstain
conservatively. For example, if a fault support can be placed entirely
on unqueried cells, the stable completion and its altered counterpart
are a concrete proof of ambiguity.

carrier: catalytic_tape
geometry: covers on the nonempty Boolean cube and learned threshold intervals
tape-native loop: reuse the verified calibration digest from the restored early tape
repro: bash ../compass_cpu.sh swarm250.py --check
hardware dependency: none
