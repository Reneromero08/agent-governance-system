# What a tied packing can save

**Decision.** Keep Compass's installation rule. If a deployment has a measured
nonuniform demand distribution, test tie breaking against the cost of replies.
The synthetic example below gives no reason to collect extra disclosures under
uniform demand.

## Two solvers, one finite check

At the informative receiver, join two peers when their support masks are
disjoint. A maximum clique then gives exactly a maximum packing. I took only
the bitset search at lines 260–291 of [N12](../CAT_CAS/baselines/b09_catalytic_register_records/n_stages/n12_door_a_nested_fm_catalysis/phase2_regime_a.py)
and compared it with [Compass](../CAT_CAS/active/birth_of_a_compass/observer_capacity/screen.py)
at `676a2144`. N12 supplies a search algorithm here. Its algebraic assumptions
play no role in the calibration model.

For every labeled overlap graph on 2–6 peers, give each peer a private
exterior letter and each edge a shared letter. Direct enumeration of all
maximum independent sets on the original overlap bits checked **both**
returned sets. All 33,866 graphs passed. There were 22,790 ties and the
solvers chose different sets 22,462 times.

## Installation and disclosure

With n families including the pivot, a retained peers and fault allowance f,
Compass uses c pivot copies, where c is the smallest width that leaves at
least a binary words outside the two radius-f balls around the constant words.
Installation costs **c + (2f + 2)(n − 1) − a**. The identity of the peers
cannot change that count at fixed a. The graph comparison checks the packing
step, and uses Compass's own price calculation for the remainder.

On the 64-family disclosure model, I reconstructed the pivot masks for all
7,030 partial count records with class sizes 9, 18 and 36. An undisclosed
peer receives the union of all parts still possible. Repeated identical
nonempty masks can supply only one clique vertex. Both algorithms agreed
on packing size in every state. The price thresholds reproduce the
[registered extension](../CAT_CAS/active/birth_of_a_compass/observer_capacity/EXTENSION.md).

| Allowed faults | Copies | Best retained disclosures | Guaranteed disclosures |
|---:|---:|---:|---:|
| 0 | 126 | 2 | 36 |
| 1 | 253 | 3 | 54 |

The guarantee uses the last count total with a failing state, plus one.
It assumes reliable part disclosures with interchangeable hidden names.
This check concerns the pivot projection, not all deployment wirings.

## Replies after installation

For each of the 1,098 graphs with 2–5 peers, hold the pivot fixed and
use ascending peer order in both the core and screen list. Only the
maximum set changes. This deliberately separates membership from ordering.
Use a common exterior letter at every other receiver. Replay all 2,586
plans per budget, both private settings and every allowable set of faulty
installed copies, including unused copies. The 30,704 clean and 686,576
fault-budget-one trials all returned the correct label within stock.

For each target take the worst number of questions over its settings and
fault placements. Compare the maximum of those costs and their weighted
mean. There are 714 graphs with a tie.

| Fault budget | Different maxima | Different uniform means | Different means with peer 1 weighted 4× | Better than Compass selection under 4× |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 522 | 57 |
| 1 | 0 | 0 | 518 | 57 |

**Small witness.** Only peers 1 and 2 overlap among three peers. Allow one
fault. With 14 copies, retaining {2, 3} gives worst per-target counts
(8, 7, 9, 9) in order pivot, 1, 2, 3. Retaining {1, 3} gives (8, 9, 7, 9).
Uniform demand ties at 8.25. With weights (1, 4, 1, 1) the means are 54/7
and 60/7. Swapping the hot peer reverses the preference.

The 4× workload is an exploratory sensitivity test. Selecting the best
of every tie is an offline upper bound on the savings, not a deployed
policy. Freeze a demand estimate before evaluating future traffic. Include
the cost of learning the estimate and compare against reordering alone.
A reversal on held-out traffic or a gain consumed by measurement rules out
the proposed advantage. No hardware or tape performance claim is made.

Run `python3 -IB _refactor/packing_transfer.py --check` from the Lab.
The [receipt](packing_transfer.json) is deterministic. The
[replay](packing_transfer.py) verifies the source hashes and changes only
its own in-process selection function during each test.
