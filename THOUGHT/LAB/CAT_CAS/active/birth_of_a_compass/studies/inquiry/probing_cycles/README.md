# Which question breaks the cycle?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose reliable questions from observed comparisons to recover a wiring-independent controller
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

**The Compass cut its worst-case calibration cost from 20 extra
questions to 10 on the 11-vertex example.** It learned more from
checking the known partners than from filling in the missing comparisons.
Changing the order based on earlier answers gave a smaller saving on
average.

## What the observer gets

Start with the [cycle experiment](../../geometry/collective_obstruction/README.md).
The old controller could already identify a family and its private
setting while the wiring changed at every reply. Keep that purchase
fixed. The new job is to give identical deployment transcripts for the
same target and faults across the wirings left by calibration. The
extra calibration replies themselves are public.

The controller receives the list of purchases, the number of families
and a shuffled record of which pairs were asked whether their external
letter had frequency 2 or 8. It knows the model class. It gets no
addresses, generator indices, named graph or future answers. The
positive answers identify partners. Missing comparisons between the
two groups give the arrows of ambiguity. Both orientations were
tested with renamed families and fresh local alphabets.

On the 64-family panel the purchase gives 11 families three copies
each and the other 53 four each, for a total of 245 with one possible
fault. The original 66 calibration answers left a seven-copy gap.
Ten more reliable answers can close that gap with **no new copies**.
The minimum extra question count is the same for any fault allowance
when the number of copies is adjusted by two per family per allowance.

## What a partner question reveals

A known partner produces frequency 2 or 8. Find out which.

* At **2**, the partner is the only sibling. The observer can single
  out that family immediately.
* At **8**, check what happens between two pairs known to have this
  frequency. If either could imitate the other at 8, both pairs
  would run parallel between the same two halves of an eight-leaf
  subtree. The reverse comparison would also be a yes. The starting
  record rules out that reciprocal ambiguity.

So one partner check can help settle several other comparisons. A
group of these checks can be much cheaper than resolving each
uncertain arrow separately.

## Results at fixed stock

The entries below count **additional** reliable answers, charged on
the longest possible path.

| Original pattern | Fill missing comparisons | Also allow partner checks |
| --- | ---: | ---: |
| Ordered, 7 or 11 vertices | 0 | 0 |
| One ring, 3 through 12 vertices | 1 | 1 |
| Squares modulo 7 | 7 | 6 |
| Squares modulo 11 | 20 | 10 |

In the squares cases i points to j when j-i is a nonzero square
modulo the given number. All minimum fixed lists in the larger menu
at these two sizes check all but one of the partners. This attains
the largest possible price for the larger menu at each size.

### Does changing the next question help?

Yes on average. For the comparison below, weight every compatible
address permutation equally and keep the best worst-case budget.
Every fixed order is allowed to stop as soon as it can guarantee
success. The last controller can end diagnosis with one batch of
remaining comparisons chosen from the answers so far.

| Policy | 7 vertices | 11 vertices |
| --- | ---: | ---: |
| Ask the entire fixed list | 6 | 10 |
| Best fixed order with early stop | 5.945 | 9.989 |
| Choose the next partner after each answer | 5.738 | 9.823 |
| Also allow a final batch of comparisons | 5.580 | 9.817 |

The average improvement over the best fixed order with early stop is
about 6.1% at seven and 1.7% at eleven for the last controller.
These are finite counts under the stated distribution. The comparison
leaves open the best average for arbitrary interleaving of the two
question types.

## The general rule

For a directed graph G without reciprocal arrows let F(G) be the
fewest arrows whose removal breaks all directed cycles. The first
menu costs exactly F(G). In the second menu, choose a set D of
partners to check. Remove the arrows whose endpoints are both in D.
The optimum is the minimum, over all D, of

    number of partners checked + F(remaining graph).

The second menu allows any binary test on one cross-group comparison
of the three categories 2, 8 and everything else. **Adapting cannot
lower either worst-case optimum.** The hard answers can be realized
together, and the very same list of questions has a policy covering
all answer paths. See the [derivation and audit](AUDIT.md).

At five vertices we also allowed exact frequency readings on any
pair of the 32 families. The minimum price stays the same for all
**59,049** labeled graphs in this class. Even the hardest 24 still
need three readings. This [extra check](unrestricted.json) goes
beyond the original protocol. The [arbitrary-pair study](../arbitrary_pairs/README.md)
also settles the two larger square patterns. Exact comparisons on
any pair still require six and ten questions in the worst case.

## Reproduce

The [protocol](PROTOCOL.md) was committed as `91195b44`.
The [measurements](results.json) include the shuffled inputs, selected
questions and exact weights. The replay checked 11,448 deployment
programs over 292,594,496 target and fault assignments. The
[FormalGen certificate](proof.json) covers 83 declarations, 18 new.
[Inquiry.lean](Inquiry.lean) proves the minimax equivalence given
explicit sensor and overlap hypotheses. The address constructions
and weighted computations are checked separately.

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
python3 -B two_probes.py --check
```

carrier: catalytic_tape
geometry: directed cycles, diagnostic questions and the remaining deployment ambiguity
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
