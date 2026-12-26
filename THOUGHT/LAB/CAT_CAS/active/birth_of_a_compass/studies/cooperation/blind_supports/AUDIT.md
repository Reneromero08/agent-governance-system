# What the faulty samples prove

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 discover a minimum common decision from incomplete faulty calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting

## Calibration interface

Keep the two known observers and m addressable peers. The other
observer has full exterior support and each peer receiver has a
common exterior answer. Private markers identify membership and
the owner's private setting. Each peer has a nonempty support of
at most two of 64 public exterior letters at each observer. One
call receives one of those letters, subject to e substitutions in
the entire calibration transcript. The proof needs no independence
or lower bound on letter probabilities. An error outside the
assumed budget can invalidate the guarantee.

After calibration use the [identical-transcript game](../ambiguous_peers/AUDIT.md)
with up to f inverted binary replies. Require a common plan and
one stock vector for all surviving calibration possibilities. Count
calibration returns separately, not the cost of addressing a peer.
Every raw return passes through the catalytic tape and each successful
controller is transmitted and restored before use.

## Exact letter bounds

In one cell, sort the observed multiplicities as a >= b >= c >= ...,
including zeros. Let N be their sum. The fewest substitutions needed
in that cell are N-a-b. Subtract the sum of these minima from e,
giving slack s. Negative slack rejects the entire record. All other
cells can simultaneously spend their minima, so a proposed support
here fits exactly when it covers at least a+b-s observations.

* A letter with count x can appear if and only if x+s >= b. Pair it
  with the leader, or the runner-up if it is itself a leader.
* It must appear if and only if x > c+s. The best pair avoiding a
  leading letter replaces it with the third. Every other letter
  can be avoided by keeping the two leaders.

A singleton is allowed. An unseen letter stays possible while b <= s.
All thresholds apply even with ties. Adding one observation can
reduce slack for every channel. [corroborate.py](corroborate.py)
independently enumerates the alternatives on the charged record.
It uses symmetry only for unobserved names, retaining two such
representatives. An additional direct census used two cells, four
letters, zero to four observations per cell and e from zero to
three. Of 19,600 cases, 2,520 were impossible. In 7,816 the cross
product of possible supports contained impossible pairs. The two
marginal envelopes still matched exactly.

### Why it is safe to take the union

A fixed plan giving identical transcripts across all compatible
wirings also gives that transcript if a different witness supplies
each possible letter. Apply the [lockstep lemma](../wiring_invariance/Switching.lean)
to select a witness separately for each address and step. Conversely
all original wirings use letters from that union. Thus passing to
cellwise unions preserves the set of successful uniform plans,
even though it can enlarge the set of feasible worlds. Correctness
alone without uniformity would not justify this step.

Without a support cap, the world where every peer emits the whole
alphabet at both observers is compatible with any finite positive
record. All pairs of families then overlap at every third receiver.
At most one family can stay at 2f+1 copies, by the earlier pair
bound. A private membership sweep with one default achieves the
universal cost (m+2)(2f+2)-1. Even with a two-letter cap an adversary
can keep one letter hidden indefinitely. The tests measure conditional
stopping and never promise a finite learning time under arbitrary draws.

## Lower and upper plans

The [reader](evidence.py) first tries to identify every support at
receiver zero. It checks whether the resulting overlap graph is a
path forest, declining otherwise. It uses no prior on the shape of
receiver one. For either the forced or possible supports at receiver
one, every joint obstruction is an interval inside a single first-row
component that is connected in the second row. Test that connectivity
by merging intersecting supports. An empty forced set proves no edge.

Pack disjoint intervals by earliest right endpoint, as in
[two paths](../../geometry/two_paths/AUDIT.md). A packing of h forced blocks
requires h separate peer upgrades and a total premium of at least
2+h above the private floor. When the two packing counts match, try
to spend exactly that amount. Any such peer selection has one point
per forced block and hits every disjoint upper witness. Try the
upper endpoints first, then the remaining combinations. Enumerate
questions as unions of live components until a fitting tree is found.
The prior controller screens upgraded peers and both observers,
then implements that tree with checks against departing rivals.
The verifier recomputes forced connectivity and separately checks
the whole deployed tree on the union. Failure of this construction
is not an impossibility result.

## Accounting and diagnostics

The [main run](experiment.py) used 16 independent renamings at
each size (8,12,16) and shape (one alternating block or blocks of
four). Each of the 96 panels supplies six conditions. Within a cell
the less frequent letter has probability 1/2 or 1/8. The two
probabilities and all policies are coupled by using the same seeded
draws for the same cell. The e=0 condition is clean. At e=1 one
condition changes the first return at the second observer's first
peer address to a third symbol. Another leaves the reserve unused.
A calibration call costs six returned bits. All readers have a
128-call limit per cell. A failure charges all spent observations.
No main run reached the limit without release.

All policies finish the first row by rotation. The complete reader
finishes the second row too. Cycling checks for a certificate after
each change to the envelopes. Focusing prioritizes cells in the
current disjoint upper blocks still disconnected under forced
evidence. The generator and reader are separate modules. The
reader receives the dimensions, budgets and a callable for one
symbol at a time. Price labels and hidden support tables enter the
evaluation only. This is an interface restriction within one
process. Each costs row lists m, block size, seed, f, rare events
per eight draws and condition. Then come calls, unresolved cells and
price for the three policies in order.

| Conditions, both biases combined | Complete | Cycle | Focus |
| --- | ---: | ---: | ---: |
| Clean, no allowance | 25,769 | 25,651 | 25,660 |
| One substitution allowed and present | 41,898 | 41,747 | 41,669 |
| One allowed, none present | 50,336 | 50,169 | 50,176 |

The focused reader beat cycling on 28 cases, lost on 12 and tied
on 536. There are 1,077,973 sampled deployment assignments across
the three arms. A separate [diagnostic](ordering.py) used the 192
substitution cases and 192 fresh seeded cases with a uniformly drawn
second-row address. It compared calls and certificates only. For
each second-row cell, take the first prefix that fixes its support
if slack has fallen to zero. In the poisoned cell require that the
third symbol has actually appeared. A complete transcript supplies
the reference lengths. Sum excess calls past those lengths and
shortfalls before them separately. In the original cases focusing
saved 37 excess calls and left 41 more calls unneeded. In the fresh
cases it made 44 more excess calls and left 22 fewer calls unneeded.
The fresh total went from 41,641 cycling to 41,707 focusing.
New draws and location both changed. This comparison cannot isolate
the causal effect of address alone. The diagnostic was added after
the primary run, with the original policies unchanged.

### Verification boundary

* [Controls](controls.json) check paths, cycles, cliques and disjoint
  second rows at 4, 6 and 8 peers, with 172,716 exhaustively replayed
  serial assignments on the upper tables. All twelve prices agree
  with the full-information projected optimizer. Two four-peer
  prices also agree with direct physical minimax. The separate
  early-release case at seed 12281948 used e=0. Two cells could be
  a singleton or include any one additional letter, independently.
  Its 29,720 assignments cover the union. This avoids multiplying
  the assignment count by 4,096.
* Repeating a single letter held the first row open for 512 calls.
  A reader trusting only observations split an actual support with
  no deployment fault. Understating the error budget to zero after
  one substitution excluded a genuine possibility. These are three
  different controls.
* [FormalGen](proof.json) checked 168 declarations including ten
  [new ones](Evidence.lean). `maximum`, `pooled`, `possible` and
  `forced` prove the single-cell arithmetic given ranked counts,
  a total large enough for the top two and the aggregate slack
  equation. `envelope` proves plan equivalence for mutually covered
  sensors. `universal` and `sufficient` cover the complete-conflict
  fallback. The transcript enumeration, aggregation across cells,
  interval algorithm, sample distribution and Python correspondence
  are separate arguments or executable checks.

carrier: catalytic_tape
geometry: forced and possible support intersections across incomplete calibration
tape-native loop: borrow, disturb, extract, restore, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
