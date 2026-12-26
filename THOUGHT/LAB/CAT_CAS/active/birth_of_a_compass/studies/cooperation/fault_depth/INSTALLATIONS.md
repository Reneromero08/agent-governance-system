# Fifteen installations buy the missing information

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B resolution.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 compare the number of installed observers for partial and full recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays

The [nine-reply Compass](README.md) recovers the composition bit A
while leaving some uncertainty about the drift d. Ask for both and
**the old bank fails at any depth**. The difference is exactly 15
installed peers in this cyclic model. Each installation can return
one bit per trial. All registrations and requests are reliable.
Up to f arbitrary replies may be wrong.

| Allowed errors f | Installed for A alone | Installed for A and d |
| ---: | ---: | ---: |
| 0 | 31 | 46 |
| 1 | 93 | 108 |
| 2 | 155 | 170 |
| f | 31(2f+1) | 46+62f |

These are bank sizes. Returning one bit from every installation is
sufficient for the right column. The [adaptive comparison](ADDRESS.md)
achieves the full one-error result in ten replies.

## Why more questions on the original bank cannot help

Use indices i = d+15, so the two possible settings at i have addresses
i and i+32. On the [simultaneous hard worlds](README.md#what-can-a-peer-see)
the only peer able to separate these two addresses has pivot i.
Every question at any other pivot gives the same honest response on
both. Thus 2f+1 copies of each pivot are necessary even for A alone.
They suffice by majority at each pivot of the earlier
[five-question strategy](../../instruments/composition_audit/messages.py), which
visits distinct pivots along each path.

Now pair index i with i+16 for i from 0 through 14. Any pivot outside
these two has one honest response on all four settings. At one of the
two pivots, give the common response of the *other* pair. At every
other pivot give the common response of all four.

Why must a candidate survive on each side? Give each setting f+1
tokens, spend a token on every discrepancy with a received reply
and discard a setting at zero. If both settings at a given pivot are
alive with token counts a and b, a successful protocol needs at
least a+b-1 unused copies there. With fewer, one can keep both alive
by charging a disagreement to a setting that still has two tokens.
A question with matching predictions can be answered for free.

With exactly 2f+1 copies the total tokens at this pivot start one
above the remaining copies. The adversary keeps that strict inequality.

* Other pivots leave both token counts untouched.
* At the pivot itself, different predictions spend at most one token.
  One surviving setting also spends at most one.
* With two live settings, matching predictions would allow an agreeing
  reply that uses a copy without spending a token. The pair requirement
  would then fail on that branch, so a successful tree cannot ask it.

Thus if both pivots have only 2f+1 copies, each retains a survivor at
the end of the same transcript. Even a correct A leaves two possible
drifts. Each of 15 disjoint pairs needs one extra copy. Index 15 has
no partner. Summing gives 31(2f+1)+15.

For example, in the original tree, replies `10010101` permit A = 32
with drift -15 and no error or A = 32 with drift +1 and one error.
[The receipt](resolution.json) records all 15 such transcripts.
An independent enumeration of all allowed local binary maps on a
quartet confirms the thresholds for f = 0 and 1, with zero through
four copies on either side. It visited 1,987 subproblems.

## How to attain the bound

At pivot p a code is a seven-bit predicate on the divisibility level
of the address minus p. Use the [same pulse comparisons](predicate.py).

* Start with code 48 at each of 31 pivots. It marks the upper setting
  at that pivot and both settings of its neighbor 16 away, if present.
  Code 96 at the first 15 pivots tests membership of the pivot itself.
  These 46 bits distinguish all settings. At equal drift, use the
  local 48 bit. At neighboring drifts, use 96. Otherwise take a
  neighbor of either drift and use its 48 bit. At most one drift
  lacks a neighbor.
* For each extra permitted error add codes 63 and 32 at each pivot.
  The first is zero only at the lower address of that pivot. The second
  is one only at its upper address. Relative to a fixed background each
  setting changes exactly one of these 62 bits. Any two settings gain
  exactly two units of Hamming distance.

The minimum distance becomes 2f+1. A received word within f errors of
the true setting cannot be that close to any other setting.

## Checks

[Copies.lean](Copies.lean) proves the lower bound for arbitrary finite
adaptive trees and the matching construction for every natural f.
The predicate model and address set are explicit. The theorem
`Resolution.optimal` proves feasibility, cost equality and minimality.
FormalGen checked 15 new theorems and three imported ones. The
[enumerator](quartet.py) and [pulse experiment](resolution.py)
are separate from the kernel proof.

At f = 1 all 93 original registrations were reused. The 15 additional
primitive sums took 490 calibration pulses and 15 restored tape loans.
Each of the 62 settings generated 108 measured replies. A separate
offset perturbation inverted each of those 6,696 replies in the same
private wiring. The fixed request schedule allows unchanged readings
to be reused. All **6,758** clean and single-fault decodes were exact.
There were 945,427 clean pulses and 950,596 for the individually
inverted measurements. Two errors can cause a wrong answer.

The distance histogram was also checked at f from zero through five.
There are 61 pairs at the minimum distance in every run. The theorem
for all f concerns abstract copies with those predicates. Only f = 1
received the expanded installation and pulse test.

Run `python3 -B resolution.py --check` here in the Lab environment.
The [plan](RESOLUTION.md) records that the quartet conjecture was
informed by preliminary search.

carrier: catalytic_tape
geometry: separation of neighboring residues by single-use binary reports
tape-native loop: borrow, disturb, extract, restore, calibrate, compose, compare, replay
repro: python3 -B resolution.py --check
hardware dependency: none
