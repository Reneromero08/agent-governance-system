# When a whole group fails and every smaller group works

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 measure the cost of hiding the wiring when ambiguous comparisons form cycles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

**The Compass can need extra copies because ambiguity runs in a
circle.** The first failure can involve any number of families, even
when every proper subset is safe. We can also make the extra cost grow
within a single panel.

## Two jobs, one panel

There are n families with two private settings each. The Compass has to
identify the target family and its setting from binary answers. It buys
single-use copies of the observers after calibration. Up to f copies
can invert their replies.

1. **Recovery under switching (S)** must work even if each reply comes
   from a different wiring consistent with calibration.
2. **Identical transcripts (E)** must recover the target and give the
   same questions, answers and stopping time for the same target and
   faults across all remaining fixed wirings. This also protects against
   switching. It keeps the wiring hidden during deployment. The operator
   can still learn the target.

The previous [stock study](../../phase/calibration_stock/README.md) found a
three-family obstruction. This test generalizes it with two groups
of r families, A and B. Observer B_i always recognizes A_i as a yes
on a particular question. Some other families always give no. Draw
an arrow **i -> j** when A_j can give either answer at B_i. The same
construction works in reverse from B to A, with every arrow reversed.

For example, take the four arrows 0 -> 1 -> 2 -> 3 -> 0. A question
asks whether the target gives an external letter with frequency 2 or
8. The question marks are deliberately untested during calibration.

| Observer | A0 | A1 | A2 | A3 |
| --- | --- | --- | --- | --- |
| B0 | Yes | ? | No | No |
| B1 | No | Yes | ? | No |
| B2 | No | No | Yes | ? |
| B3 | ? | No | No | Yes |

With the minimum stock at all four A families, asking B0 first is
fine for recovery. A yes leaves A0 or A1. A no leaves A1, A2 or A3.
But A1 can get different transcripts. Every other row has the same
problem. Give A1 one extra copy and screen it out first. B0 now
separates A0 cleanly. The rest of the chain unwinds.

The [proof](Cycles.lean) rules out **any** alternative binary test,
placement or adaptive order at the cheaper total cost in this example.

## The exact rule for this construction

Each family needs at least 2f+1 copies. Start with 2f+2 everywhere
and try to save one copy at as many families as possible.

* For S, the families losing a copy can contain **no reciprocal pair**
  of arrows.
* For E, those families can contain **no directed cycle of any length**.
  Equivalently, give one extra copy to a set hitting every cycle.
  This is the directed feedback vertex set problem on the chosen side.

All families losing a copy must lie on one side if there are two or
more of them. A and B have the same optimum. With s the largest size
in the first rule and e the largest in the second, the minimum prices
are **n(2f+2) - s** and **n(2f+2) - e**. Both are achieved. Here n is
the smallest power of two at least 4r, and r can be any integer >= 3.
The [derivation](AUDIT.md) explains why actual perfect binary trees
can implement every loopless directed graph in this way.

## What ran

At r = 3 and 4 we exhausted all **4,160** labeled directed graphs,
including pairs with both arrows. The predicted feasibility and the
independent certificates agreed on **123,776** nonempty choices of
families on the two sides. Of these, 85,640 worked for S and 84,240
worked for E. In 280 graphs the two optimal prices differed.

Every ring from 3 through 12 failed E only at the entire side. Both
answers to one extra calibration question, B0 about A1, allowed the
original S placement to work under E. At r = 12 the one-fault price
went from 245 to 244. This control checks the fixed placement after
the extra answer.

### Same pairs, same calibration cost, different prices

Take one arrow per unordered pair. Compare pointing every arrow
from smaller to larger index against pointing i -> j when j-i is a
nonzero square modulo r. The tables have the same number of yes,
no and untested entries. The pairs that can be distinguished by some
outside observer are identical. The identity of that observer can
differ.

| r | n | Arrows | Reliable calibration bits | S, one fault | E, one fault | Extra copies |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 7 | 32 | Ordered | 28 | 121 | 121 | 0 |
| 7 | 32 | Squares | 28 | 121 | 125 | 4 |
| 11 | 64 | Ordered | 66 | 245 | 245 | 0 |
| 11 | 64 | Squares | 66 | 245 | 252 | 7 |

At 11, the ordered case permits all 2,047 nonempty subsets on each
side for E. The squares case permits only **231**, with at most four
families at minimum stock. The extra seven copies are the largest
possible difference at this r in the proposed construction. See the
[short independent argument](AUDIT.md#how-large-can-the-gap-be).

The [calibration follow-up](../../inquiry/probing_cycles/README.md) keeps the
245-copy placement on the 11-vertex squares case. Ten additional
reliable questions make it work with identical deployment transcripts.
The study proves the worst-case price for its question menu and
measures what adapting the order saves on average.

## Verification and limits

The [registered test](PROTOCOL.md) is at `cab96133`. The [replay](results.json)
records 85,886 programs and 177,882,240 target and fault assignments
including unused faulty copies. The [FormalGen receipt](proof.json)
checks 65 Lean declarations, 22 new. The kernel covers the placement
criterion, synthesis, arbitrary fault protection and inventory bound
given the sensor assumptions. The address construction, graph census
and numerical maxima have separate mathematical and computational
checks.

These prices concern specified branches of reliable calibration in
synthetic hierarchies. They leave open the best worst-case calibration
tree, the shortest deployment and the rule for more general sensors.
The result gives no empirical evidence about physical black holes,
prime spectra or the metaphysics of shared knowledge.

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
```

carrier: catalytic_tape
geometry: directed ambiguity between families and the cost of identical transcripts
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
