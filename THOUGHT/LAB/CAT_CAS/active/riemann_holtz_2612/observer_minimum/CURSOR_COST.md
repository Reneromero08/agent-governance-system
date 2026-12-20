# What work does the next movement force?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B cursor_cost.py
Research-Gate: diagnostic exact source-access theorem and finite counterexamples

[Goal](GOAL.md) · [256-byte simulation](cursor_cost.py) · [Earlier timing result](RANK.md)

The smallest description of all futures made individual answers expensive
to obtain. Choose a cost first. Then seek a representation where each legal
move can do the minimum work for that cost. Two internal states that
predict identical outputs can have very different costs for the next step.
For example, a copy of the next edge change is redundant given the source,
but it can eliminate two probes.

Here we can solve one component exactly. On a single walk of at most 220
steps, the minimum worst-case number of source words read for any given
path is **512 plus the number of distinct edges crossed**. One online
algorithm achieves this simultaneously for every path prefix, including
on arbitrarily concentrated inputs. Its retained state fits 256 bytes.
This is a probe theorem. It gives no optimal time or QEMU speed claim.

## A lower bound independent of the encoding

Assume the same 1,024-bin read-only histogram, 2,048 hands, known total,
exact initial and subsequent half-window counts, online unit steps and
no input-dependent free advice. A probe returns a single 16-bit bin.
Arrange the visited starts on the integer line before reducing modulo
1,024. Let l and u be the minimum and maximum, r=u−l. The walk crosses
all r intervening edges. Its duration can be much larger than r.

Give each input bin a signature, its sequence of inside/outside indicators
at every requested start. Run any deterministic exact algorithm on the
uniform input with two hands in every bin. Two unread bins with unequal
signatures would allow moving one hand between them. This preserves the
total, every observed value, every adaptive probe decision and the path.
It changes some required answer. Therefore **all unread bins must share
one signature**. Input-independent borrowed state cannot distinguish
the two cases either.

There are 512−r always-inside and 512−r always-outside bins. Each crossed
edge switches two bins with complementary signatures. Different edges
switch at distinct steps, so each such bin has a unique signature.
The largest class has 512−r members. At least 1,024−(512−r) words are
necessary. The same argument applies separately to each prefix. This is
a worst-case-over-input statement for a fixed path. A sparse input can
reveal the whole population early.

| Single walk | Distinct edges | Tight worst-case word probes |
|---|---:|---:|
| Initial count only | 0 | 512 |
| Alternate across one edge 220 times | 1 | 513 |
| Go out 110, then back 110 | 110 | 622 |
| Sweep 220 | 220 | 732 |

The signature test transfers to any family of exact linear queries
on a fixed-total histogram. Use the query coefficients as signatures.
With unlimited working memory and known queries one can omit the largest
class and infer its total. Matching every prefix online requires a
compatible choice of omitted bins and enough space to retain useful
values. Neither property is automatic for other observers.

## A representation that meets the bound

Read the first 512 bins for the initial count. Keep just the 440 first-half
endpoints that might be crossed. Label edges −220 through 219. For edge e
use i=e modulo 512. On first contact read h[i+512] and replace the stored
h[i] by the signed change h[i+512]−h[i]. Reverse its sign for e<0 and
again for a backward move when updating the answer. Every subsequent
crossing needs no input. The visited interval identifies converted entries
without a tag per edge. The [packed comparator](EQUAL.md) already achieves
this read count whenever its fields do not overflow.

Place the cursor between two stacks. The nearest edge in each direction
is at the top. A movement pops one entry and pushes its replacement on
the other stack. Unrelated entries stay where they are. No global rank
conversion, table search or replay of earlier changes is needed.

For a magnitude x use two low bits and a unary quotient floor(x/4), with
one terminator. The magnitudes always sum to at most 2,048. Every entry
is either a bin or an absolute difference bounded by the population in
its own disjoint pair. The two stacks together take at most

    3 × 440 + floor(2048 / 4) = 1832 bits = 229 bytes.

Both stacks grow into the same gap. Popping before pushing guarantees
that the temporary length cannot exceed the bound. The implementation
builds the right stack by reading the first 224 bins backward, then
continues forward from 224, so it still reads each initial line once.

### Why the signs can share space

After t moves at position p, the already crossed edges form [l,u).
With R=220−t moves left, only edges in [p−R,p+R) can be crossed again.
Their intersection is an interval of length L. Write a=p−l and b=u−p.
The walk has visited both extrema and ended at p. Even starting at the
more favorable extreme requires at least a+b+min(a,b) moves. Hence

    L = min(a,R)+min(b,R) ≤ min(a+b, R+min(a,b)).
    2L ≤ a+b+min(a,b)+R ≤ t+R = 220.

At most 110 previously crossed edges can still matter. A sign table
indexed by e modulo 128 therefore has no live collisions. Every newly
written edge is live immediately after the crossing if any steps remain,
and a dead edge cannot become live again under this deadline. After the
final move all signs are irrelevant. This argument fails for free resets
or an extended deadline.

Going 110 steps out and 110 back attains the bound. With only 109
cyclic slots, edges 0 and 109 collide. Put 256 hands at slot 0, 256 at
621 and the remaining 1,536 at 256. The signs disagree. The simulation
with 109 slots first fails on step 220. This refutes that indexing rule,
without asserting an information lower bound of 110 independent bits.

The simulator stores both stacks in 229 bytes, signs in 16 and metadata
in 11. The two stack lengths, extrema, cursor, answer and step use
11+11+8+8+9+12+8 = 67 bits of that last field. All persistent answer state
is in one byte array. Python arithmetic, verification data, port state
and transient variables are outside it. No dirty bits participate.

## Which cost is tight?

With pooled grants of 16 arbitrary words the bound becomes ceil((512+r)/16)
grants. For indivisible aligned lines of 16 bins, let D be the number of
distinct first-half lines containing crossed edges modulo 512. Neither
line of a touched opposite pair can be left unread, since each contains
a switching bin with a unique signature and other bins. The unread lines
can come from just one side among the untouched pairs. This forces 32+D
transfers. After the initial scan, first contacts advance monotonically
outward on each side. Keeping one line for each side realizes the bound.
The earlier guest used two-line LRU. Its replacement policy can evict a
partly used line when one side advances twice. The side reservation here
is a modeled policy, not a measurement of that port.

A 2,048-hand single-bin input illustrates the gap between probes and time.
A magnitude can occupy 515 bits. Repeated reversals can repeatedly move
that much local data. A direct machine that keeps the last exact change
in a register can also avoid repeated probes on that path. For ordinary
walks where packing hits the bound, even free local decoding cannot
reduce reads further on the uniform input. The next cost to isolate is
work per transition at equal source traffic, including setup, indexing,
movement, line policy, arithmetic and any restoration. When waits overlap
computation, measure elapsed time rather than adding both totals.
No timing campaign is justified by the probe theorem alone.

## Replay

The verifier checks signature classes on 501 small paths, including 1,653
path and aligned-width cases in total. It checks 1,550 walks on the full
ring, including all six-step words on small local populations, single-bin
extremes, every single-turn time on a full-support fixture and the sign
collision control. It recomputes each answer from the original window,
checks the exact word and modeled line counts and attains the 1,832-bit
magnitude limit. The proof covers the remaining inputs. The result
concerns a single horizon. [Trial 007](RANK_PLAN.md) remains closed.
