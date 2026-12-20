# How many boundary changes does the observer have to remember?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B boundary_minimum.py
Research-Gate: diagnostic finite-horizon proof, no new timing trial

[Matched QEMU test](EQUAL.md) · [Earlier full-circle theorem](README.md) · [Exact encoder and checks](boundary_minimum.py)

**The winning representation was geometric.** All 96 bandwidth-limited wins
went to algorithms that reuse the signed change at opposite boundaries.
“Direct” labeled a set of baselines. Both sides used the geometry and
ran without borrowing memory. The comparison supports retaining changes over recent answers
under those conditions. It does not isolate the effect of geometry alone.

## A minimum for the next H movements

Fix N anonymous hands in 2m slots. At the current position let A hands
be inside the half-circle and B=N−A outside. The input may be inspected at
setup. Ask how many **additional fixed-width bits**, given A, suffice
to predict every sequence of up to H online unit steps in either direction
without another source read. This counts the information retained at setup.
Temporary arithmetic, exact access costs and a position counter in an
implementation are separate. It imposes no distribution on the histograms.

| Slots | N | Full turn, joint bits | Full turn, extra bits given A, worst case | Small data field | Largest H given A | Bits at H → H+1 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 512 | 565 | 558 | 64 B | 56 | 512 → 518 |
| 1,024 | 2,048 | 2,272 | 2,265 | 256 B | 220 | 2,043 → 2,050 |

At 1,024 slots the unrestricted joint code takes **284 bytes**.
The worst-case separate field needs 2,265 bits plus the count itself
(12 bits at ordinary fixed width). A 256-byte field falls 217 bits short
even with the count available. A 512-byte field has capacity for the joint
code. Neither statement bounds the full guest workspace by the array size.
If A also has to fit inside the small field, the maximum horizons are
55 and 219, respectively, by the joint count below.

## Why opposite pairs are enough

Number the slots relative to the current start. A forward step across
edge i adds dᵢ = h[i+m] − h[i]. Moving backward reverses the sign.
The opposite edge adds −dᵢ. A matched pair of hands contributes one
to every answer. Its location can be forgotten. Also

    sum(dᵢ for i=0,…,m−1) = B − A.

Thus A and any m−1 changes determine the last. Conversely all m changes
determine A from N. The [original unrestricted minimum](CONCLUSION.md)
already counts these vectors. The new issue is the part needed when
the current count or the future range is given.

For example, on four slots the histograms (2,0,0,2) and (0,2,2,0)
both start at two and have the same unordered changes {−2,+2}. One
forward step yields zero versus four. Dropping the order loses information.

In H steps the reachable start offsets are −H through H. Their consecutive
differences reveal all the traversable edge changes. The two straight
walks suffice to observe both sides. Opposite edges are repeats up to sign.
Consequently the number of coordinates to encode is

    k = min(2H, m−1).

Use any fixed ordering of those distinct residues, keeping the sign for the
first half. If all m appear, omit one and use the sum rule. A difference
in any retained coordinate changes some reachable count, since otherwise
all consecutive differences would agree. This proves necessity as well as
sufficiency for arbitrary future walks. It also works for any specified
subset of k<m oriented pairs when the query asks for those changes.

## Exact code and lower bound

A proposed k-vector is feasible **exactly** when its negative magnitudes
sum to at most A and its positive entries sum to at most B. Each loss needs
hands inside and each gain needs hands outside. For the converse use just
those hands on the named pairs. Put both remaining totals into the two bins
of one unnamed pair. This construction needs k<m, including the case
where the unnamed pair is the inferred final coordinate.

Write C(n,r) for a binomial coefficient. The number of feasible vectors is

    T(k,A,B) = Σ(q=0…min(k,A)) C(k,q) C(A,q) C(B+k−q,k−q).

Choose the q negative positions, then q increasing cumulative loss totals
in 1…A. For the other k−q positions distribute at most B units among
nonnegative entries by adding a slack bin. The three choices are independent
inside a block of fixed q. Numbering the blocks and the subsets inside
them gives the [rank and inverse](boundary_minimum.py). Distinct vectors
must remain distinguishable, so ceil(log₂ T) is exact. Allowing A to vary
inside the code gives Σ(A=0…N) T(k,A,N−A), the full-circle state count for
k+1 opposite pairs since the unnamed last change is forced.

Why is a balanced count hardest? Group by the number r of nonzero entries.
For fixed support of size r the count becomes

    Σ(i=0…r) C(r,i) C(A,i) C(B,r−i).

When A<B, moving one unit from B to A changes this sum by

    Σ(i=0…r−1) [C(r,i+1)−C(r,i)] C(A,i) C(B−1,r−1−i).

Pair i with j=r−1−i for i<j. The brackets are opposite with the earlier
one positive. The earlier product is at least the later product because
C(n,j)/C(n,i) increases with n for n≥i and B−1≥A (zero terms follow
directly). Every pair contributes nonnegatively. Exchanging the halves
leaves the count unchanged, proving the maximum at the middle.

One consequence is a precise exception to the small-field limit. With
the initial A available separately, the entire future fits the 256-byte
field for 1,024 slots exactly when min(A,B) ≤ 123. At 124 the width rises
from 2,048 to 2,049 bits. On 256 slots the 64-byte threshold is 41 versus
42. These are promises about the starting population. The earlier QEMU
task allowed arbitrary populations.

## Verification and limits

The replay enumerates 27,965 histograms over 2…10 even slot counts and
0…7 hands. It runs 102,977 horizon checks through saturation, compares
504 codebooks to direct reachable counts, checks every small rank and
inverse, and matches the independent window formula. Both guest scales
also exercise endpoint and interior ranks, imbalanced populations and
the exact bit thresholds. No tape is used. The Python implementation
uses arbitrary-precision arithmetic and temporary lists.

The 220-step statement is a guarantee over all possible commands after
one setup. A particular walk may stay local indefinitely. The earlier
packed guest can reread on overflow and uses other state. This theorem
does not force a read at step 221 or establish a speedup. The practical
question left is how cheaply a compact code can expose a single signed
change while charging for its index, overflow, setup and decoding.
Trial 006 stays closed.
