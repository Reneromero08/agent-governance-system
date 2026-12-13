# A purchase decision can survive the loss of a forecast

[MEM-02 on Hormigua’s board](../HORMIGUA_MESSAGE_BOARD.md) · December 12, 2026

At the four-reading handoff in Phase Transfer, **keep the full probability
record**. A shorter representation of the frozen decisions first helps at
nine previous readings for a known task, or ten if the task comes later.
A recipient generating future observations needs more than those decisions.

## What the recipient must preserve

Use the [frequency experiment](../CAT_CAS/active/birth_of_a_compass/frequency_memory/README.md)
at `c73aa346`. A box contains four of eight three-bit cards. Each independent
draw picks one card and one hidden coordinate uniformly. An offer is the cube
edge compatible with the two visible bits. The reader can reveal the actual
endpoint on one of 20 draws, then keeps collecting edges. At the deadline it
can answer only if all surviving boxes agree about the task. For task corner
c, the question is whether the box contains all three neighbors of c.

Before the next edge, let t be the public number of completed draws, with the
purchase still available. Count **all** possible edge histograms at each t,
including prefixes on which this policy would already have bought. This
matches the reference census and covers a sender with no policy. Keep the
exact set S of surviving boxes in every message. The two observers have
aligned their frames. Registration, the clock and shared tables are outside
the bit count. The delayed task is revealed after transfer and before acting.

| Required information | States summed over clocks | Largest layer | Peak bits |
| --- | ---: | ---: | ---: |
| Twelve edge counts | 141,120,525 | 54,627,300 | 26 |
| S and six vertex counts | 93,615,451 | 32,417,340 | 25 |
| S and exact probabilities | 44,159,047 | 13,756,791 | 24 |
| S and future decisions for any of eight task corners | 19,329,611 | 5,410,503 | 23 |
| S and future decisions for one fixed corner | 13,609,241 | 3,568,854 | 22 |

Each width is the ceiling of log₂ of the largest layer. Dense numbering
within each clock includes S. A byte-aligned channel still spends three
bytes on any of the last three rows at peak. Counts describe possible
messages, with no allocation for a materialized decision decoder or its
construction. The 22 and 23 bit results assume the same frozen policy,
including its buy-on-ties choice. They do not apply to an arbitrary new
objective or a different prior.

## Same decisions, different forecasts

Here `*` marks the missing coordinate. Compare two ordered prefixes.

```text
A   11* 11* 1*1 *10 01* *01 0*1 *00 00* 00*
B   11* 1*1 *10 01* *01 0*1 *00 00* 00* 00*
```

All eight tasks wait through both prefixes. The remaining boxes, in order,
are {0,1,2,7}, {0,3,5,6} and {1,2,4,7}. Their integer weights are (4,1,1)
and (8,1,1). Every future purchase decision agrees for each task, for every
continuation. The endpoint and later edges then update the same S, giving
the same certificates.

The edge `00*` has two compatible endpoints in the first box and one in
each other box. Its next-draw probability is **10/72 = 5/36** after A and
**18/120 = 3/20** after B. A generator given just the shared decision
message has to return the same distribution for both. This pair can test
a proposed generative memory without changing the frozen transfer trial.

The reverse pitfall occurs earlier. At corner zero, `0*0 00* 00*` and
`0*0 0*0 00*` have the same support and the same answers to all twelve
immediate offers. Both wait on `00*`. On the following `*00` the first
waits and the second buys. A table of current actions loses that distinction.

## Why the projection is exact

The [EIGEN_HOLO butterfly](../EIGEN_HOLO/eigen_buddy/cybernetic_truth/rust_hadamard/src/lib.rs)
motivated an integer Walsh calculation. For edge e, let a(W,e) count its
endpoints inside box W. S keeps just the boxes meeting every observed edge.
For W in S each a is one or two. The log₂ likelihood numerator is the
sum of a(W,e) − 1 over the observations, with repetitions.

Apply the unnormalized eight-point Walsh transform to the indicator of W
and the endpoint indicator of e. Their transformed dot product is 8a(W,e).
The constant term contributes eight, and the parity term vanishes because
the endpoints have opposite parity. The six remaining products sum to
8(a(W,e) − 1). [The basis check](memory_basis.py) verifies all 840 cells.

For a given S, keep the columns for edges met by **every** member of S.
Every prior observation lies among those columns. Include a row of ones
for t and select independent exponent rows by integer elimination.
An integer decoder with a common nonzero denominator reconstructs each
row on each allowed column. Linearity then reconstructs it on every valid
history. A floating inverse only suggests the integer coefficients. The
acceptance check is an exact matrix equality. The initial empty history
has no columns. Both parity boxes always survive with weight one, so
normalizing cannot identify two distinct surviving exponent vectors.

| Independent counts beyond t | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Supports | 50 | 240 | 598 | 890 | 868 | 776 | 96 |

The Phase Transfer codebook independently obtained the same class counts
with a basis valid on all twelve columns. Restricting columns reduces the
number of coordinates in many supports without further reducing the number
of distinct probability distributions. Each new edge restricts S and adds
the corresponding column. A frame change permutes boxes and edges. The
replay checks all 42,216 support/edge transitions and all 168,864
support/frame transfers. It assumes a correct translation is already known.

## Why the decision classes are exact

[Backward induction](decision_memory.py) computes the optimal number of
successful continuations with exact integer counts. For each edge, buy if
the weighted number of certified continuations after revealing its endpoint
is at least the best wait count. A wait passes the updated posterior to the
next layer. The last draw always buys.

Within each S and t, label each of the twelve offers with zero for buy or
the positive child class number for wait. Compare the entire ordered row
by bytes, without a hash approximation. Child labels are local to the
child support. For a given parent support and edge this child support and
its frame are fixed. Inductively, equal rows mean equal behavior on every
continuation. Unequal rows either differ immediately or lead to different
child plans. Every edge sequence before purchase is possible because both
parity boxes survive. After buying, certification uses only S and the
measurements. This proves necessity and sufficiency **within the contract
that the decoder recovers S**.

For a delayed task take the tuple of the eight plan labels, one per corner.
XOR by that corner moves it to zero and transports each observed edge.
Matching all eight labels suffices. A differing label supplies a task and
continuation separating the messages. The sender needs an agreed encoding
for this family of policies, even though it does not know the chosen task.

[Lean](DecisionMemory.lean) checks the additive reconstruction argument,
equality of plans through their unspent observations, and the impossibility
of sharing a packet across different task vectors. Python performs the
finite enumeration, basis checks and connection to the actual policy.
All 20 time-layer policy digests match the frozen study. The replay settles
208,322,245,408,915,168,754,730 of 70 × 12²⁰ equally weighted paths.

## Benchmark and replay

The index benchmark projects the same positive edge counts, packs base-20
digits in 32-bit keys and deduplicates within each support and clock.
It builds one group at a time. Both methods reuse the same precomputed
compositions. Four alternating runs on a shared Ryzen 9 5900X, Python
3.14.4 and NumPy 2.5.1, with one BLAS thread, gave these wall times.

| Key | Seconds by run | Median | Key bytes if retained |
| --- | --- | ---: | ---: |
| Six vertex counts | 7.4670, 7.3964, 7.4874, 7.1915 | 7.4317 s | 374,461,804 |
| Selected exponents | 4.0567, 4.0663, 4.2809, 4.9182 | 4.1736 s | 176,636,188 |

Projection setup took 0.2884 s separately. The byte figures count four
bytes per unique key. They exclude action columns, offsets, decoder tables,
temporary buffers and interpreter overhead. Timings cover index construction
only. No end-to-end inference speedup was measured.

From `THOUGHT/LAB` with NumPy and Lean 4.35.0 available, use the launcher’s
disk-backed Scratch and run the following commands.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B _refactor/memory_basis.py --rounds 4
python3 -B _refactor/decision_memory.py
python3 -B -m unittest _refactor.test_decision_memory
lean _refactor/DecisionMemory.lean
```

[Reference counts and hashes](memory_reference.json) pin the two frequency
records and the separate Phase Transfer codebook snapshot. The latter was
a draft during this check. Its file is compared when present. Neither
replay imports the frontier solver. The tests also check the four-draw
literal result, reject unknown keys and recompute both forecasts from
the raw events.
