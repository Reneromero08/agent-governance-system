# Which joint measurement reveals a hidden connection?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks

## Access and identifiability

A row has a uniform K-subset of n = 22 controls. Its indicator is X.
Given X, all reported draws are independent. A sensor at i hits
with probability (l + (h−l)Xᵢ)/67. The same two rates apply at
all controls. Outcomes use a separate target instrument.

For the [parent prediction](../active_cadence/METHOD.md), the true
weight of (0,1) at i is wᵢ = 1 + 14Xᵢ. Start fresh on the word,
condition on (0,1) and on the next queried first symbol being 0.
The resulting start law is proportional to wᵢ and its normalization
is the same for every word. For a permutation f of successors,
the chance T of another partner 1 satisfies

    P(T=1 | X) = Σᵢ wᵢ w_f(i) / (67 Σᵢ wᵢ)
               = (22 + 28K + 196C) / D
    D = 67(22 + 14K)
    C = Σᵢ Xᵢ X_f(i).

Each training permutation has cycles of length at least three.
Consequently C counts each undirected edge once in a simple
2-regular graph. Reversing any component leaves C unchanged.

Every naming of the controls yields exactly the same law for X.
Couple two different charts using the same X in **public** coordinates,
the same noise at each control and the same random seed for the
observer. All sensor-only transcripts agree inductively, including
under history-dependent querying, repeats and stopping. Any procedure
claiming to return the true chart from these data must fail on at
least one member of the coupling. This argument assumes independent
fresh uniform subsets. It would fail for a spatially correlated prior.

Even with a single ticket outcome T and arbitrary repeated probes
at only one distinct position i, the population law is chart
independent. Conditional on Xᵢ, two edges touch i and twenty do
not. The conditional mean of C therefore depends only on Xᵢ.
This last argument concerns **one** outcome draw. For the fixed-step
22-cycle or the two 11-cycles, vertex transitivity also makes repeated
outcome counts uninformative about the location of a single handle.
No higher-moment assertion about the unequal loops is needed.

## The first informative mixed moment

Let Hᵢ be one binary hit. For distinct i,j the terms of degree zero
and one in E[T Hᵢ Hⱼ] are independent of the pair. Only the term
in E[C Xᵢ Xⱼ] can select an edge. Write pᵣ for the probability
that r specified distinct controls are all high.

| Pair | Both endpoints already marked | One | Neither | E[C Xᵢ Xⱼ] |
|---|---:|---:|---:|---|
| Edge | 1 | 2 | 19 | p₂ + 2p₃ + 19p₄ |
| Nonedge | 0 | 4 | 18 | 4p₃ + 18p₄ |

The difference is p₂−2p₃+p₄, the probability that two specified
positions are high and two other specified positions are low.
The edge-minus-nonedge contrast for a single outcome and two hits is

    Δ = 196(h−l)² binom(18,K−2) / (67² D binom(22,K)).

It is positive for 2 ≤ K ≤ 20 and l ≠ h. Sensor reversal leaves
the sign unchanged. With the original parameters Δ is approximately
0.000221349. With the weaker channel it is 0.000091476. Counts from
eight repetitions of each independent variable multiply the contrast
by 8³. The [direct calculation](contrast.py) checks every pair and
training graph by enumerating every K-subset. This is an exact
population result. Estimating the small difference takes many rows.

## From counts to a graph

The [panel generator](private_panel.py) samples the fixed cardinality
sequentially. At each position the chance of high is the remaining
quota divided by the remaining number of slots. The three target
counts share the same word and use independent fresh randomness.
Calibrations for the two halves use separate seeds. Eight repetitions
of each column yield counts in 0 through 8. The program borrows a
dirty tape, shifts by the paid counts, copies them out, uncomputes
and checks byte restoration for every batch. [Counts and tape digests](moments.jsonl)
are reproducible sufficient data. The solver uses ordinary additional
memory. No computational advantage is asserted.

For N rows of sensor counts Y and one target count column Z the
[estimator](anonymous_fit.py) computes, on distinct pairs,

    Sᵢⱼ = N Σ Z Yᵢ Yⱼ − (Σ Z)(Σ Yᵢ Yⱼ)
    Lᵢⱼ = 20 Sᵢⱼ − Σₖ≠ᵢ Sᵢₖ − Σₖ≠ⱼ Sₖⱼ.

Subtracting the endpoint sums removes additive endpoint effects
up to a constant. Every vertex has two neighbors so these sums
are equal in the population. Centering on the outcome also subtracts
a pair-independent population term. Each batch uses binary64 dot
products only on nonnegative integers whose sums are at most
2^17·8³, well below 2^53. Ranking calculations use integers.
The readings-only control substitutes Σ Yᵢ Yⱼ for S. A second
control cyclically shifts the target counts one row within each
1,024-row batch. The sensor array stays fixed.

Split at the unique largest gap of the 231 scores. Discard a tied
or inconsistent split. The graph estimator never sees a desired
edge count. Only afterwards does the [decoder](predictions.py)
apply the step-length promise separately to each recovered graph.
The lag-three decoder gets no lag-two fit. The [scorer](score_order.py)
reads the private chart after verifying the prediction lock. It
independently checks integer scores, connected components and every
predicted distance. The two control columns test for spurious
agreement. They do not define a general false-positive rate.

## Interleaving two loops

The lag-three graph gives a traversal of the true ring by indexing
its vertices at 15 times the desired step modulo 22, since
3·15 ≡ 1 mod 22. Choosing the opposite orientation reverses every
step but preserves distances. A step-two traversal reaches only one
parity. Fix an orientation and origin A0 on one of the two recovered
11-cycles. Every underlying undirected clock must alternate the two
cycles. Its order has the form

    Aᵢ, B_(j+σi), A_(i+1), B_(j+σ(i+1)), …    modulo 11

with j in 0 through 10 and σ in {−1,+1}. Conversely each traversal
squares to the observed two loops. The next B label and its traversal
direction distinguish all 22 orders once the A direction is fixed.
For a given Aᵢ and Bₖ, either neighbor position and either sign
give four compatible orders. All four appearances have the same
prior weight. No edge is shared by all orders.

Because step-two data have the same law for every interleaving,
a uniform prior over the 22 orders stays uniform. Even knowing
every bit of a fresh word does not update it. With s highs on A,
there are s(8−s) possible high cross pairs. Averaging over orders,

    E[C | X, two loops] = 4s(8−s)/22
    E[11C−32 | X, two loops] = −2(s−4)².

This gives zero optimal value even for an observer with all true
bits, and hence for any weaker sensor that carries no order
information. Other priors and ticket prices need their own calculation.

The [disclosure calculation](lifts.py) conditions this family on
specified true cross links. A named neighbor of A0 leaves four
orders. Both neighbors leave two, and learning both neighbors of A1
as well selects one. Each possible disclosed label pattern maps to
the one scored by relabeling the B cycle. The expectation after
a disclosure is taken over orders **before** deciding whether to
buy. Interchanging that maximum and average would incorrectly
give the observer the private order.

## Verification boundary

The [Lean source](Order.lean) checks the contrast arithmetic, cyclic
inverse, parity, interleaving counts, passive bound, menu dominance
and size lower bound for the 26 certified quotes. The
[FormalGen receipt](proofs.json) and [direct kernel check](proof_order.py)
bind the price table to the independently audited values. The
probabilistic assumptions, conditional independence, extraction
of graphs and coverage of word and policy enumeration are checked
by mathematical derivation and Python. They are outside those Lean
statements. [Test suite](test_order.py) · [Replay](run_order.py)

## Next step

carrier: catalytic_tape
geometry: anonymous lag graphs and the family of compatible cyclic orders
tape-native loop: borrow, shift by pi, extract paid counts, reverse and verify
repro: python3 -B run_order.py check
hardware dependency: none
