# How much new order does an experiment reveal?

FRAME: readout
OFF-FRAME: residual order of archived byte streams under local composition
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error linotype_law.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate the next observable by operating on the traces
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous software measurement, no hardware claim

Research-Gate: diagnostic theory and counting identities for compass-counterfactual/062

[Proof plan](LINOTYPE_LAW.md) · [Verifier](linotype_law.py) · [Results](linotype_law.json) · [Study](linotype.md)

## A counterexample to learning the price of a join from its two sides

Consider two archives with four binary streams each.

| Archive A | Archive B |
|---|---|
| 0101 | 0100 |
| 0101 | 1101 |
| 1100 | 0101 |
| 1100 | 1100 |

Both have the same pairs and triples, including the boundary. Join every 01 into a new symbol X. The counts of raw letters just before X and just after X are identical across archives. This is all the information the registered regression uses for its targets. Yet the count of XX is two in A and one in B. The old number of successor-list orders is 1,058,400 in each. After the join it is 1,296 in A and 5,184 in B. The gain differs by **exactly two bits**.

The missing term describes how the new measurements interact. This counterexample rules out recovering the gain exactly from those two side distributions in general. It does not explain the magnitude of any particular benchmark loss.

## The full observable information in one pass

Assume we know the current directed pair counts. Every token type can be colored left or right. The boundary cannot join. We replace every left-right pair in parallel by its own fresh symbol. The complete family of possible replies is equivalent to two collections of counts.

1. Triples containing at least one ordinary adjacent pair of different types. The other symbol may be the boundary.
2. Ordinary quadruples abcd with {a,c} disjoint from {b,d}.

**Necessity.** For a selectable pair, choose colors that join it. The previous neighbor of this composite ends in one particular old symbol. Sum those neighbor counts by that last symbol. This gives the left triple. The first symbol on the other side gives the right triple. When both outer pairs of abcd can join at once, count their composites next to each other. The disjointness condition is exactly what makes a consistent coloring possible.

**Sufficiency.** Every boundary between surviving tokens corresponds to an old edge left unjoined. The quadruples give entries where both new endpoints are composites. The triples give row and column sums for each incident composite, so subtraction gives all mixed entries. The old edge count supplies the remaining singleton entry. This reconstructs every table, including boundaries. Choosing another coloring after a reply cannot distinguish two archives that agree on this basis for every one-pass restart.

The full four-letter histogram is a strict overestimate. The archives (0000, 1001) and (0001, 1000) have different quadruples yet agree on this basis. The [checker](linotype_law.py) recovered the same 134 classes in both directions on all 136 multisets of two length-four binary streams and all four colorings. This finite check complements the general argument.

## An exact accounting identity

Let G be the old count table. Write n(x) for its row sum at x. The boundary closes each stream, so column sums agree, including at the boundary. Define

```
N(G) = product_x n(x)! / product_xy G(x,y)!
```

This is the number of orderings of independent successor lists. Both orientations have the same price. The registered direction bit is redundant and remains charged. Some list assignments can leave disconnected cycles. N is the size of the code space, which can exceed the number of actual archives.

For each token x, divide its n(x) occurrences into classes by their new type, including those still single. An occurrence can join on at most one side because its color is fixed. Write D for the product of all those per-token multinomial coefficients. The size of each joined class is the old count of its selected pair. A right-colored token acquires its class on the tail of an unjoined edge. A left-colored token acquires it at the head. Each occurrence of a selected type therefore has one corresponding slot among those remaining edges.

For each unjoined edge xy, collect the refined counts H(u,v) where the new token u ends with x and v starts with y. They sum to G(x,y). Write M for the product of multinomial coefficients within these groups. Direct cancellation gives

```
N(H) / N(G) = M / D.
```

Each selected count factorial occurs twice in the denominators of D, once for each endpoint. One copy cancels the old internal edge and one becomes the new node factorial. All remaining edge factorials cancel against M.

Now give each old edge occurrence a distinct slot. At each type distribute its partner labels uniformly without replacement across its slots, independently across types. There are D assignments. Exactly M assignments yield the observed refined counts. Within each edge group the two endpoint classes specify the label assignment, and their multiplicities are fixed. Consequently

```
unrounded bits released = log2 D − log2 M = −log2 Pr(H | G, cut).
```

The probability is under this explicit combinatorial null. A code price cannot increase, even after rounding. This identity does not treat natural text as a random permutation. It allows an exact check on the learner's feedback using only aggregate observations.

## An expectation before touching the archive

For each unjoined edge of multiplicity r, let a be the size of one tail class among n slots and b the size of a head class among m. For an unsplit endpoint use its whole population. Let Z count slots landing in this particular cell. For any j, count all sets of j edge slots to get

```
E choose(Z,j) = choose(r,j) choose(a,j)/choose(n,j) choose(b,j)/choose(m,j).
```

For a self-edge at most one endpoint splits, so the unsplit factor is one. Expand f(z) = log2(z!) in the finite binomial basis with coefficients given by its forward differences at zero. Sum the displayed moments times these coefficients over the cells. The result is the exact expected sum of log factorials in the refined denominator. The refined node sizes are already fixed by the old table and the cut. This determines the expected unrounded code price for a proposed experiment without enumerating archives. It gives a benchmark for the value of an experiment under the null. The learner did not derive this formula.

## Checks on frozen evidence

The exact integer identities passed for all 512 transitions, including 128 for the learned rule. Every transition reduced the charged bit count. For the small binary census the checker enumerated 5,312 slot assignments. It verified each refinement multiplicity and the moment calculation by comparing exact rational products of factorials, without rounding logarithms. The archive ledger rounds its descriptive log columns to six decimals after the integer checks.

| Family | Rule | Sum log₂ D | Sum log₂ M | Charged bits released |
|---|---|---:|---:|---:|
| Python | Learned | 265,919.4 | 99,348.3 | 166,574 |
| Python | Surprisal | 267,148.1 | 99,923.9 | 167,229 |
| Lean | Learned | 282,441.0 | 96,871.7 | 185,567 |
| Lean | Surprisal | 286,724.7 | 100,935.2 | 185,787 |

Both terms matter. The simple rule made a larger split in both families and lost more of it to the remaining ordering freedom. Its net gain still won. The equality is retrospective. The expectation concerns an explicit null and carries no measured forecast advantage.

## Connection to Neon Wave 59A

[Neon's implementation](../neon_compass_aids/neo_catalytic_bridge/run_wave59a_compass062_multinomial_and_ridge.py) scores one pair of count n by summing the two log binomial coefficients at its endpoints. For a single selected pair this equals log₂ D exactly. It is an upper bound on the unrounded gain. The two examples above have identical D = 4,900 and M of 6 and 24. A positive bonus added to log₂ D cannot recover either exact price. Even D is generally nonadditive across a simultaneous cut. Splitting two occurrences into two different joined classes gives two assignments, while separately pricing the two binary choices counts four.

The [peer ledger](../neon_compass_aids/neo_catalytic_bridge/wave59a_compass062_multinomial_results.json) reports 15,647 and 9,884 residual bits from the binomial score alone. That makes it a stronger retrospective comparator on both families. Adding the fitted term cost 131 and 118 bits. These are the peer's same-bank diagnostics, outside the registered comparison.
