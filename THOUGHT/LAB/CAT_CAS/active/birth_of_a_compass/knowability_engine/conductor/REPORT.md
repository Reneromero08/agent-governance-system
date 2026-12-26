# E5 · The prime labels that disappear

**Knowability Engine · 26 December 2026 UTC · Diagnostic complete**

Research-Gate: diagnostic arithmetic, proofs and controls. No deployment or efficiency claim.

The Engine constructed **51 rival sums** before any of their measured coefficients disagreed. It then identified the active order on **50 of 50 target paths** with 78 one-bit readings. A simple strategy cost exactly the same number of bits. The lasting result is a distinction between what the calibration determines exactly and what can remain invisible even with complete coverage.

[Mathematical argument and sources](LAW.md) · [Protocol](PLAN.md) · [Sealed decisions](forecast.json) · [Outcomes](results.json) · [Lean receipt](kernel.json)

## One real collision

Take the imaginary quadratic field of discriminant $-47$. An order of conductor $f$ is the subring $\mathbb Z+f\mathcal O_K$. Each row is the theta series of a primitive form, counting representations up to simultaneous sign. Combine inverse classes into one row because their series agree. The full order has five classes, three after folding.

Move to conductor 5 or 7. In the first case 5 is inert and the class count grows by $5+1$. In the second 7 splits and the count grows by $7-1$. Both factors equal six. Both banks have 16 folded child classes. Choose a good prime represented by each child, show all the row coefficients there, then erase the prime names. The two resulting arrays agree exactly up to permutations, including all their nonzero values.

![Three parent rows have identical prime incidence above conductors 5 and 7. Two square tests separate the outcomes.](fork.png)

The Engine kept a third possibility alive. An instrument with both orders available could still be sending the unchanged one. It chose the parity of the **oriented total** at 25 first. An even answer identifies 5. An odd answer calls for a reading at 49. Even there identifies 7, odd identifies no change.

| Active conductor | Total at 25 | Total at 49 | Bits used |
|---|---:|---:|---:|
| 1 | 1 | 3 | 2 |
| 5 | 6 | 3 | 1 |
| 7 | 1 | 6 | 2 |

The table and [figure](figure.py) show full values for explanation after scoring. The controller only sees the selected bits and stops early on conductor 5. Three alternatives force two binary answers in the worst case.

## What the instrument constructed

For each shuffled bank the only calibration input was a matrix of integers. No conductor, field, list of primes, layer labels, grouping or class weights traveled with it. Exact linear elimination found a positive sum for every parent row using child rows. Each sum agrees with its parent at **every positive index coprime to the conductor** by the descent argument in [the proof](LAW.md). Each individual child misses at least one observed prime.

The ratio $h$ of the class counts is the sum of the coefficients in each relation. From 24 labeled lessons at 5 and 7, the program fit the local factor

$$
1+q-a_q-I+Ia_q,\qquad a_q=A_1(q),\quad I=\mathbf1_{\text{repeat}}.
$$

Here $A_f$ sums the classes with orientation restored. At a first unramified prime the factor is $q-\chi_D(q)$, and each repeated factor is $q$. The program inverted the product allowing either local type, retained no change, and planned questions across this conservative set. Some possibilities can disappear with more knowledge of the field.

The one bit that met the supplied threshold test among six options was the **parity of a square coefficient**. For odd unramified conductor primes in this experiment,

$$
A_f(m^2)\text{ is even}\quad\Longleftrightarrow\quad
\text{some full power }p^e\parallel f\text{ divides }m.
$$

The first even square on the prime axis therefore gives the exact exponent. This follows for the entire infinite sequence from the local recurrence. Every pulled-back character of two-power order also reduces to the same test at a prime above 2.

For example, in discriminant $-39$ and conductor $125=5^3$, the sealed tree asked at roots 101 and 125. At $125^2=15{,}625$ the unchanged unweighted coefficient was 7 and the unchanged order-four character coefficient was $-1$. Both became 100. Their different amplitudes left exactly the same distinguishing bit. These are coefficients of infinite series. This experiment concerns the order conductor, and a lift can preserve the primitive automorphic representation.

## How much information was left behind?

The frozen solver kept $h$. I found a second statistic in the same data. Above any self-inverse parent, count self-inverse children using the entries equal to 2 in the child rows. That count is $2^{\omega(f)}$, where $\omega$ counts distinct prime divisors. For fixed field, **$(h,\omega(f))$ determines the entire anonymous calibration record up to permutations**. The proof uses the two eigenlines of a reflection at a first prime and a single admissible eigenline upon repetition.

At $D=-83,f=55$, the frozen index $h=60$ left $\{1,55,59,61,77\}$. The first separating prime-power strategy needed four bits in the worst case and the sealed minimax strategy needed three. Four self-inverse descendants tell us there are two distinct conductor primes in the changed order. That eliminates 59 and 61 without a reading. Roots 5 and 7 distinguish $\{1,55,77\}$ in at most two bits. **This improvement was inferred after the run.** It is excluded from the score.

There is also a limit to what any such deduction could recover. Fix the field and allow every squarefree subset of the $N$ admissible primes through $X$. The number of different anonymous records is only $\exp(o(N))$. Even arbitrary adaptive yes/no questions require **$N-o(N)$ further bits** in the worst case. Asking each square once gives a matching leading term. Under a uniform prior the mean residual entropy is also $N-o(N)$ bits. The [counting proof](LAW.md) makes the observation contract explicit. Returning labels, witness frequencies or search costs opens other channels.

The asymptotic statement should not be used as a numerical forecast at small sizes. The [finite count](capacity.json) at $D=-39,X=97$ has 22 primes, 4,194,304 subsets and 1,376,256 records. The largest group contains 19 alternatives, requiring at least five more bits in the worst case. Mean residual entropy is only 2.11084301 bits. [Dynamic counting](capacity.py) enumerates products and multiplicities, without constructing millions of physical banks.

## Evidence and costs

The [protocol](PLAN.md) was committed at `5951e77b6`. The bank generator, inference code and [forecast](forecast.json) were committed at `88085eb75` before reading the target answers. The panel has 18 paired banks and four unchanged controls from four discriminants outside the lessons. Both active sides of each pair were scored, with ten further paths using the lifted order-four character at $-39$. These are related paths through 22 banks, not 50 independent fields.

| Check | Result |
|---|---|
| Parent sums versus independent descent | 51 relations, 1,165 correct child links |
| Held coefficients by direct lattice enumeration | 5,418 agreements at coprime indices through 128 |
| Coverage and ordering | Reordering preserved conclusions. Removing one covering column caused 22/22 abstentions |
| Single-order controls | 4/4 independent, no invented rival, no question |
| Unweighted targets | 40/40, 61 bits, 1,989 folded row evaluations |
| Lifted quartic targets | 10/10, 17 bits, 833 folded row evaluations |
| Strong simple controls | Support grouping matched elimination. Direct index formula matched 22/22 |
| Policies over $2\le m\le127$ | Composite minimax, prime-power minimax and first separating prime power each spent 78 bits on realized paths |
| Previous sign test given the true changed primes | 17/28 local distinctions, including 4/6 quartic |
| Outside scope | At $D=-39,f=3$ the coefficients at 9 were 1 and 3. At $D=-47,f=2$ those at 4 were 3 and 1. Both parity tests fail |

The 78 primary bits cost 2,822 folded row evaluations, with at most three questions on each realized path. Calibration was substantially more expensive. To fill 1,176 witness slots the source tried 75,399 lattice points and used primes through 609,379. It computed 117,973 matrix entries. Sparse elimination used 1,165 pivot subtractions. These counts describe one primary panel. Extra audit passes, permutations and deletion controls are separate.

[CatOS](../../neon_compass_aids/catos/v4/python/arithmetic_lfunc_v42.py) supplied the logarithmic derivative check. With $b(n)$ its coefficients, all 28 comparisons gave zero observed numerical discrepancy for

$$
a(q^2)-a(q)^2=\tfrac12\left[b(q^2)/\log q-(b(q)/\log q)^2\right].
$$

That consistency check reuses the coefficient source. It does not independently establish the theta series. Reusing the [E4 sign](../rotor/REPORT.md) misses inert changes. The exact simpler policy ties the learned policy here, so these results give no reason to update a model's weights.

## Limits, formal scope and replay

The investigator knew the panel and anticipated the square test. Sol reviewers checked the argument and challenged the collision. [Inference](infer.py) had a supplied affine basis, threshold vocabulary, linear combinations, multiplicativity, allowed order changes and complete calibration. It had to construct the relations, fit the local law, select a bit and plan the branches. [Freeze](freeze.py) ran the receiver in separate isolated Python processes. This is a reproducible input boundary. It offers no security guarantee against inspecting the generator, metadata, shuffle seeds or timing.

[Audit](audit.py) checked each inferred link by form descent, the actual support and entries of the paired calibration columns, and the off-conductor relations with a separate lattice summation. It scored every visited prediction by direct coefficient counting. The [FormalGen receipt](kernel.json) checks four [Lean statements](Boundary.lean) and rejects a mutation. These cover parity conditional on the recurrence, products, binary tree capacity and a shortfall implication. The descent, signature classification, character reduction and asymptotic counting are written mathematics. No claim of priority or solution for general automorphic $L$-functions follows.

From the Lab root run

```bash
bash CAT_CAS/active/birth_of_a_compass/knowability_engine/conductor/replay.sh
```

One full replay took 32.16 s wall, 4.13 s user CPU, 2.02 s system CPU and 483,892 KiB peak resident memory, including the Lean checks. It excludes plotting, review and Git. The [replay](replay.sh) checks the recorded outputs without rewriting them.

**Next question.** Can the Engine detect which arithmetic relations were erased by calibration, then choose a richer observation before enumerating candidate prime sets? The missed self-inverse count gives a concrete baseline for a fresh test. A stronger result would explain exactly which extra relationships change the information bound, including cases where the change buys nothing. This extends the [earlier hidden Euler work](../../automorphic_instruments/hidden_euler/LAW.md) and the [outside-inventory test](../../automorphic_instruments/outside_inventory/REPORT.md).
