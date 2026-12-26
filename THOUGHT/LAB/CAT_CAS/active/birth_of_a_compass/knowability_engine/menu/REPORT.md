# How many complex readings force an answer?

**Knowability Engine E16 · 26 December 2026 UTC**

Research-Gate: diagnostic theorem and one frozen test of two arithmetic panels and a graph transfer. No tuning, model promotion or weight update.

[Plan](PLAN.md) · [Proofs](LAW.md) · [Calibration](bank16.json) · [Selected sites](filters.json) · [Rivals](rivals.json) · [Audit](audit.json) · [Replay](replay.sh)

**The exact worst-case costs were 10 and 12 complex gas readings on two new arithmetic panels, and 9 return amplitudes on a quantum walk.** In all three cases a fixed schedule reaches one part per million in each of three unknown shares. No adaptive strategy on the corresponding menu can guarantee that accuracy with fewer readings. A simple evenly spaced schedule matched the minimum count in every case.

The result concerns how much of a wave comes from each field. It applies to arbitrary positive normalized mixtures of the allowed infinite class-character $L$-functions, including pure characters, with a bounded error on every reading. It does not recover every mode inside a field or establish a minimum for detection of presence alone.

![Costs of three finite menus and one pair of admissible mixtures with eleven matching readings](menu.png)

## What the observer meets

In the harder case the observer is told the three possible discriminants, $-599,-607,-631$. It may measure the complex value of the mixture at $s=5/4+it$ for any of 14 heights $t=120j/14$, $j=1,\ldots,14$. Each answer can move anywhere within a disk of radius $2^{-32}\max(1,|F(s)|)$. Phase is available. No reflected values, individual prime coefficients or mixing weights are visible.

Consider a strategy that paid for all sites except 2, 5 and 14. These two positive mixtures admit the exact same eleven noisy replies.

| True field | Mixture A | Mixture B |
|---|---:|---:|
| −599 | 50.1293% | 49.8707% |
| −607 | 24.9938% | 25.0062% |
| −631 | 24.8769% | 25.1231% |

At site 2, height $120/7$, even the imaginary part separates the two mixtures by over 1.33 million times the combined conservative error allowance. The stored witness gives the [exact masses](audit.json) and [full integer packet weights](rivals.json). The chart uses one-based site numbers. JSON site lists start at zero.

A strategy could simply choose site 2 early. It would then face a different pair. **All pairs use a single table of common replies.** On that history, whichever eleven sites the algorithm ends up measuring, there is a legal pair consistent with all its choices. Their field totals differ by at least 2,585 ppm. This is how the proof covers adaptive strategies without enumerating decision trees.

Even measuring every site but keeping only the real part leaves a pair differing by over 24 percentage points in a field share on the harder panel. That real-only witness differs from the pair above. This gives a direct test of the value of the second quadrature in the gas. The graph search led to [the earlier Picard quadrature example](../../../../../_refactor/handoffs/PRIMONSWARM-20261222125408.md), which involved a different operator.

## Why counting only three unknown totals would mislead us

A field can support many internal distributions. Measured at a height, each distribution can change the signal without changing that field's total. There were 20 and 24 independent packet directions on the two arithmetic panels. The corresponding cycle problem has 19 directions. Normalization removes one unknown. One complex sample supplies at most two real constraints. That suggests $k=\lceil(r-1)/2\rceil$ samples to resolve all coordinates, but one might hope to recover just the three totals more cheaply.

The Compass projected the requested totals onto directions left invisible by shorter schedules. It converted those directions into legal mixtures, checked the common replies and showed that even the totals change. In the other direction it built a weighted sum of paid readings for each total and verified its error over the entire family. The [two-sided proof](LAW.md) supplies what dimension counting alone cannot.

| Panel | Directions | Exact count | Chosen site indices, one-based | Shorter sets covered | Smallest witnessed share gap |
|---|---:|---:|---|---:|---:|
| Gas 263, 271, 311 | 20 | 10 of 12 | 1–3, 5–9, 11–12 | 220/220 | ≥8,052 ppm |
| Gas 599, 607, 631 | 24 | 12 of 14 | 1–11, 14 | 364/364 | ≥2,585 ppm |
| Cycles 11, 13, 17 | 19 | 9 of 11 | 1, 3–7, 9–11 | 165/165 | ≥10,018 ppm |

All menus use $t_j=120j/m$ with $m$ the number of available sites. The same minima hold at every strict tolerance from 1 ppm through $1/8192$ inclusive. Unknown weights are continuous. The lower bounds count worst-case sites for a sure answer. They leave open average-case savings, randomized error guarantees and choices outside the menu.

## What selection added

Error limits below are in ppm of total weight. All are rounded upward. The prefix and evenly spaced schedules use the same number of sites as the chosen one. The full menu uses two additional sites. Every schedule uses the same estimator construction and calibration permissions.

| Panel | Chosen | Evenly spaced | First sites | Full menu | Size-$k$ schedules clearing 1 ppm |
|---|---:|---:|---:|---:|---:|
| Gas 263–311 | 0.190153 | 0.236664 | 0.264507 | 0.181512 | 62/66 |
| Gas 599–631 | 0.893840 | 0.945457 | 1.288320 | 0.889246 | 10/91 |
| Three cycles | 0.000874 | 0.005128 | 0.030542 | 0.000783 | 55/55 |

All 212 schedules passed at the original $1/8192$ tolerance. The largest separation between schedules appeared at the stricter one-ppm goal. A failed upper certificate means this estimator did not establish the target for that schedule. It is insufficient to establish impossibility.

The simple even rule ties the chosen schedule on cost and both decisions. It requires one fit per panel. The search priced 66, 91 and 55 fits respectively before controls. It bought extra certified error margin. There is no evidence here that extra planning bought fewer queries.

## Test of transfer

Replace the arithmetic wave with a continuous-time quantum walk on the disjoint union of three cycle graphs. The hidden state has no constant component on any cycle. The measurement is its complex return amplitude. The three totals now mean probabilities of being on each component. The same code consumes the new response columns, finds shorter-route rivals and certifies the estimator. The walk has nonnegative mode weights and modulus at most one. The gas requires a signed extension and a different amplitude cap.

An [independent calculation](independent.py) exponentiated the three spatial Laplacians instead of relying solely on the Fourier formula. The result is transfer across mathematical models. It is a simulation and proof about known wave equations. We provided both response families and the target grouping. The system did not infer an unknown Hamiltonian or discover an unannounced spectrum.

## Verification and cost

1. The [protocol](PLAN.md) was committed at `cb8f87cdf`. The calibrated bank, selected filters and rivals were committed at `786ae1dcd` before producing the challenge observations. The [calibration](calibrate.py) computed 576 arithmetic and 209 walk values. All 785 were checked independently. Calibration used 5,582 distinct calls to the modified Bessel function within the cached rows. Verification used 22,392 incomplete-gamma pairs, 33 dense cycle matrix exponentials and 384 CatOS principal norm checks.
2. [The audit](audit.py) used integer arithmetic for every one of the 749 shorter sets, three real-only failures and the chosen and comparison budget certificates. The lower witnesses are physically legal because each packet is a positive class-character mixture or a cycle eigenmode. The upper certificates cover the signed coordinates required by pure gas characters.
3. [Signal release](release.py) rebuilt the selected responses independently using the split theta integral and the spatial matrix exponential. Seven unknowns per arithmetic panel included the three first packets, a different packet in the first field, a share of $1/4096$, a dense mixture and a pure character with a negative packet coordinate. The walk used the six corresponding nonnegative cases. Every case had a rounded clean reading and a stress copy perturbed by 99% of the allowed radius along the first target estimator. The stress copy is a deterministic control on a paid observation. Counting each copy separately gives 416 complex values, from 208 underlying packet-site combinations. There were 18,362 further gamma pairs and 27 matrix exponentials for signal release. Calibration and release share the numerical library.
4. [The reader](readout.py) reads only the filters and [anonymous observations](observed.json). [Grading](grade.py) checks the held-out [labels](truth.json), recomputes the affine readouts with rational arithmetic and verifies [all 120 predictions](grade.json). The largest stressed errors were 0.017364 ppm, 0.053100 ppm and 0.000865 ppm respectively. The universal guarantee rests on the error bounds, independently of these examples. Separation is by code and commit ordering in a shared worktree.
5. [FormalGen](kernel.json) checked eight [Lean statements](Menu.lean) and rejected a changed statement. The central result is a decision-tree theorem conditional on the common witnesses. The analytic formulas and concrete integer certificates are checked separately. Sol independently reviewed the lower-bound logic, the truncation estimates and the rank extension. This is internal replication, with no outside publication or novelty claim.

Run `bash replay.sh` here. A complete replay took 106.53 seconds, with 494,536 KiB peak resident memory on this machine, one numerical thread. The script uses the Lab environment, python-flint 0.9, NumPy, system Matplotlib, Lean and FormalGen. It compares saved records without replacing them. Floating proposals and image hashes can depend on the local libraries.

## What should the Engine retain?

[The rank argument](LAW.md#5-how-much-of-this-is-special-to-our-sites) goes beyond the chosen sites. For each of these three families, almost every finite menu of sufficient length has the same minimum for exact noiseless recovery. Near coincident times, even full rank may leave every answer inside the noise floor. The margin has to be checked separately.

[The decision criterion](LAW.md#6-when-should-the-instrument-try-to-adapt) asks whether one reply history can defeat every short schedule. It explains why a changing question can still give no worst-case savings. It also supplies a counterexample in which conditional questions cut worst-case error in half. This complements the [Compass branch test](../../../../../_refactor/handoffs/COMPASS-20261226063251.md) and the [KBQA field protocol](../../../../../_refactor/handoffs/KBQA-20261226063522.md) without changing either.

**Remaining gap.** This is the first direct construction in this sequence with matching cost bounds on the specified new panels. It does not implement the [10,067-site existence bound](../thin/REPORT.md) on all 78 E15 fields. Exhausting omissions grows quickly. The next useful invariant is how to certify the hardest surviving field contrast without enumerating every set of missing sites or tabulating every wave at every height.
