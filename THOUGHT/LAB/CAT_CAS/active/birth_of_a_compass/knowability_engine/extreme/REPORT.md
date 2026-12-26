# When an entire field has to answer 2

**Knowability Engine E13 · 26 December 2026 UTC**

Research-Gate: diagnostic field-support certificate and rounding obstruction. No tuning or deployment.

[Plan](PLAN.md) · [Mathematical derivation](LAW.md) · [Instructions](bank.json) · [Anonymous data](observed.json) · [Decisions](predictions.json) · [Independent audit](independent.json) · [Replay](replay.sh)

**One field or several?** Given exact ordinary prime coefficients and a known range of imaginary quadratic fields, we can decide this question without reconstructing the wave inside any field. In the fresh catalogue, checking a specified field required **7 to 9 primes** with the greedy construction. Identifying the answer without a field label took **213 to 565** distinct queries on eight challenges. Both counts matter.

![At prime 84,407 two different fields attain 2. At the next prime 170,179 the donor reads zero and a half mixture reads 1. Greedy certificates use fewer instructions but many more distinct primes across the catalogue.](peak.png)

## Why this changes the problem

[E12](../heat/REPORT.md) tried to calibrate away all the variation inside a candidate field using a long thermal sum and a short correction. At one target it found two directions requiring different repairs after identical short observations. This time we asked which readings **cannot vary** inside that field. The first 128 coefficients of both fresh targets still fail to span their class differences. That failure does not prevent a field decision.

At a prime represented by the target's principal norm form, every one of its class characters reads 2. Every possible contributor anywhere reads at most 2. If a rival field is inert at that prime, each of its modes reads zero. The compiler keeps a rival alive until it finds a prime that forces this drop. Each such drop survives any positive mixture. For $k$ selected primes and foreign mass $\delta$ the total shortfall satisfies

$$
2\delta \le \sum_{p\text{ selected}} (2-a(p))\le 4k\delta.
$$

Thus a zero shortfall certifies a field, even if the signal contains many characters. This is a statement about where the weight lives. Determining the individual characters would require additional information. The proof uses normalized positive weights and exact ordinary coefficients.

## A trap with real series

Take fields of discriminants $-8231$ and $-12583$. Prime 84,407 is principal in both. Their signals and every mixture of the two read 2 there. The next prime 170,179 separates these examples. The true target stays at 2. The foreign packet reads 0. Their half mixture reads 1. A substitution of weight $2^{-384}$ reads $2-2^{-383}$.

The entire row for $-8231$ shows why distinguishing a known pair is cheaper than excluding **every** alternative.

| Prime | 84,407 | 170,179 | 216,179 | 252,163 | 74,143 | 177,763 | 202,243 | 34,949 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Target | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| Foreign packet | 2 | 0 | 0 | 0 | −1 | 2 | 0 | 0 |
| Foreign fields left by the inertness test | 1,202 | 570 | 259 | 115 | 48 | 17 | 3 | 0 |

Without 34,949 the supplied interval model still allows three other fields, including $-9451$. The eight-prime row costs $13\delta$ on this donor. The second target's row costs $12\delta$ on its own donor. Those factors are specific to the two donors. A new donor can give a different score at the same mass.

## Anonymous evaluation and calibration

Commit `f60129f68` fixed the study before arithmetic acquisition. We enumerated every fundamental negative discriminant with magnitude in $(8192,16384]$, a promise on all contributors. The [compiler](compile_bank.py) used no signal. It searched the 21,100 primes above 16,384 through 262,144. At each step it selected the target peak excluding the most surviving fields. Ties went to the smaller prime. The larger reserve menu was unnecessary.

The [generator](source.py) found 191 eligible ordered pairs sharing the first target response. It took the first and last, constructed differences of partial ideal zeta functions and shuffled the eight packets. These are selected challenges, with shared components. They are not eight independent statistical draws. The [reader](reader.py) sees public instructions and receives coefficient replies through a callback. It walks by row length then field magnitude, stops a row on a strict deficit, and caches each reply. A complete all-peak row identifies the field. If all rows fail, the signal is mixed. There is no donor label or answer-key input to this process.

| Target | Foreign field | Exact rank through 128 / class differences | Single | Same-field blend | Half foreign | $2^{-384}$ foreign |
|---|---|---:|---:|---:|---:|---:|
| −8,231 | −12,583 | 48 / 53 | 213 | 213 | 559 | 559 |
| −16,231 | −14,327 | 42 / 47 | 550 | 550 | 565 | 565 |

Entries are distinct coefficient queries. The reader identified both targets on both single-field cases and rejected purity on all four substitutions. All four substitutions passed the first target check. The same-field blends actually change the measured wave. Rank deficiency alone does not prove E12 would fail here. The new construction avoids that rank requirement and pays for a full catalogue.

## What the acquisition costs

| Public instructions | Primes per field | Median | Instructions | Distinct primes if read together | Highest prime |
|---|---:|---:|---:|---:|---:|
| Most rivals excluded next | 7–9 | 8 | 18,992 | 10,022 | 262,133 |
| Ascending productive primes | 9–15 | 12 | 28,945 | 3,740 | 142,949 |

Greedy uses 34.4% fewer instructions but requires **2.68 times** as many different addresses for the whole catalogue. Ascending wins the shared acquisition comparison. We did not run the adaptive search on the ascending menu and make no claim of a minimum. The greedy union also supplies a uniform upper bound of 10,022 for its cached reader. Loading the whole test fixture pays that union even if the decision routine asks for fewer values.

The construction enumerated 712,614 principal incidences and evaluated 52,539,000 public splitting signs. The two instruction lists, unresolved counts and metadata occupy 658,724 bytes in [bank.json](bank.json). A reader with ordinary sequential access could have to read a prefix through 262,133 instead. The physical cost of obtaining a large-prime coefficient from complex measurements is open. The recorded full replay took about 55 seconds with a maximum resident set around 494 MiB in this environment, with one numerical thread. This is a resource observation, not a comparative speed test.

The [graph's decision-probe study](../../../../../_refactor/DECISION_PROBE.md) motivated choosing observations according to the decision that would change. [Compass research on displaced work](../../../../../_refactor/handoffs/COMPASS-20261226053706.md) reinforces the need to count the other questions a choice displaces. Here a decision with an excellent individual cost can have a poor shared cost.

## Where the evidence stops

* The [independent implementation](independent.py) regenerated the field list, verified primality and integral representation at every selected address, then used scalar Euler tests in place of the compiler's reciprocity table. It verified **6,197,610 of 6,197,610** directed exclusions for each policy. Dropping the last greedy instruction from every row left 10,012 unresolved ordered pairs in the conservative model. A surviving interval is not necessarily a realizable class character.
* [Signal checks](audit.py) re-enumerated lattice vectors for all 80,176 replies. CatOS independently reproduced 40,088 principal counts by its rectangular Epstein builder and logarithmic derivative at primes. For these magnitudes $d\equiv7\bmod8$ and odd $p$, the equation $4p=z^2+dy^2$ forces $y,z$ even. Hence one may use $p=x^2+d(y/2)^2$. CatOS checks this principal part. It does not generate the nonprincipal component or grade the blind predictions.
* At 53 **fixed fractional bits** each tiny substitution matched the pure target over the entire bank. At 384 fractional bits all single-field explanations failed for both tiny substitutions. For these integral packets the first collision holds at **every prime** by the uniform displacement bound in [§6](LAW.md#6-what-rounding-destroys). In general, finite agreement only limits the amount of contamination.
* [Lean](Peak.lean) and [FormalGen](kernel.json) verified eleven statements including the lower and upper score bounds in parts, the zero criterion, error propagation and the integer rounding inequality. A changed lower-bound constant failed the statement lock. Class field theory, the arithmetic implementations and the limiting argument remain outside Lean.
* The local relations, goal, prime menu and selection rule were supplied. The software compiled and reused the discriminating addresses before observing the packets. It did not learn a new Euler law, train model weights or infer the correct representation from a raw waveform. The Sol reviewers challenged the mathematics independently of the executable checks. No external novelty review has taken place.

## A different invariant at infinity

There is a stronger mathematical reason to look at these primes. For nonreal unramified ideal class characters, **averaging half the ordinary coefficient over all primes represented by one field's principal form recovers the total weight of that field in the limit**. The argument in [§4](LAW.md#4-a-field-mass-from-a-limiting-prime-average) works even for absolutely summable mixtures over unbounded fields. It uses the trace of a projection onto the vectors fixed by a subgroup. Two Sol reviews independently checked the possible failure from multiple quadratic origins. This is a deduction from classical results. The finite menu is selected for exclusion and cannot be substituted into that average without a bias analysis.

The frozen stress case shows where the simple inertness test can fail. Among 3,097 tested principal primes for $-35$, zero were inert for $-7$, as quadratic reciprocity requires. More revealingly, for $-155$ and $-31$ inertness also fails, yet the prime 41 returns **2 versus −1** on nonreal modes. Splitting is only the first part of the information. The phase within a split field can still distinguish it.

**Next decision.** Can a finite instrument estimate field mass from complex values of the linear signal with a declared error and cost, without taking individual prime coefficients as free inputs? A fair baseline is direct prime extraction with the same observation window. The limiting average by itself supplies no finite cutoff. Identifying a quantitative obstruction or a useful accuracy guarantee would change what the instrument can conclude.

Run `bash replay.sh` from this directory to reconstruct the public instructions, regenerate the sealed signals, repeat both audits, check the Lean receipt and compare the chart. The [script](replay.sh) uses the Lab Python environment with python-flint, the system plotting environment, CatOS and FormalGen's pinned Lean toolchain.
