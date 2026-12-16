# Study 274. Can a faulty detector imitate a second wave?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify274.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish spatial drift from a detector fault with one arbitrary reading
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived odd Picard fits and prior windows only
OFF-FRAME: calibrated log channels and synthetic interventions on the same measurements

**Yes.** With the original wiring, a fault can copy the spatial drift of every two-wave sum in this experiment. Reversing the detector ports separates the two mechanisms when the drift is large enough. One arbitrary bad reading still leaves an exact test.

**The strongest result is an exact split on the chosen archive.** With all 76 single-wave profiles available, the Compass can rule out every faulty single for 2,131 of the 2,850 equal sums. For each of the remaining 719 sums a single with faulty gains can give exactly the same record, even with unlimited repetitions of these settings. The catalogue test was an exploratory extension after the frozen drift experiment.

![Separation and overlap across all equal sums](FAULT274.png)

| Reader | Guaranteed separations | Maximum log readings |
|---|---:|---:|
| Drift at the original scale | 1,659 / 2,850 | 18 |
| Drift with both scales | 1,874 / 2,850 | 36 |
| Stored singles, original scale | 1,898 / 2,850 | 20 |
| Stored singles, both scales | **2,131 / 2,850** | **40** |

Each instrument uses 80 signed spatial evaluations, 40 per height, before the logs. These are reusable in the model. Without reuse, a fresh 40 values per contrast would cost up to 360, 720, 400 or 800 evaluations respectively. The catalogue supplies prior information from the existing fits. Counts give worst-case guarantees regardless of where the bad reading lands.

## The intervention

Use the [two split-prime operators](STUDY273.md#4-from-local-prime-operators-to-an-infinite-wave) $P=D_{2+i}$ and $Q=D_{3+2i}$ from the preceding study, with $D_\nu=T_\nu-T_{\bar\nu}$. In the [Picard model](https://arxiv.org/pdf/2507.08788#page=33) the Hecke operators commute with one another and the Laplacian. A single split operator can leave the odd subspace. The prior argument uses two parity changes and a simple **odd** Laplace eigenline to obtain $Q=tP$ on a wave with nonzero anchor. This predicts a constant contrast wherever both logs are finite.

At $z=1/7+i/11$ take the two heights 7 and 8. Form $P+kQ$ and $P-kQ$ coherently, first with $k=1$, optionally again with $k=2$. The true contrast at a height is

$$
C_h=\log|P_h+kQ_h|-\log|P_h-kQ_h|.
$$

Switch the outputs between the detector ports **after mixing and before the suspect gains**. In wiring $s=\pm1$ the observed difference is

$$
d_{h,s}=sC_h+b_h+e_{h,s}.
$$

A common log gain may vary freely between pairs. The differential gain $b_h$ is arbitrary at each height and must remain fixed across the two switch positions and repeats within a scale. Each good raw log has independent absolute error at most 0.012, so a difference has radius $E=0.024$. Additionally replace **any one log by any finite number**, under either explanation. The decoder even tolerates replacing an entire contrast. A marked missing value can be treated as the one replacement by supplying a fixed number. The guarantee assumes exact coherent inputs. It excludes faults shared across multiple samples before mixing.

The [frozen plan](PLAN274.md), [designer and decoder](switch274.py) and [emitted design](design274.json) are at **432db5f53**. I supplied the fault model, legal port switch, three-valued coefficient grammar and adaptive schedule. Without wave data the designer solved for two nuisance-cancelling directions on the ordered cells $(7+,7-,8+,8-)$.

| Signs | Noiseless result | What a nonzero result detects |
|---|---|---|
| $+,-,-,+$ | $2(C_7-C_8)$ | A departure from the single-wave prediction |
| $+,+,-,-$ | $2(b_7-b_8)$ | A change in differential gain between heights |

Both can fire. If neither fires, both purity and detector health remain open. A fixed bias common to both heights drops out of the second comparison. For any sum with profile $M_h$ and a single with profile $S_h$, setting $b_h=M_h-S_h$ for the single gives identical forward contrasts. The sign reversal breaks that equivalence. A change in $b$ that follows the switch can defeat it again.

## Why nine comparisons suffice

A comparison consumes two logs. Under the declared one-error model the Compass considers every possible location of the bad comparison. For a given deletion, each setting's remaining observations intersect in an interval of possible noiseless values. Skip empty intersections. For each of the two signed sums take the hull over all surviving boxes. An empty set means the error model failed. A drift is certified when zero is outside its hull, with a small tolerance for numerical fits.

1. Measure each of four settings twice. Stop at eight comparisons if each hull has width at most $8E$ in signed-sum units.
2. Otherwise take one extra comparison at the setting with the largest absolute difference between its first two readings. Recompute both hulls. Their widths are now at most $8E$, even if the ninth reading itself is bad.

Here is the invariant behind that choice. Compare any two explanations of the transcript. Sign-normalize observations for the desired sum. If the explanations share a good observation at every setting, each latent value differs by at most $2E$. Otherwise both explanations spent their only error on opposite copies of a single setting $i$. At that setting the difference is at most $2E+g_i$, where $g_i$ is the observed first-pair gap. It cannot be the triply read setting $j$, since three readings leave a shared good one. At $j$ both original observations must now be good in both explanations. The difference there is at most $2E-g_j$. The other two settings cost at most $2E$ apiece. The excess cancels because $g_j\ge g_i$. [Lean checks this diameter argument](CompassSwitch274.lean) for integer ticks, including distinct error assignments and arbitrary signed readings. The same inequalities hold over the reals.

The signed sum is twice the desired drift. Its width bound therefore guarantees rejection of zero whenever the **true** absolute drift exceeds $4E=0.096$. The ordinary no-substitution threshold on a **measured** change is $2E=0.048$. The two budgets pay for noise in both competing explanations. At true drift 0.096 two ideal profiles can still share an observation. Our finite tests allow an additional $10^{-10}$ in drift for quantization and truncation. The observed largest single-wave drift is below $10^{-12}$.

### A lower bound and a trap

For a fixed schedule, every necessary setting needs three visits. Otherwise two explanations can blame opposite observations at a twice-visited setting, or ignore the only visit. Twelve comparisons are sufficient by the median at each setting. For an adaptive schedule follow an all-zero history. Any setting visited at most once can still hide an arbitrarily different value by spending the one replacement there. Thus an eight-comparison guarantee would require exactly two visits to every setting. At the last query, change the answer for that setting by an arbitrarily large amount. The pure explanation blames the last answer and the changing one blames the first. The transcript is identical. The changing profile can be realized in the abstract contrast model since any finite $C$ has a real ratio $\tanh(C/2)$, and $b$ is free. This proves **nine adaptive versus twelve fixed** in the unrestricted four-setting contrast model. It is not a lower bound for every physical sensor or for a finite dictionary.

Even an innocuous-looking gap can force the ninth reading. In signed coordinates let every first-pair reading be $E$ except a single $3E$. Each pair gap is at most $2E$. Latent values all zero fit if the $3E$ is bad. The values $4E$ at that setting and $2E$ elsewhere fit if the other copy there is bad. The latter signed sum is $10E$, already beyond the $8E$ detection budget. The [attack replay](attack274.json) verifies the example at all four locations. It also challenged the adaptive decoder on 28,864 records, including 192 substitutions on the final comparison. It stopped at eight on 11,776 records and needed nine on 17,088. These are deterministic stress cases.

## What we ran

[Field replay](fields274.py) evaluates the actual spatial branches on radius-23 numerical series. It groups equal radial arguments, evaluates the sine factors at the original points and uses Arb at 288 bits. For spectral parameter $r<51$ and Bessel argument $x>240$ the bound $e^{\pi r/2-x}\sqrt{\pi/(2x)}$ follows by taking absolute values in the [Bessel integral](https://dlmf.nist.gov/10.32.E9). That remainder is paid as a ball. Each response interval is stored at scale $10^{32}$. The first four spectral parameters come from trial270 after matching the full radius-18 subsets to first272. The other 72 rows come from trials271. We checked the shared height against the earlier direct evaluation for IDs 4 through 11. Equal sums use the same normalized sine coefficients $W_{21}=1$ and scaled kernels as Study 273. Equal coefficients at the source need not mean equal power at a detector.

[All-pair grading](score274.json) includes every unordered pair, both gain settings, the forward-matched single and the compensated mixture that hides its change on the forward readings. At each scale it also ran 8,626 deterministic challenge transcripts including all 76 singles. These forced a ninth comparison to exercise replacement in every position. The first flag rejects constant wave contrast and the second rejects constant differential bias. The reported guarantees use the all-error theorem. In these replay attacks no pure wave received a false wave flag and no bias-free sum received a false gain flag. A flag is evidence against a particular model. It does not prove the exact source count.

The first scale guarantees 1,659, the second 1,592, with 1,377 shared. Doubling the weight adds 215 previously missed cases but loses 282 on its own. The calibrated check on the earlier [eight infinite-wave windows](STUDY271.md#independent-full-wave-checks) covers 13 of their 28 sums at the first scale and 16 of 28 across both, using the projected reference intervals from [Study 273](sentinel273.py). For 4 + 5 the first scale has certified drift at least 0.106136890373. It still clears the worst-case 0.096 threshold after one arbitrary replacement. Its numerical second-scale drift is only 0.01828. This inversion matters when choosing a measurement. The full 76-level test uses numerical fits. The interval results reuse the prior analytic simplicity and existence arguments.

### Two independent ways to lose information

For the real ratio $t=Q/P$ write $C_k(t)=\log|(1+kt)/(1-kt)|$. Squaring the equality at two sites and subtracting gives

$$
4k(t_7-t_8)(1-k^2t_7t_8)=0.
$$

Two distinct ratios can look equal when their product is $1/k^2$. Two different positive scales remove this exact reciprocal ambiguity for finite real ratios and finite logs. Noise still hides close responses. This argument does not extend unchanged to complex ratios.

Another limit precedes taking logs. For pure component ratios $x,y$ and reference values $a_h,b_h$ the mixture has
$$
t_7-t_8=(x-y)\frac{a_7 b_8-a_8 b_7}{(a_7+b_7)(a_8+b_8)}.
$$
Thus the separation needs both different prime responses and different relative visibility across the two sites. The numerator is the same area that appeared in [Study 273](mixture273.py). In 0 + 51, the reference contribution of wave 0 is under 48 parts per million of wave 51 at height 7 and under two at height 8. The largest log-contrast difference from 51 across all four coordinates is about 0.00000382.

The fault location is essential. A pre-switch error that multiplies $Q$ by nine at just one height changes a constant ratio $1/3$ into $1/3$ and $3$. It matches a varying ratio at **every** amplifier setting. Switching downstream logs cannot decide why the inputs changed. This gives an explicit failure beyond the registered detector class.

## The catalogue extension and its exact obstruction

The 976 sums without a drift guarantee raised a sharper question. Can any **one of the known 76 singles** explain the whole record? Define

$$
R(M)=\min_{i\in\{0,\ldots,75\}}\max_{h,k}|C_{h,k}(M)-C_{h,k}(i)|.
$$

This observer stores two or four contrasts per single, depending on the settings used. It protects each height separately with two reads in each orientation and an optional fifth read of the more disputed orientation. Apply the same cancellation proof to two settings instead of four. The diameter of the feasible signed difference is at most $4E$. The latent contrast, half this difference, has diameter at most $2E=0.048$. The reader rejects a single as soon as any coordinate interval excludes it. It never receives the true pair index.

* **Above 0.048** every single is ruled out on some coordinate, for every allowed error. The measurement tolerates one arbitrary substitution even separately in each local panel.
* **Below 0.048** choose a minimizing single. Pick small nonzero opposite gain offsets at the two heights, bounded in magnitude by half the remaining slack. The two ideal records then differ by less than $2E$ in every switched contrast. Give both explanations their midpoint in each cell. Each contrast error is at most $E$, realizable by splitting it between the two logs, and the unknown common gain aligns the means. The record remains compatible through any number of repeated queries to these cells. No corruption is even required. At equality zero offset is enough. There are no threshold ties here.

The [catalogue checker](catalogue274.py) constructs these witnesses and charges two ticks for the two rounded contrasts. The smallest distance to the boundary in the two-scale comparison remains above 0.0001008 after rounding. The [replay](verify274.py) also checks every distance to the two ingredients independently. Of the **719** shared-record cases, 672 can mimic a constituent and **47 require another single**. The pair 14 + 23 can imitate single 12 at maximum discrepancy 0.043914. The pair 30 + 31 has drift only 0.03323 but lies over 0.31 away from every known single. Prior memory helps in the latter case.

This is an exact split at the declared settings, normalization, fault class and catalogue. It does not bound other heights, new prime channels, different mixtures, different error floors, or unseen waves. Inside the working hypothesis that entropy is the boundary, a shared record is a direct witness of lost information. More repeats of that record cannot restore it.

## Verification and the next inference

The [Lean file](CompassSwitch274.lean) checks the two directions, the local cancellation steps and full four-cell adaptive diameter, the integer budget, a small ambiguity witness, restoration and the reciprocal identity. [FormalGen](../precision_limits274/) links two error laws and verifies four exact transfers. The archived field enclosures, physical assumptions, lower-bound argument, two-cell specialization and catalogue count remain written mathematics and replayed code. [Four OpenCode Go DeepSeek Flash reviews](delegate274.json) helped challenge the switch, fault boundary, cost and alias. We corrected the factor of two between contrast and constituent log error and used the full deletion intervals.

The next measurement should distinguish one of the 719 shared records. Rank candidate sites by separation of the **two explanations that actually tied**. For a hidden constituent, seek a point where its reference contribution grows relative to its partner. For a third-level impersonation, ask where the mixture and that single disagree. Calibrate upstream gain separately before interpreting a violation as another wave. This need not involve another spectral band.

Use the same disk-backed Scratch, Python 3.14, NumPy 2.5.1, python-flint 0.9.0, Pillow 13.0.0, Lean 4.35.0 and Lab FormalGen environment as Study 273. Run from this folder

~~~sh
bash ../compass_cpu.sh -I -S -B switch274.py | cmp - design274.json
bash ../compass_cpu.sh verify274.py --check
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits274 --strict --verify-lean
bash ../compass_cpu.sh plot274.py --check
~~~

Carrier: catalytic_tape
Geometry: wave and detector contributions under a two-port exchange
Tape-native loop: borrow two raw log words, extract the contrast and uncompute with exact integers
Repro: bash ../compass_cpu.sh verify274.py --check
Hardware dependency: none
