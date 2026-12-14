# Can two readers find their own reference?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes

**The two readers found a common product without a referee. They could
also orient each other without identifying any product.** These are
different tasks. The second one can be cheaper. The [communication
proof](MESSAGE234.md) gives a worst-case price for the free Gaussian
product model with 10 ppm individual noise.

![Two readers, a median and a mirror trap](UNLABELED234.png)

### Neon's two controls

Use the original [48 products](panel233.json) from the [shared
reference experiment](ANCHOR233.md). Conceal all labels, permute the
rows independently, change the common gain of each row for each
reader, and remove the reference. Alice reuses her eight readings
at height .05. Bob uses the 21 pairs of his $2+i$ filter at height
1. Their angular magnitudes are disjoint. Each estimates the
difference $x=x_{2+i}-x_{2-i}$ in its own frame. A single unknown
reflection reverses all Bob's signs.

* **Find a shared row.** Bob sorts by descending absolute difference.
  Two estimates of the same magnitude differ by at most the joint
  error $T=.057797036563$. If the magnitude exceeds $T$ and every
  neighbor is more than $2T$ away, neither reader can reorder this
  row across a neighbor and the signs are reliable. This does not
  require that they resolve the order within the rest of the list.
  The leading separation .09822547 falls short of .11559407. Ranks
  7, 13, 14, 15, 16 and 17 pass. Bob requests rank 7. His private
  row 18 and Alice's row 38 both trace to original index 47 after
  unsealing, with array indices starting at zero. It costs six bits
  for the request including a no-request option, then one return bit.
* **Use the whole population.** Sort signed differences. Pair the
  lowest with the highest, second lowest with second highest, and so
  on. A mirror negates every midpoint. The [one-way rule](MESSAGE234.md)
  uses one of 25 possible symbols here. Alice sends 24. It works without
  a rank request. This uses the whole list locally, never the other
  reader's list.
* **Replay the old sign questions.** With Bob reversed, either safe
  correction gives 305 right, 79 withheld and zero wrong out of 384.
  Of the 305, 210 concern other prime pairs. These are the original
  questions from those 48 rows. There is a separate transfer test below.
* **Add all 48 reflected copies.** With 96 products there are no
  isolated ranks. Every midpoint is zero. Both orientations fit.
  Safe readers refuse. An unsafe rule picks the most positive local
  row. They select opposite twins 15 and 63, both report positive,
  and agree on the wrong frame. On the same 305 issued questions
  every answer flips. Even without twins, picking the highest signed
  row failed on the original 48. The twin control demonstrates that
  the entire catalogue can be ambiguous, beyond a particular bad rule.

If every row has its reflected partner with the same multiplicity,
one world is the other with the private order reversed and the rows
permuted appropriately. There are identical possible transcripts even
at infinite accuracy. The indistinguishability applies to a catalogue
closed under the **actual observation symmetry**. It does not require
a claim that any particular collection of Bianchi newforms is closed.
The two views of a Picard level below were constructed deliberately.

### A smaller message found after the test

Take the ordinary signed median, averaging the central two for even
size. It reverses sign and changes by at most the maximum error in
any row. Alice sends one bit, positive on a tie. Bob only decides if
his median clears $T$ in magnitude. For the original 48, Alice has
$+.2728411$ and reversed Bob has $-.2727412$. The bit thus corrects
all 305 issued signs. Both medians are zero for the 96. On the 48,
neither the mean nor the midpoint of the two extremes clears the gate.
The [fixed statistics](median234.json) are retrospective.

### Asymmetry alone is insufficient

Start with the 96. Change only one member of a single mirror pair.
A nonzero sum of signed differences rules out closure under reflection.
Yet the previous exactly symmetric reports remain admissible. In
particular the two possible frames on the perturbed catalogue still
permit the same reports. [Two witnesses](edge234.json) make this
distinction quantitative.

1. Decrease one positive $2+i$ weight by .001. In the free model the
   log change is at most $.001r/(1-r)^2$ with $r=1/125$. Including
   the original lattice log uncertainty $3\cdot10^{-7}$ costs below
   8.430 ppm in relative error.
2. Keep the character construction. For angular power 580 change the
   frequency from $3572/32$ by $+10^{-6}$. The sum of the differences
   changes by between $-8.80733\cdot10^{-7}$ and $-8.80731\cdot10^{-7}$.
   [Recomputing all 286 sites](edge234.py) bounds the price of reusing
   the old reports below **.390 ppm**, including the enclosure. There
   is also a bound below 1.008 ppm uniform in angle and height.

For the latter bound, the weight derivative in frequency is at most
$2\log|p|$. The ramified term uses $r=1/8,\log|1+i|<1/2$. For real
coordinate $j\ge2$ there are at most $2j$ factors, each with
$r\le j^{-6}$ and $\log|p|\le j$. Bounding the log derivative by

$$\frac{1/8+4(1/16+1/24)}{(7/8)^2}$$

uses the first term and integral bound on $\sum_{j\ge2} j^{-4}$.
Multiply by $10^{-6}$, add the lattice log uncertainty, then convert
log error $L$ to relative error at most $L/(1-L)$. The shared reports
are an existence witness. Random repeated measurements could behave
differently.

### Registered test with new products

The [protocol and readers](UNLABELED_PLAN234.md) were committed as
b800b541. That hash seeded the [lattice producer](panel234.py) for
1,932 products, 12 catalogues per size, and 48 distinct products for
transfer. All powers are new, starting at 772 and increasing by four.
[Reports](panel234.json) and [blind decisions](blind234.json) were
sealed as 686fb822 before [grading](grade234.py). The seed is public,
so blinding is procedural. These are model-generated products with
analytic reference coefficients, not a sample of new cusp forms.

Measure just **one pair per reader per row** in each setting. Estimate
$x$ with $q(\log Z_{-m}-\log Z_m)/2$. [Integer rows](bound234.py) and
[ball calculations](bound234.json) charge the norm of the row times
$1/99999$, leakage from other fundamentals, higher powers and an
infinite tail as in the [odd projection bound](ANCHOR233.md).
The ceilings leave space for two rounding ticks of $10^{-12}$.

| Setting | Alice $(\lvert n\rvert,t)$ | Bob $(\lvert n\rvert,t)$ | Alice ceiling | Bob ceiling |
|---|---|---|---:|---:|
| Low | 512, 2.449 | 64, 1.866 | .02632 | .02310 |
| High | 512, 48.993 | 16, 48.789 | .01555 | .01415 |

Counts require correct orientation in **both** frames. Each catalogue
counts once. The clean counts repeat under a pressure trial shifting
every gap estimate toward zero with opposite 9.5 ppm errors on the two
readings. This trial and its reverse are paired controls, not a census
of noise. Every uncounted case for the safe methods is a refusal.

| Method | Low / 84 | High / 84 | Communication |
|---|---:|---:|---|
| Largest absolute difference with margin | 60 | 66 | One bit |
| Mean, follow-up | 75 | 78 | One bit |
| Median, follow-up | 76 | 80 | One bit |
| Request an isolated rank | 83 | 83 | Rank then bit |
| Signed rank midpoints | 83 | 83 | One of $\lceil N/2\rceil+1$ symbols |
| Examiner with both lists | 83 | 83 | Diagnostic only |

The 83 successes all exceeded the sufficient threshold in both settings.
The upper guarantee holds for every $N$. The matching lower bound
has the additional size restriction given in the [proof](MESSAGE234.md).
No requested rank ever pointed to mismatched identities. The unsafe
positive rule was wrong in one frame on 81 of the 84 catalogues.

### One refusal and a separate retry

The fourth four-row catalogue, group 15 in the file, has differences
$-.5934003,+.5767572,+.3872917,-.3823364$. Each is large relative to
the individual errors. As a sorted population the largest magnitude
of any opposite-rank midpoint is only .00832152. Both sign assignments
fit the two scalar lists. This is a limitation of those estimates and
bounds. It does not prove the raw readings are indistinguishable.

[After grading](retry234.py), use four pairs per reader at height
48.993. Alice uses $|m|=23,55,106,116$ and Bob uses $6,11,150,155$.
Their respective uniform error ceilings drop to .002523 and .002369.
The true gap between the two largest magnitudes exceeds .016643,
above $2(T+E_B)=.014522$. Even the worst allowed measurements leave
Bob's leader isolated by more than $2T$. The [new measurements](retry234.json)
give the correct one-bit calibration on this group and on the original
48. The full mirror control still refuses. The rank-midpoint code alone
still refuses on group 15 because its zero-message threshold is
conservative. This is a follow-up on selected data. The original result
remains **83/84**.

### What transfers to other primes and waves

Bob applies the recovered frame directly to the old height-one filters
on **48 additional products**. Their rows were excluded from calibration.
A zero decision suppresses all ordered answers. Each successful
calibration acts on the same predictions, so the denominator stays
144 regardless of how many times we test the multiplier.

| Pair represented by | Correct clean | Withheld clean | Correct with 9.5 ppm margin |
|---|---:|---:|---:|
| $3+2i$ | 48 | 0 | 48 |
| $4+i$ | 45 | 3 | 42 |
| $5+2i$ | 41 | 7 | 36 |
| Total | 134 | 10 | 126 |

All issued signs were correct. If the frame changes after calibration
all 134 clean signs are wrong. The robust column charges an additional
$\|q\|_1\operatorname{atanh}(9.5\cdot10^{-6})$ on the transfer sites.
This is separate from the pressure trial on calibration. In the earlier
[height .05 comparison](grade233.json), $5+2i$ had six clean calls and
zero robust calls. The phase here is $t\log|5+2i|=t\log(29)/2$.

Using the [six reconstructed Picard levels](PICARD230.md), one of two
branch lifts at each level gives 64 catalogues. Both sites worked on
all 64 choices, including the leading-row bit. Just 56 cleared the
low setting's advance guarantee, all 64 the high one. Presenting both
lifts together at all six levels produced refusal. The other-prime
test on these same levels and both views gave 34 correct signs and two
refusals out of 36 against the [even-sector enclosures](correlate233.json).
These are numerical replays with the inherited spectral and branch
assumptions. They reuse six levels. The input is a reconstructed
branch at radial exponent 6. No black-hole observation, critical-line
measurement or result on every Bianchi level is implied.

### Replay

Run in this directory with the existing [launcher](../compass_cpu.sh),
a managed disk-backed TMPDIR, Python with NumPy, SciPy, python-flint
and Matplotlib, and the Lab Lean 4.35.0 pin. The [independent tests](test_234.py)
check all fresh character reports against finite Euler factors, both
private permutations against the reference intervals, each calibration
multiplier on the complete transfer table, and small discrete cases
against exhaustive matchings. The [FormalGen driver](verify234.py)
runs 15 Lean lemmas and 66 extracted comparisons. The [proof note](MESSAGE234.md)
lists what is external to that check.

~~~bash
set -e
for step in bound panel blind grade edge retry median verify figure
do
    bash ../compass_cpu.sh "${step}234.py" --check
done
bash ../compass_cpu.sh -m unittest test_234
~~~

carrier: catalytic_tape
geometry: signed differences, their reflected multisets and the cost of orientation
tape-native loop: shuffle rows, measure signed prime differences, resolve a common frame and test other primes
repro: bash ../compass_cpu.sh verify234.py --check
hardware dependency: none
