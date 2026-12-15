# Study 252. How one prime pair sets the scale for the others

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

**The Compass recovered both weights in all 152 new ordered pairs on the
recorded waves.** The largest endpoint error was .011334 against a
limit of .03. Under bounded noise, the six closest norm-5 pairs were
exactly the six levels where a disturbance could break a prediction.
They supply a common scale to every other pair.

![The 76 levels and the precision needed to restore the six fragile ones](TRANSFER252.png)

## What was held out

[Study 251](ODD251.md) recovered the unordered norm-5 pair from the
odd-sector wave. We reused exactly its 76 numerical Picard levels and
one 1,535-reading packet per level. There were **zero additional primary
readings**. The input is the centered log magnitude of the finite odd
angular sum through radius 68, at angular index 64, real parameter 4
and times 0 through 767 in half steps. A constant gain cancels. The
observer has neither phase nor an absolute choice of lift.

We committed the [protocol](PLAN252.md) and [reader](transfer252.py)
at `9e0b30cdd`, then the [forecasts](sealed252.json) at `0ccf330b0`,
before computing the two new even-sector checks. The held-out quantities
were the oriented weights at $4+i$ and $5+2i$ and their conjugates, at
norms 17 and 29. Norm 13 is a familiar comparator. The levels themselves
are familiar, and the target frequencies are present in the tape.
All comparisons use the same seeds and conditional model. This tests
transfer to other coordinates of an observed signal. It establishes
neither new eigenlevels nor generalization to another population.

| Norm | Earlier levels | Later levels | Worst endpoint error | Without log correction | With pair reversed |
|---|---:|---:|---:|---|---|
| 13, comparator | 43/43 | 33/33 | .004333 | 72 pass, 3 miss, 1 open | 76 miss |
| 17 | 43/43 | 33/33 | .006213 | 74 pass, 2 open | 75 miss, 1 pass |
| 29 | 43/43 | 33/33 | .011334 | 30 pass, 46 miss | 76 miss |

Both weights must be within .03 of both ends of the corresponding
reference intervals. None of the primary predictions abstained.
Shifting the forecast by one level missed all 228 pairs. The reversed
pair on level 7 at norm 17 still passed because its weights are too
close for .03 to distinguish them. Thus 151 of 152 new pairs also
distinguish the reverse assignment at that tolerance.

For example, on level 57 the norm-29 forecast was
$(-1.621295,\ 1.681382)$. The original independent boxes, rounded
outward for display, were $[-1.613798,-1.609961]$ and
$[1.672294,1.676131]$. The first entry follows the direction paired
with the larger norm-5 weight. It need not be the larger entry.

## Why a signed difference survives lost phase

Let $a>b$ at $\nu=2+i$ and its conjugate, $S=a+b$, $Q=a^2+b^2$,
$X=a-b=\sqrt{2Q-S^2}$. At a second Gaussian prime of norm $p$, call
the weights $u,v$ in this convention. With angular arguments $A,B$
multiplied by the channel index, write $c=\cos A$, $d=\cos B$,
$h=\sin B/\sin A$. Define $R=(u-v)/X$. A simultaneous exchange of
both pairs changes neither $R$ nor the sum $T=u+v$.

For each target the program fits the two formal log coefficients on
250 synthetic integer examples and tests them on 250 reversed examples.
It chooses a unique sparsest fit of at most two terms among nine
specified features. We supplied the candidate lines, dictionary,
angular model and multiplicative recurrence. The fit determines which
terms survive and their coefficients. After removing radial decay,

$$F=L_{p/5}=hR,\qquad G=L_p=dT-cSF.$$

The sign in $G$ matters. In the original series the mixed term is
$dT+cSF$. Taking the log subtracts $L_5 F=2cSF$. Every non-leading
term has ratio $N/5$ with integer $N>5$. In a product with ratio $p$
or $p/5$, exactly one norm carries $p$. Every other norm needs at least
two factors of 5. Counting factors leaves just $5p$ or the pair
$(25,p)$ at ratio $p$, and just $p$ at ratio $p/5$. An independent
enumeration in [the verifier](verify252.py) checks every product
through ratio 29. Formal support does not control finite-window
leakage. A formal logarithm alone cannot certify the measured lines.

Whenever the divisors are nonzero, the reader uses

$$T=(G+cSF)/d,\qquad Y=XF/h,\qquad (u,v)=((T+Y)/2,(T-Y)/2).$$

The difference alone cannot determine the sum. Adding a common
constant to both weights preserves their difference. This is why
the second frequency is useful. There is still a global exchange
ambiguity in the magnitude-only data.

## Where the noise acts

All perturbations here are absolute errors in log amplitude before
centering. At 9.5 ppm each of the 1,535 readings can move by at most
$9.5\times10^{-6}$. Each rational projection has zero row sum, and
all four projections use one common error vector. No distribution
or independence is assumed.

* Both predeclared disturbances aligned with the target line $F$
  passed every check. Replacing $F/h$ in the gap with a less
  sensitive estimate from channel 24 at parameter 5 cost 768
  additional readings per level, 2,303 in total. The rule chose this
  for 13 and 17. Neither clean coverage nor independent interval
  coverage improved.
* Initial separate error boxes cleared 135 of 152 new pairs. The
  [shared calculation](precision252.py) cleared six more. An actual
  signed perturbation broke every remaining pair. The two norms
  respectively have 70 and 71 guaranteed passes, 6 and 5 witnessed
  failures and zero unresolved cases. The comparator has 71 passes
  and 5 failures.
* The key direction is the negative sign of the stencil
  $w_Q-Sw_S$. It moves the discriminant down. Keeping the two target
  lines fixed in a diagnostic recomputation still produced all 11
  new failures. Moving only those lines under the same attack
  produced zero. These component substitutions diagnose the attack.
  The full shared-tape disturbance is the realizable counterexample.

The term $\delta Q-S\delta S$ is divided by $X$ in the first variation
of the gap. Since $Y$ uses the ratio $R$, relative errors in the scale
can affect every recovered target. The six smallest estimated $X$ values
range from .253143 to .565709. The next is .856546. This ordering was
observed after grading, with no universal threshold inferred.

## How little extra precision suffices?

This is a retrospective resource calculation. Define a bit as a
halving of the admissible log error on every sample of one packet.
Keep the times, angles, center tape, estimator and number of samples
fixed. We did not acquire new experimental measurements or assume a
physical detector can make that trade. Repeating a measurement with
the same bounded error gives no such guarantee.

| Level ID | Extra bits per sample for 17 and 29 | Upper bound at this tier | Failing lower bound one tier cheaper |
|---|---:|---:|---:|
| 2 | 2 | .021820 | .043753 |
| 26 | 2 | .018269 | .035409 |
| 43 | 1 | .025830 | .051376 |
| 48 | 4 | .021487 | .030300 |
| 57 | 4 | .029584 | .033124 |
| 68 | 1 | .020945 | .041342 |
| Other 70 | 0 | .029961 | No cheaper tier |

The [independent secant calculation](audit252.py) bounds every allowed
perturbation at the listed depth. Each positive entry has a specific
input at the preceding depth that exceeds .03 against the nearest
edge of at least one reference box. All coarser cubes contain that
input. Since levels may be perturbed separately, the minimum under
these rules is $1,535\times14=21,490$ additional bits. Level 71 is
especially close at .029960365224. The other calculation gives
.029961215554. This optimum is specific to the reader and precision
menu. Different instruments or unequal precision within a packet
might do better.

The [Compass rule](policy252.py) uses a .018 perturbation budget and
reserves .012 for clean projection error. That reserve was chosen
after seeing the clean errors here. Each decision uses only stencil
sensitivity and the stored nominal tape, without the level's answer.
It selects 11 levels and spends $1,535\times23=35,305$ extra bits.
All 152 pairs are covered with worst bound .021487. The minimum and
the rule for all three norms, including 13, use 16 and 26 summed
binary digits respectively. No prospective claim attaches to this
precision policy.

For the first calculation, combine the four stencils in the linear
variation of each output before taking the sum of absolute values.
Use the exact residual of the squared gap to bound the nonlinear
part. For the independent check, let $X_0$ be the rounded-down
center root and $X'$ the unrounded perturbed root. Then

$$X'-X_0=\frac{2(\delta Q-S\delta S)+(2Q-S^2-X_0^2)-(\delta S)^2}{X'+X_0}.$$

The linear coefficient vector is affine in the reciprocal denominator.
Its one-norm is bounded by the larger endpoint value. The audit also
allows the product remainder and the root and final rounding errors.
Both programs recompute the rational projections from the same
integer stencils. Their methods for enclosing errors differ.

## Independent reference and limits

[Cosine inversion](cosine252.py) uses no odd-sector estimates. It
requires the forecast seal before running. For $m=S/2$,
$k=(Q-2)/2$, $s=(u+v)/2$, $t=(au+bv)/2$, use

$$A=\sqrt{1+k-m^2},\qquad X=2A,\qquad u-v=2(t-ms)/A.$$

The mixed modes are $(7,6)$ and $(9,8)$, of norms 85 and 145.
Both anchor boxes and the positive gap agree by overlap with the
earlier cosine references on all 76 levels. The assumed spectral
interval is the archived center plus or minus $10^{-7}$. As in
[Study 230](PICARD230.md), the cosine bounds condition on a solution
of the specified symmetry, normalization, recurrence and divisor
bound. No eigenfunction existence proof is supplied.

A one-height pilot with derivative nulling left the first anchor
unresolved. The two-height calculation retained every level.
Floating linear algebra proposes rows. Arb checks their action
including residual columns, spectral drift, higher order terms and
the omitted tail. The fast Bessel evaluation uses the
[modified Bessel equation](https://dlmf.nist.gov/10.25.E1),
[order recurrence](https://dlmf.nist.gov/10.29) and
[integral representation](https://dlmf.nist.gov/10.32.E9).
For bin center $C$, the disk of radius $C/2$ gives the integral
majorant $\exp(-C/2+1/C)\sqrt{4\pi/C}$. Every evaluation has
$|z-C|<C/32$, so the Cauchy remainder after 72 coefficients is at
most that majorant times $16^{-72}(16/15)$. Direct Arb values
overlapped the first evaluation in all 5,572 bins across the two
batches.

At level 57 the initial norm-29 interval was too wide to settle
four extra bits. [A second cosine solve](refine252.py) localized 55
coefficients and constrained the correlated derivative using those
intervals, with a direct second-derivative bound as in Study 233.
The norm-29 gap width fell from .007645876 to .000335224. Its boxes
sit inside the original boxes. The sharpened reference is used only
in the retrospective precision audit. The [original grades](grades252.json)
and [first noise results](precision252.json) stand unchanged.

This is evidence about finite odd and even representations in the
numerical Picard model motivated by near-singularity work. It says
nothing directly about observed black holes, all primes, or a
metaphysical interpretation of the common structure.

## Checks and handoff

Lean checked [nine conditional identities and implications](SplitTransfer.lean)
and [five error lemmas](RelativeError.lean). The support lemmas
take the valuation inequality as a hypothesis. FormalGen checked
two linked equation witnesses and six exact rational transfers
across three norms and two angles. The interval arithmetic, empirical
counts, code and physical assumptions are outside those Lean proofs.

The original interrupted OpenCode batch had no verified jobs to
reuse. Two independent Complementary batches on OpenCode Go
DeepSeek v4.1 Flash returned [three design reviews](delegate252.json)
and [two noise reviews](review252.json). We rejected a sign change
derived for the raw series and a substitution of the prime's integer
coordinates for its Hecke weights. We tested the suggested common
error direction directly.

From this directory, use Python with NumPy, SciPy, matplotlib,
python-flint 0.9.0 and the Lab's Lean 4.35.0. Supply managed disk
Scratch in TMPDIR. The full reference replay is the slow part.

~~~sh
for study in transfer252 cosine252 grade252 precision252 refine252 audit252 policy252 verify252 plot252
do
    bash ../compass_cpu.sh "$study.py" --check || exit 1
done
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../split_transfer252 --strict --verify-lean
~~~

**Next falsifier.** Freeze the .018 rule before opening another
split-prime target on these same levels. Require it to decide using
a perturbed pilot alone. Any confident error beyond .03 refutes that
extension. Count the cost of a pilot separately from extra precision.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh verify252.py --check
hardware dependency: none
