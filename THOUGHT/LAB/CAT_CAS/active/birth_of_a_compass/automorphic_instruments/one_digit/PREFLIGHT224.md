# When should the Compass switch from gas to reflection?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh preflight224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Neon suggested testing two numbers before a gas purchase. How
much can the target change a reading? How large a change could the
omitted factors produce? The answers concern a requested accuracy
and a specified instrument. Here the accuracy is .03, the reading
tolerance is strictly below 10 ppm relative to the reported value,
and the one free coefficient ranges over $[-2,2]$.

### A result that holds at every allowed frequency

[The original derivation](RESOLUTION224.md) gives a sharp
one-coordinate threshold for probes in $\Re s\ge 5/2$ normalized
at $5/2$. If all other factors are known, the limit lies
[between 31 and 37](RESOLUTION224.png). The [new Lean proof](GasDisk.lean)
covers the negative side directly without a maximum modulus
argument. Its last theorem, `GasDisk.noUniformEstimator`,
even allows the observer to receive the entire function of
the query index.

Take any $p\ge37$, $u=p^{-5/2}$ and $v=p^{-s}$. Then
$p^5|u|^2=1$ and $p^5|v|^2\le1$. Put $D(y)=25(1+y^2)$.
In a field with the absolute-value laws stated in the file,
for **any** nonzero common multiplier $k$ the responses

$$ f=k\frac{D(u)-u}{D(v)-v},\qquad
   g=k\frac{D(u)+u}{D(v)+v} $$

share the admissible reading $(f+g)/2$. The lemma bounds the
error of either response relative to that reading by strictly
less than $10^{-5}$. The two inputs are $+1/25,-1/25$.
Every estimate misses at least one by more than .03. This
includes any deterministic strategy that selects sites after
seeing earlier replies. It permits coherent adversarial errors.
It does not supply two genuine automorphic states.

[FormalGen](verify_disk224.json) replayed all eleven lemmas
and inspected their axiom reports. The field argument
includes normalization, nonvanishing of the denominators and
the existence of a common transcript. The specialization
$|p^{-s}|=p^{-\Re s}$ and instantiation with the complex modulus
are on paper. The earlier proof of the sharp threshold and
the fixed positive reading through 31 is separate.

### What would the gate have bought?

[The gate](gas_preflight.py) receives a prime, cutoff, two real
parts and a statement about the rest of the product. It can
request one opposite-phase reading, or send the question to
reflection without calling the gas reader. The default assumes
neither an exact prefix nor the unit-root conjecture. After a gas
purchase, a guarantee requires a nonempty feasible set and use
of its midrange.
A reflection estimate carries its own validation obligations.

[The retrospective replay](preflight224.json) used the
previously stored midpoint fits. It fixed all routes and
fallback guesses before opening the two grading files.
The old labels were already known when the rule was written.
All ten endpoints lie between 109 and 163. **The precision
test alone sends every endpoint to reflection.** The
catches give no evidence that this rule ranks danger among
those endpoints. It also turns down all 111 gas fits
admitting both accurate and inaccurate weights.

| Stored emissions | Endpoints | Gas purchases | Only wrong gas fits | Accurate fallback there | Fallback accurate overall |
|---|---:|---:|---:|---:|---:|
| 100 on 218–224 | 1,000 | 0 | 74 | 62 | 896 |
| 33 on 224–226 | 330 | 0 | 36 | 27 | 302 |

On the 110 misleading endpoints the fallback recovered all
89 through 157 and missed all 21 at 163. Among 15 actual
edits accepted by the gas test, every edit missed the weight.
Keeping the original would have preserved **11 of 15**.
The archived midpoint reader had five other abstentions in
history and one on 224–226. There are no point estimates
for their 60 endpoints. No new query cost is assigned to
computing modular reflection. This replay cannot claim net
savings on a system that uses the gas samples for other tasks.

These are comparisons with stored numbers. Among the earlier
760 endpoints marked both eligible and valid under the old
rules, 693 fallback estimates met .03. No endpoint on the
new band passed both of those old flags. See the separate
[panel quality and wave tests](BAND224.md). As positive
controls the gate requests a measurement at all eleven primes
through 31 with known background, and at 31 with an exact
prefix through $10^7$ and unit omitted roots.

### What changes when the probe moves?

![One reading with and without a tail](SIGMA224.png)

The [sweep](sigma224.json) uses 34 real parts from 1.2 to 4.5
in steps of .1. A fixed normalizer at 2.5 and a moving
normalizer are different experiments. At 139 with both real
parts set to 1.7 the permissible error with known background
is 13.647 ppm. Keeping the old normalizer reduces it to
6.952 ppm. At 2.5 both permit only .2634 ppm.

With unit roots at omitted primes, the smallest cutoff passing
this **particular sufficient rule** for 139 is 85,985,153
on the matched grid at 1.7. Keeping 2.5 as the normalizer
moves it to 4,105,698,802 at 1.6. These are bounds evaluated
by integer arithmetic, not products expanded to billions
of factors. The elementary Hecke envelope raises the matched
cutoff to about $3.1\cdot10^{30}$. No fixed design passed it
by $10^{40}$. These costs illustrate the weakness of treating
the omitted factors independently at each site. The grid
does not establish a universal optimum.

### Derivation of the one-reading test

For normalizer $b$ and site $\sigma+i\pi/\log p$ put
$u=p^{-b},v=p^{-\sigma},w=u/(1+u^2),z=v/(1+v^2)$.
After removing the known scale the response is positive and
decreases with $x$ as $(1-wx)/(1+zx)$. For gap $2e=.06$
the minimum contrast is

$$ C=\frac{e(w+z)}{1+m(z-w)+(e^2-m^2)wz},\qquad
m=\operatorname{clip}\left(\frac{z-w}{2wz},-2+e,2-e\right). $$

The denominator is a concave quadratic maximized at this
center. Larger gaps contain a subinterval of length $2e$.
For every pair the ratio of the larger to the smaller response
increases with each scale by direct cross multiplication.
Hence the minimum contrast increases weakly too. Bracketing
both scales suffices. When $b=\sigma$, the familiar
$.06p^{-\sigma}$ is a leading approximation. The exact
threshold is $2ew/(1+e^2w^2)$.

For an upper bound $B$ on the magnitude of the omitted
logarithm, use the earlier [widening argument](RESOLUTION224.md).
Require $T+B\le C(1-B)$. This implies $B<1$ and a feasible
diameter at most .06 using the widened tolerance $(T+B)/(1-B)$.
For each side, take the local exponent $a$ equal to its real
part for unit roots or half a unit less under the elementary
Hecke bound. If either exponent is at most one the absolute
tail estimate is unavailable. With cutoff $P$, $X=\max(P,10000)$,
the contribution to $B$ is bounded by

$$\frac{2}{1-P^{-a}}\left(
\sum_{P<q\le X,\ q\ {\rm prime}}q^{-a}+
\frac{48}{210}\frac{(X-210)^{1-a}}{a-1}\right).$$

Each prime above $X$ lies in one of 48 reduced classes modulo
210. Integrating over the preceding interval of length 210
for each progression term gives this bound. The implementation
rounds each power upward in units of $10^{-25}$. Both the
rounded tail and the exact one are nonincreasing in the cutoff.
The binary searches check the adjacent cutoffs. The first
decision refers to the integer cutoff in the bound.

### Why sliding the real part alone could not work here

For any target from 109 through 163 and cutoff from that
target through 163, let $q$ be the first omitted prime. Then
$q\le167<2p$. Write $a=\min(b,\sigma)$, $U=p^{-a}$.
Even the symmetric pair gives $C\le .06 U$. If $C\ge T$,
then $U\ge1/6000$ so $a<2$ since $109^2>6000$.
Consequently $q^{-a}>U/4$. The term $2q^{-a}$ alone
in this allowance exceeds the entire signal. If $C<T$,
even the known-background test at this phase is inadequate.
This rules out the gate on this interval for every real
part in its domain, including those between grid points.
[Lean](FilterLaw.lean) checks the scalar implication after
this reduction. A bound larger than the signal does not
demonstrate that the actual omitted factors are that large.

The [shared log measurement](SHARED_LOG.md) keeps the frequency
of every omitted factor across all readings. That change of
measurement is what makes recovery possible in the next model.
See [replay](REPLAY224.md).

carrier: catalytic_tape
geometry: choose a measurement by bounding contrast and the missing factors
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh preflight224.py --check
hardware dependency: none
