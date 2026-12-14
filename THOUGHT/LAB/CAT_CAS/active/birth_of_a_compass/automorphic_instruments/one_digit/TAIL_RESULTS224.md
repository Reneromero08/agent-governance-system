# When two cutoffs agree on the same wrong weight

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh packet224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**Can agreement between two product lengths reveal the correct
prime weight?** Neon suggested comparing 139 with 157 and
allowing for missing Euler factors. The [supplement](TAIL224.md)
fixed how to make the comparison after the observations were
acquired and before the new grades were opened. It uses all
seven readings on both numerical meshes. It does not simulate
the cost of a blind purchase.

The unknown stays at 139 in both models. Extend the product by
including the fitted factors at 149, 151 and 157. A passing
value has relative error strictly below 10 ppm everywhere.
Accuracy means within .03 of every numerical comparison at 139.
The cutoffs share the earlier estimates, target state and
readings. They have many ways to agree on the same error.

### On the packet that suggested the test

The [original example](TWO_HEIGHTS.png), packet 27 on 218–220,
had passing answers only outside the accurate range. The longer
product has no fit with 139 alone free. That would have sounded
the alarm. Selecting that one example would overstate the method.

On [224–226](tail_transfer.json), 33 midpoint reconstructions
were available from 34 admissions. At prime 139, 27 of 33
had no short fit. Among the six with short fits, five excluded
the accurate interval. Of those, only one lost all common
answers at 157. The four missed alarms were packets 0, 4, 6
and 28. For packet 6 the longer model admitted an accurate
answer while retaining misleading ones. Packet 33 shows the
reverse effect. An accurate weight fit at 139 but lost at
157, while the two models still shared inaccurate answers.

### Can the observer notice a bad fit?

Here an alarm means a feasible short model followed by either
an empty long model or two disjoint feasible sets. Overlap
means there is at least one weight that passes both products.
The pooled comparison uses all eight target primes from 109
through 151 against the common cutoff 157. It excludes 157 and
163 from this comparison only.

| Sample | Short fits excluding accuracy | Empty at 157 | Disjoint | Wrong answer survives | Other short fits with alarms |
|---|---:|---:|---:|---:|---:|
| [History](tail_history.json), 139 | 19 | 5 | 6 | 8 | 1 of 8 |
| [New band](tail_transfer.json), 139 | 5 | 0 | 1 | 4 | 0 of 1 |
| History, pooled | 52 | 10 | 14 | 28 | 6 of 52 |
| New band, pooled | 23 | 8 | 5 | 10 | 5 of 12 |

The pooled prediction of a missed alarm passed. Starting
afresh with the longer product alone restored the possibility
of accuracy in 19 of 52 historical and 6 of 23 new cases.
Intersecting with the old set cannot restore anything it has
already excluded.

### Replacing the earlier coefficients

Across all **ten** endpoints per emission, 218–224 contributed
1,000 tests on 100 emitted states. There were 834 empty sets,
74 with only inaccurate answers and 92 with both kinds. On
224–226 the respective counts were 275, 36 and 19. No set
admitted only accurate answers. Products on the same state
share data. These counts are descriptive, with no assumption of
independent statistical trials or certification of the reference
states. Five past states and one new state did not emit.

I replaced every earlier fitted weight with numerical reference
values. One version uses the first catalogue grid through 47
and the longer modular solve after it. The other uses the
second grid and its sine projection. **All 74 historical and
36 new failures that excluded accuracy retained that property
in both controls.** Fitted prefix errors were unnecessary for
these failures on the supplied inputs. The measurements and
truncations still have shared sources of error. This result
alone cannot assign the entire effect to the infinite tail.

The [integer interval calculation](tail224.py) and an
[independent 75-digit interval calculation](audit_tail224.py)
agree on the classifications. The latter builds the full
product and divides out the target factor. The former skips the
target before constructing the inequalities. Both check witnesses
for the same weight at both cutoffs. See [history](audit_tail_history.json)
and [transfer](audit_tail_transfer.json).

### Does a conservative tail budget help?

The [resolution calculation](RESOLUTION224.md) separates the
effect of one coefficient from a conservative allowance for
omitted factors. At 139, the entire range of the coefficient can
change the product by at most 35.13 ppm. The conditional
independent disk allowance is about 269.88 ppm at cutoff 139
and 227.87 ppm at 157. The elementary Hecke bound is looser
still. Across the new band **all 330** short tests admitted the
entire design interval under the conditional widened rule. In
history 980 of 1,000 did, including all 166 initially feasible
tests. Independent disks lose the correlations needed for
identification. A wide upper bound provides no measurement
of the actual tail.

### The earlier blind warning

[Before disclosure](HEIGHT_TRANSFER224.md) the observer used
its own estimated guide and uncertainty bounds. Across 297
products through 157, [26 of 27 forced errors](score_warning_transfer.json)
triggered a warning with zero observed false positives. Yet the
guide radius condition failed on **all 297**. None of those
warnings qualifies under both premises. The preregistered
prediction of one sound, eligible warning failed. At 163 there
were five hits and four misses. The [five submitted repairs](two_heights_transfer.json)
all passed the gas test and missed the last weight. This does
not imply that all possible repairs on other states behave so.

Given the independent accuracy intervals after disclosure, the
fixed pair of heights 50 and 100 exposes 23 of the 36 failures,
against 14 for heights 5 and 100. The five imaginary sites
cover all 36. The [exhaustive comparison](height_menu_transfer.json)
finds that 1, 20, 50 and 100 suffice, with no smaller covering
set on this panel. The previously necessary site 5 was
dispensable here. These are comparisons against the stored
meshes, subject to the [reference faults](BAND224.md).


### A concrete shared answer

![Packet 4, two products and one wrong coefficient](CUTOFF224.png)

On packet 4 the fitted weight at 139 is about −1.765423 and
the three numerical references lie near −1.765422. The fitted
value misses the seven-site gas test at both cutoffs with
worst errors about 13.227 and 13.002 ppm. The same wrong
weight **−1.07** passes with worst errors below 9.798 and
9.662 ppm. The [interval calculation](packet224.json) also
checked two reference prefixes. For both products, all three
prefixes and six numerical meshes, the weight −1.07 passes
and the reading at imaginary part 20 alone excludes the
entire union of the .03 reference neighborhoods. The smallest
certified lower bound on that error exceeds 12.76 ppm.

The four supplemental meshes were [integration checks](BAND224.md).
[Reclassifying the panel](sensitivity224.json) with their
ratios changed no short or long decision. The stored [witness](packet224.py)
was selected after disclosure. This specific packet passed
the individual quality tests on the original meshes.

The next [preflight calculation](PREFLIGHT224.md) asks which
questions can be resolved before buying a reading. A different
[measurement design](SHARED_LOG.md) retains the same omitted
coefficients across sites. See the [replay](REPLAY224.md).

carrier: catalytic_tape
geometry: measure agreement across cutoffs for the same missing coefficient
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh packet224.py --check
hardware dependency: none
