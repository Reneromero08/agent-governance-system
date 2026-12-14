# Can the Compass leave a whole interval unread?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh band_audit242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 safe acquisition and collision detection for a limited observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibration of the Compass on the saved candidates from 239 to 242
OFF-FRAME: screen possible parity conflicts on probe 7 under declared scalar bounds

**It left all eight gas records in [43,44) unread, conditional on an
error allowance for a cheap estimate.** The spectral positions were
already known. None of the three original, wider bands was disposable.
This is an exploratory replay of saved candidates, including the choice
of interval size and order. The registered [Study 242](SPATIAL242.md)
scores and the [default reader](compass_window.py) are unchanged.

![Which intervals needed gas records](BAND_AUDIT242.png)

## What counts as skipping a band?

The task here is to find every group of three for which some probe 7
message could leave two different assignments possible. Actually
receiving such a message is a separate event. We start with the 32
earlier records in 239 available and process the remaining 120
records in spectral order. Each numerical level gives two conjugates.
The 568,840 groups contain at least one of those 120 records. These
groups reuse the same 76 levels many times.

| Incoming spectral range | Warnings entirely inside | Warnings mixing earlier waves | Actual ties |
|---|---:|---:|---:|
| 37 to 42 | 0 | 2 | 0 |
| 42 to 45 | 0 | 4 | 2 |
| 45 to 51 | 2 | 28 | 14 |

The right endpoint is excluded. One actual tie joins spectral values
28.7722, 38.3407 and 44.4537. The measured prime contrasts are
1.9595, 1.9628 and 1.9522. The spectral span is 15.68 while the
contrast span is just 0.0106. **Checking each band in isolation
would miss 34 of 36 warnings.** The interval [43,44) had no warning
even across boundaries. That fact alone would only be hindsight.

## What information can arrive before the gas?

The [locator](scan239.py) fits normalized odd Fourier coefficients
and normally retains just a residual at each trial point. Two entries
of the same fit give the positive contrast above 5 via the
[identity from 230](PICARD230.md).

$$x=\sqrt{4-4g_{10,5}+g_{4,3}^2}.$$

The other lift has the opposite sign. We recomputed one fit at each
archived nine-decimal seed with its original kernel, rounded x to six
decimals and allowed ±0.01. No grid search, root refinement or gas
synthesis took place. This is a way of estimating a prime contrast.
It still uses the fitted wave. I chose the allowance for this replay.
Its validity on unseen levels is unproved.

The [replay](band_audit242.py) made the decisions before consulting
the independent cosine boxes or answer key. We knew aggregate outcomes
from the earlier studies. The furthest endpoint of any of the 76
cosine x boxes was 0.001261 from the rounded estimate, rounded up.
These boxes share the spectral seeds and rely on the
[239 assumptions](TRANSFER239.md). They do not establish completeness.

### How the skip works

Use the [measured interval rule](WINDOW242.md) with x half-width
$h=0.01415$ and $b=(Y+E)/c$. If the as-yet unmeasured clean x is
in $[a,d]$, the measured center can move another $h$. Its expanded
interval is therefore contained in

$$[a-(2h+b),\ d+(2h+b)].$$

A possible three-way tie requires a common point of all three
expanded intervals. When no such triple touches an arriving band,
we can defer every gas measurement in it. Keep those intervals in
the index for later arrivals. If an intersection remains, buy the
two x readings for the newest participating unmeasured record and
replace its interval with the tighter measured one. Repeat until
every remaining intersection has three measured records. The
existing reader then checks the packets and paired observations.
This policy spends no gas on a permanently untouched record over
the tested horizon. An additional arrival could always reopen it.

## Did it work?

The [ledger](band_audit242.json) tracks accesses by record. The
row service exposes only requested channels. The decoder receives
the same anonymous lists as before. We compared against the
[earlier replay](window242.json) and against complete access to
the saved records. All arms kept the same 84 candidates, 46 full
checks, 36 warnings, reply alternatives and 16 actual ties.
The 9.49 ppm stress repeated the warning set.

| Prior and grouping | New x records bought | New scalar reads | Intervals deferred on arrival | Entire intervals still untouched |
|---|---:|---:|---|---|
| Sign and range only, unit width | 120 | 1,280 | None | None |
| Locator ±0.01, original bands | 88 | 1,216 | None | None |
| Locator ±0.01, unit width | 84 | 1,208 | 39, 40, 43 | 43 |
| Independent cosine boxes, unit width | 76 | 1,192 | 39, 40, 43 | 43 |

Numbers in the last two columns are left endpoints. The cosine
control needed 78 x records under stress. The locator counts stayed
the same. Against the existing reader with all x records, that is
30% fewer x records and **5.625% fewer scalar reads** for those 120
rows. Charges exclude the 32 cached records, the cost of fitting
waves and all post hoc grading. No wall-clock saving is inferred.

**Try to break the skip.** The [tests](test_band_audit242.py)
deny all access to the eight [43,44) records and rerun both cases.
Separately, for each of the 86,456 triples touching that interval,
take the largest left endpoint minus the smallest right endpoint,
using only paid x measurements and the remaining estimates. The
minimum was positive, 0.0001263 nominal and 0.001086 under stress.
Those are separation margins under the chosen assumptions.

Shifting unit boundaries by half a unit, using two-unit batches or
using the original three batches left the same eight records unread
in the nominal replay. Presenting the entire incoming set at once
cost two of those eight records under the same newest-first policy.
The schedule influences which measurements get bought. Applying
the clean neighboring-gap rule alone would predict 36 warnings,
but four of the IDs are false alarms and four true warnings are lost.

## What would let us skip the spectral search itself?

One sufficient certificate for an interval is a verified lower bound
on the residual of every normalized candidate throughout it, above
all truncation, sampling and arithmetic errors. That would exclude
levels of the specified type. A different certificate could bound
both the possible contrasts and how many distinct records can
contribute near each contrast. A bound of two on simultaneous
coverage, including older records wherever an incoming record is
possible, would suffice for this particular warning. Skipping a
search for all future uses would require a stronger statement.

The saved lists contain numerical candidates and pointwise residuals.
Neither covers the spaces between samples. The next test can stay
within the old range by withholding the four [43,44) positions and
trying to cover that continuum using the folded equations. The
current replay uses those positions.

### Reproduce from this directory

Use the [242 environment](SPATIAL242.md) with managed disk Scratch.

~~~bash
bash ../compass_cpu.sh band_audit242.py --check
bash ../compass_cpu.sh -m unittest -q test_band_audit242 test_window test_242
bash ../compass_cpu.sh figure_band242.py --check
~~~

carrier: catalytic_tape
geometry: intersection of coarse and measured contrast intervals across spectral ranges
tape-native loop: replay on saved positions and compare identifiers and per-channel charges
repro: bash ../compass_cpu.sh band_audit242.py --check
hardware dependency: none
