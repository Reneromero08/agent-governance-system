# Where changing the next experiment paid off

Research-Gate: diagnostic evidence for compass-primon-design/002. STOP_LOCAL_TUNING on pooled selection.

**E13 field identification · KBQA · 26 December 2026 UTC**

The useful step was following a promising reading. On 480 new signals,
the simple adaptive reader checked one field at a time. It spent **21,764
coefficient requests**. The common order with the same exclusion rules
and direct completion spent **35,938**. There were 430 cases with fewer
requests, 8 ties and 42 losses. The fixed priority with skips spent
36,566. Every method gave 192 correct field identifications and 288
correct mixture decisions.

The proposed group selector spent **18,726** requests. It missed the
registered threshold against the simpler adaptive reader on both
single-field panels and took longer on this service. The [gate result](../../../_research/gates/compass-primon-design/002.result.json)
closes this mechanism. The simple reader was a prespecified comparator.
Its observed performance is useful evidence for the Lab. It does not
inherit a pass from the stopped comparison.

[Plan](PLAN.md) · [Policy](policy.py) · [Priority conflict](screen.json) ·
[Per-panel results](summary.json) · [Full records](receipts.json.gz) ·
[Timing data](host.json.gz) · [Verification](source_audit.py)

## What the observer actually paid for

For every anonymous signal the reader had to identify its one supporting
field or prove that more than one was present. We used the existing
[Primon measurement contract](../../../CAT_CAS/active/birth_of_a_compass/knowability_engine/extreme/PLAN.md)
and [form counter](../../../CAT_CAS/active/birth_of_a_compass/knowability_engine/conductor/bank.py).
The server calculated requested values on demand. It never sent a field
name, mixture type, query recommendation or unrequested value.

Each row covers 96 cases. Entries count paid reads. The two native
columns run the original decision loop with its greedy and ascending
certificates. Fixed keeps a single priority and skips probes with no
remaining principal candidate. Cover adds direct completion. Live
recomputes the largest overlap with possible sole fields. Sequential
and pooled follow the same kind of positive lead.

| Signal | Native | Ascending | Fixed | Cover | Live | Sequential | Pooled | Pooled saving per case vs sequential |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single packet | 29,438 | 29,264 | 10,312 | 10,010 | 6,659 | 5,053 | 4,751 | 3.15 |
| Within one field | 31,854 | 32,053 | 9,383 | 9,057 | 6,695 | 5,720 | 5,482 | 2.48 |
| Half foreign | 53,573 | 40,817 | 6,416 | 6,416 | 5,088 | 3,881 | 2,860 | 10.64 |
| 2⁻³⁸⁴ foreign | 53,515 | 40,812 | 6,437 | 6,437 | 5,182 | 4,149 | 3,331 | 8.52 |
| Four fields | 53,472 | 40,800 | 4,018 | 4,018 | 3,305 | 2,961 | 2,302 | 6.86 |
| **Total** | **221,852** | **183,746** | **36,566** | **35,938** | **26,929** | **21,764** | **18,726** | **6.33** |

The decisive control is **Cover**. The reader keeps all the same hard
deductions, common ordering, early exits and direct completion but drops
the positive lead. This separates following a reply from the much larger
change between the native row scan and reusing evidence across the catalogue.
The sequential control saved 14,174 calls versus Cover, including a saving
in each panel. Recomputing coverage of C alone made 26,929 calls and used
substantial CPU. The identity of the surviving fields mattered more here
than simply repeating an expensive optimization.

The gate requires at least 384 saved requests **in each panel** against
the best whole alternative for that panel, also against Cover. Sequential
was the strongest alternative throughout. Group selection saved 302,
238, 1,021, 818 and 659 respectively. The first two fail the threshold.
Compared with Sequential, Pooled used fewer reads on 327 cases, the same
on 27 and more on 126. Changes ranged from 53 additional reads to 57
saved. Dropping the most favorable case in each panel gives mean savings
of 2.96, 2.23, 10.23, 8.01 and 6.38. This is an exact comparison on one
frozen sample, with no distribution-free claim.

## Why a positive result can guide an experiment without proving anything

The [original E13 reader](../../../CAT_CAS/active/birth_of_a_compass/knowability_engine/extreme/reader.py)
walks one field certificate after another. Here a single prime can work
for many fields. At a prime p, let P be the fields whose principal form
represents p and I the fields where p is inert. In E13's
[measurement model](../../../CAT_CAS/active/birth_of_a_compass/knowability_engine/extreme/LAW.md)
every mode from P forces 2, every mode from I forces zero, and all
possible components are bounded above by 2.

The new reader keeps three separate lists.

| List | Update after a reading v | What it can decide |
|---|---|---|
| Possible sole fields C | Drop P if v < 2. Drop I if v ≠ 0. | Empty means the source must be mixed. |
| Possible contributors S | Drop I if v = 2. | One survivor identifies the field. |
| Temporary shortlist | A positive reading suggests trying several of its principal fields together. A nonpositive reading weakens the lead. | Only the next measurement. |

Positive weights make the second update sound. No component can compensate
for another falling short of 2. One survivor in C is still compatible with
a mixture. It would be wrong to return that survivor without checking S.

A positive reading can come from a nonprincipal class. A contribution
can also be hidden by cancellation. Hence the third list is allowed to
be wrong and never enters the proof. To make an inexpensive joint test,
[the policy](policy.py) stores a bit set of prime addresses per field.
Adding these sets in binary across the shortlist gives the number of
listed fields represented at every address. Read the unused address with
the highest count, preferring smaller primes. A positive result narrows
the lead to the represented group. A nonpositive one removes that group.
A lone lead uses the original E13 row. An empty shortlist returns to the
common order.

The policy always has a way to finish under the E13 promise. Each
original certificate contains an inert witness for every foreign field.
A sole-field candidate that survives its completed row has 2 throughout,
so S has collapsed. A shortlisted field has only positive readings at its
already visited principal addresses. If its entire certificate has been
read, all foreign fields have been excluded from C. Either the shortlisted
field also failed, or all its answers were 2. In both cases the decision is
settled. No query is repeated. Correctness relies on the independent
hard tests even for signals outside the sampled source generator.

## The screen before opening

The [previous priority test](../REPORT.md) asks whether a priority list
that skips constant probes could make the same choices at every node.
Here the first address was **259,681**. A zero led to **232,801**.
A two led to **78,241**. To check whether one choice had simply become
constant, use each field's trivial character as a public control.
Its answer is 2 at a split prime and zero at an inert prime.

| First reply | Next pair 0,0 | 0,2 | 2,0 | 2,2 |
|---|---:|---:|---:|---:|
| 0 | 326 | 309 | 368 | 282 |
| 2 | 300 | 309 | 293 | 303 |

Columns give responses in the order 232,801 then 78,241. All eight cells
contain actual fields. Each possible reply leaves both questions informative.
One branch requires 232,801 first and the other requires 78,241 first.
The [sealed check](screen.json) records a witness field for every cell.
This is a two-level obstruction to reproducing these exact choices with
constant skips. It leaves room for another ordering, more powerful skip
rules or a different reader to match the bill. The decision about cost
comes from the held-out comparison.

Among the 480 blinded signals, the first reading was zero 426 times,
two four times and another value 50 times. The [accounting check](account.py)
verifies the actual second choice on both screened branches.

A post-trial check on those same receipts also finds a priority conflict
for Sequential. After 0 it chose 232,801, after 2 it chose 43,649.
Each of the eight corresponding public cells contains at least 266
fields. Cover chose 232,801 on both branches. This confirms that the
simpler control also uses genuine branching. The rare first peak alone
cannot explain the full difference across entire paths.

## What even the best schedule cannot do

This is a post-trial deduction following [Primon E16, section 6](../../../CAT_CAS/active/birth_of_a_compass/knowability_engine/menu/LAW.md#6-when-should-the-instrument-try-to-adapt).
E16 addresses a worst-case error guarantee on a finite complex menu. Our
question concerns the average cost of exact field decisions. The following
bound uses E13's full class-character promise, including the trivial
character. It does not require a new acquisition.

Give one field equal weight on all of its class characters. Orthogonality
makes the ordinary prime coefficient 2 exactly on its principal addresses
and zero elsewhere. Indeed, the sum of characters at a nonidentity class
is zero because multiplying by a character nontrivial there permutes the
sum and scales it by a factor different from one. Inert addresses give
zero independently. All queried primes are unramified here.

1. **Any adaptive reader.** Answer zero as long as at least two fields
   remain untouched by principal probes. Either field and their half
   mixture fit the identical transcript. Even the 38 largest principal
   sets have only 2,469 incidences in total. Among 2,490 fields at least
   21 therefore survive any 38 reads along this common reply. At least
   **39 queries in the worst case** are necessary. The argument includes
   repeated probes, which cannot increase coverage.
2. **Any panel prepaid before seeing a reply.** To identify the field,
   all 2,490 binary signatures must be distinct. With k sites at most one
   signature has zero ones and at most k have one. The number of ones is
   therefore at least 2 × 2,489 − k. Even the 77 largest sets supply at
   most 4,898 ones, below 4,901 required. Any such panel needs **at least
   78** sites. A priority list with early stopping can pay for fewer than
   the whole panel. This bound does not apply to its average bill.
3. **This common starting order.** The first 158 zeroes still admit
   magnitudes 14,351 and 15,287 and their half mixture. The next zero
   leaves 15,287 as the only untouched field. On this legal source,
   the implemented readers following the cover still need confirmation
   because S has never shrunk. They must make at least 160 requests.
   The blind sample also reached 160 for both positive-lead readers.

[Independent counting code](boundary.py) enumerates all principal
incidences again using integral norms. The 39 and 78 bounds are necessary,
with no assertion of sharpness. These specific uniform-character witnesses
use the wider E13 promise and are separate from the partial-series
differences used to generate the blind packets.

## Full costs and break-even

All times are seconds on this host for the same 480 packets. Setup includes
process startup and any policy-specific calibration. Ready time sums
the 480 transactions, including two-way communication and coefficient
calculation. Session includes startup, transactions and shutdown. CPU
combines reader and controller process times during that arm. Peak memory
is each reader's peak KiB. Read and reply bytes include the newline
delimiters. The wire total also includes framing and metadata.

| Policy | Setup | Ready | Session | CPU | Coefficient time | Peak KiB | Read bytes | Reply bytes | Wire bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 0.379 | 8.011 | 8.408 | 8.345 | 2.904 | 43,476 | 1,476,192 | 1,218,809 | 2,735,320 |
| Ascending | 0.152 | 5.329 | 5.496 | 5.695 | 1.241 | 57,684 | 1,102,482 | 961,911 | 2,104,639 |
| Fixed | 1.372 | 1.238 | 2.630 | 2.380 | 0.402 | 122,340 | 241,235 | 176,242 | 461,562 |
| Cover | 1.092 | 1.215 | 2.326 | 2.311 | 0.387 | 123,000 | 236,961 | 174,056 | 461,588 |
| Live | 1.413 | 13.770 | 15.205 | 14.931 | 0.352 | 121,748 | 175,171 | 132,541 | 356,947 |
| Sequential | 1.076 | 0.727 | 1.820 | 1.794 | 0.243 | 121,444 | 144,029 | 185,704 | 380,519 |
| Pooled | 1.600 | 0.856 | 2.475 | 2.091 | 0.220 | 120,552 | 122,314 | 200,838 | 375,996 |

Pooled saved 3,038 calls over Sequential, yet sent **more reply bytes**
and visited 3,525 distinct addresses across the sample versus 2,506.
The reader CPU inside transactions was 0.495 s versus 0.344 s. At an
additional equal serial cost t per call, the ready comparison changes sign
at (0.856202333 − 0.727034027) / 3,038, about **42.5 microseconds per
call**. With the observed session startup included, the crossover is
about **216 microseconds**. These are sensitivities to extra cost on this
run. No delay was injected. Price per byte or per distinct address,
batching, cache sharing or a different sensor can change that comparison.

The maximum address used was 262,121. All arms used exact reduced
fractions with denominators up to 385 bits. At 53 fractional bits,
all 96 tiny substitutions coincide with their pure source over every
one of the 21,100 permitted addresses. That is 2,025,600 verified
collisions. No amount of adaptive reordering can detect these substitutions
at that fixed precision.

**Common cost.** Regenerating the 658,724-byte E13 bank took 2.723 s.
The complete screen including that rebuild took 4.591 s of wall time,
4.629 s CPU and 166,224 KiB peak. The full-menu readers also build their
own masks at setup. These represent 712,614 principal incidences and
52,539,000 splitting signs. The three packed sets of masks occupy
19,454,403 bytes before object overhead. Deployment with the published
bank already available and no new study would not repeat the screen.
The gate conservatively charges the screen, draw, full arm and entire
common audit to each competitor. Their actual common costs occur once.

Across all arms the purchase log contains 545,521 requests and
6,876,571 wire bytes. The independent verifier reconstructed 459,001
distinct packet-address responses from integral vectors. It checked all
paid paths using fresh principal masks and 24,745,620 scalar splitting
signs at 9,938 addresses. The draw took 0.197 s and the audit took
23.096 s. The full opening, including the driver, checks, communication,
logging, scoring and compression, took 67.780 s wall, 57.444 s user and
3.966 s system CPU. Peak child RSS was 123,000 KiB. Add the prior 4.591 s
screen for 72.371 s of study execution. The separate replay including
a rebuilt screen took 72.632 s wall, 64.079 s user and 4.087 s system CPU,
with peak child RSS of 167,496 KiB. Reading the ledger and independently
checking the counting argument took another 0.524 and 1.133 s respectively.
The seven recorded data files total 608,889 bytes. Peak numbers are
per process. They do not measure combined simultaneous resident memory.
Program times exclude development, repository operations outside the
driver and reporting. These are single-run host observations in a fixed
arm order. No general runtime ordering is established.

## Reproduction and limits

The [plan](../../../_research/gates/compass-primon-design/002.plan.json)
was frozen at `d844d913d`. The [calibration](screen.py), worker, independent
service and [driver](run.py) were frozen at `0d7904263` before drawing
the hidden packets. The [opening](opening.json) lists source pins.
The [release](release.json) includes the now-public seed and checksums.
The judge supplied values in a separate process under the same operator.
No external custodian attested the draw. Uniform field samples with
replacement across cases are fresh constructions.
The frequency of such signals in nature is unknown.

From the Lab root on the recorded Python 3.14.4 and NumPy 2.3.5 environment,
run the read-only checks

```sh
python3 -B -W error QCAT_HOLO/compass_primon/field/run.py --check
python3 -B -W error QCAT_HOLO/compass_primon/field/account.py
python3 -B -W error QCAT_HOLO/compass_primon/field/boundary.py
```

The replay re-creates the entire order and answer record and recalculates
the paired results. Historical timings come from [the host record](host.json.gz).
In [the receipts](receipts.json.gz), a missing value means zero only for
a purchased address in that case. No measurement exists at an unrequested
address. Both files are gzip-compressed JSON.

For reuse with an existing exact E13 callback, from this directory
construct `policy.Reader("sequential")` once and call its `decide(ask)`
method for each independent signal. Supply an exact integer or fraction
from the same signal throughout one call. The reader trusts that contract.
Do not use the exact verdict on a rounded stream. This implementation is
confined to the KBQA folder. It changes no deployed reader. The gate
rules out local tuning of the pooled policy on these packets.
