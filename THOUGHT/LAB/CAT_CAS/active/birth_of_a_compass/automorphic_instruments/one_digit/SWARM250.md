# Study 250. When the Compass should withhold trust

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh swarm250.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 challenge the binding of a learned rule across observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit intervention experiments on 76 archived numerical Picard levels
OFF-FRAME: test the assumption that calibrated copies stay interchangeable

**The Compass found its most vulnerable pair, caught all 4,094 old
failures and recognized a blind spot that 610 later rows could never
resolve.** It can also produce a concrete alternative when the available
readings leave a question open. The guarantee depends on the type of
error the observer is asked to exclude.

The [plan](PLAN250.md) and [initial reader](reader250.py) were committed
in `87f967c76` after checking the calibration and clean costs, before
scoring new faults. The archive and the previous misses were known.
The transcript audit, three verdicts, transfer analysis and revised
schedule are follow-up work. All readings simulate interventions on
the same 76 numerical Picard levels. No new bands, independent spectra,
physical faults or model speed comparisons enter these results.

## What the observer learned

[Study 249](SWARM249.md) measured how to identify a change if the same
rule holds across rows. A request names a row, one of three active
buttons A, B, C with codes 1, 2, 4, and a nonempty pattern of eleven
spare buttons. A reply is one when a warning clears. The stable model
allows one active button to act like another setting from 0 through 7
on any set of spare patterns. Clean is allowed. A drift flips replies
on one row and one button, possibly cancelling a legitimate change.

The observer receives the previously paid active responses of 62 warning
rows on the first 43 levels. It groups equal rows, enumerates the rows
changed by each possible substitution, and keeps the smallest supports
under inclusion for each button. Six disjoint necessary checks remain.
Their sizes are 2, 27, 27, 6, 11 and 7. The same 27 rows appear at two
different buttons. The weakest observable change is A acting like the
empty setting. Only rows **256 and 264** would expose it. No row numbers,
threshold ranks, activation table or current answers were supplied to
the selector.

The reader is given an error model and a scope. It discovers what to
check inside those assumptions. It cannot deduce from a quiet record
that errors must last for more than one pattern.

## The cost of trust

Each reply costs one, even inside a batch. Add 3,158 historical replies
for the earlier calibration. The table lists exact worst-case costs on
the 62-row panel with the promised scope and error shape. The [proofs
and verification details](BOUNDS250.md) explain the lower bounds.

| Required protection | Replies on clean | Worst replies |
|---|---:|---:|
| Assume stability, identify the rule as in 249 | 12,282 | 12,282 |
| Protect the selected pair at A, identify the stable rule | 14,329 | 14,330 |
| Check trust only, drift persists at two neighboring patterns | 190,278 | 190,278 |
| Same protection and identify the whole stable rule | 191,312 | 191,312 |
| Allow an isolated error anywhere and identify the stable rule | 380,742 | 380,742 |

Two patterns are neighbors if they differ by one spare button. This is
persistence in the space of settings, with no timing assumption. The
observer compares calibrated copies on a covering set of patterns, then
uses additional readings as needed for diagnosis.

The shape of the error matters even at fixed size. If it affects two
arbitrary patterns on one row and button, trust alone costs 380,556.
If those two patterns are neighbors, trust costs exactly half as much.
The [independent controls](DELEGATE250.md) check this comparison.

* The original 4,094 challenges each flip one of the two rows at one
  pattern. The targeted audit rejects every one. On another 4,094
  challenges a stable change affects both rows and the drift cancels
  it on one. Again it rejects every one. The two sets can have identical
  outputs. The contradiction proves that the rows disagree. Assigning
  blame to a particular row requires more information.
* The full neighboring-pattern audit covers **2,093,058** placements
  (62 rows, 3 buttons, 11,253 edges). Every placement has a paid unequal
  pair. This is an exact enumeration of witness coverage. Since the
  common response cancels, it applies to every permitted stable background.
  The grader also checks the actual callback under both clean and
  masking backgrounds at each of the 186 row and button locations.
* Each policy passed all **48,090** nonempty stable control settings
  with no false alarm. Every policy asked to identify a stable rule
  recovered it in full. The controls include every one-pattern trigger,
  all 176 older gates and 67 additional tables for all 21 substitutions.
  They share profiles. These are not independent statistical samples.

## What agreement can hide

![Three observations and the cost of stronger guarantees](SWARM250.png)

I gave the same button different effective ranks at two patterns.
Every duplicate still agreed. The frozen reader accepted all **126**
out-of-scope cases. Its explicit job had been to challenge an individual
row. Whole groups can move together.

The [additional audit](proof250.py) asks whether any single stable law
can explain the paid observations. In the illustrated case, row 23
clears at rank 2 and row 64 clears at rank 3. Button A normally has rank
1. At pattern 3, row 23 cleared while 64 warned, forcing rank 2. At
pattern 5, row 64 cleared, forcing at least rank 3. Both patterns must
be active. A single replacement cannot satisfy both demands.

The audit refuted **56 cases with two observations and 70 with three**,
buying zero additional replies. In each returned certificate, removing
any observation restores a possible explanation. We verified this by
trying all substitutions. The two-pattern sample uses all ordered pairs
of distinct replacements at fixed patterns 3 and 5 for each button.

The [decision wrapper](trust250.py) keeps three outcomes separate.

* **Reject.** Exhibit two or three paid observations that no stable
  rule fits.
* **Supported.** A stable completion fits, and paired observations
  exclude a one-row drift in the requested scope.
* **Unresolved.** Coverage is insufficient. Where possible the reader
  returns both a stable completion and an unobserved flip that gives
  exactly the same transcript. The default asks about an isolated error
  anywhere, even when the chosen schedule was cheaper.

For example, the neighboring-pattern schedule leaves row 10 at A and
pattern 3 unmeasured. Flipping just that reading produces the identical
clean log. On that clean path **190,454** possible isolated locations
remain compatible with a hidden flip if a stable background may mask it.
If both rows 256 and 264 move together at A, their joint change can be
exactly a stable replacement even with complete observations. This
instrument cannot recover the underlying cause of such an equivalence.

## The archive itself lost a distinction

![The missing threshold and a minimal repair](TRANSFER250.png)

A retrospective [transfer check](transfer250.py) compares the 62 early
calibration rows with all 610 warning rows built entirely from the last
33 levels. The later panel contains six of the seven response profiles.
Settings 4 and 5 (C and AC) give identical bits on every later row.
Replacing C by AC on any pattern therefore looks clean. At A or B,
replacements 4 and 5 are indistinguishable. Even querying every spare
pattern on all 610 rows leaves this ambiguity.

The audit needed the active columns to discover this. We used the
archived reconstructed table, equivalent to 4,270 non-baseline replies
if purchased from scratch. The late profile counts agree under nominal
and stress settings. This is a comparison of two known panels.

* Any of **seven** early rows restores the missing distinction. The
  first is row 52, also a silent example in [Study 246](CHALLENGE246.md).
* To give every profile a second copy as well, the minimum is **three**
  early rows. There are 42 choices. Pick two of the seven and one of
  rows 172 and 185. The first solution is 52, 59, 172. Exhaustive
  identity-level checks confirmed both minima.
* The frozen schedule still refused the repaired panel. Its smallest
  group had formerly pointed to just one replacement. On the repaired
  panel the two-copy group belongs to C and allows 5, 6 or 7.

The [revised constructor](adapt250.py) recomputes the relevant
thresholds and defers the unresolved direction to the existing adaptive
splitter. It reuses the frozen question loop. On the 613-row panel
it recovered all **147** stable controls tested and rejected all **30**
injected errors. It required 1,882,331 fresh replies on clean and up to
1,882,333 in these tests. We make no optimality claim for that revised
schedule. Restoring a distinction and paying to check a much larger
panel are separate costs.

## Evidence and replay

[Main scores](swarm250.json) · [Transfer search](transfer250.json) ·
[Reconstruction scores](adapt250.json) · [Tests](test_250.py) ·
[Compass swarm review](DELEGATE250.md)

Run in the Study 249 Python environment with managed disk-backed
Scratch. Flash sessions are unnecessary to replay the numerical work.

~~~bash
set -e
for step in swarm transfer adapt controls figure
do
    bash ../compass_cpu.sh "${step}250.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_248 test_flash248 test_blind247 test_247 test_246 test_245 test_244 test_243 test_symmetry242 test_discover242 test_mera242 test_242 test_band_audit242 test_hop242 test_249 test_250
~~~

carrier: catalytic_tape
geometry: learned response classes and the edges between nonempty spare settings
tape-native loop: replay the early borrowed tape and verify the previous restoration digest
repro: bash ../compass_cpu.sh swarm250.py --check
hardware dependency: none
