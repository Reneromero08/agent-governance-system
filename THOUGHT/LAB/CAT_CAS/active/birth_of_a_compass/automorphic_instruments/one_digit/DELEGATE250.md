# Study 250. Four independent Compass checks

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh controls250.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations


I used the shared delegate skill's Complementary mode. Four independent
OpenCode Go sessions ran on `opencode-go/deepseek-v4.1-flash`. None was
reused. No nested helpers ran. The workers had the finite model,
threshold counts and different questions. They had no tools, live
archive or grades. The original model listing stalled before worker
creation. I ended that preflight and retried the same batch receipt.
All four resulting sessions passed the dispatcher's route and output
checks. [Hashes](delegate250.json) record the briefs and replies.

The frozen schedule and initial grading were built locally while the
workers were running. These were independent mathematical reviews,
not blind discovery of the numerical results by four models. I wrote
the reader, simulations, bounds and tests and checked the suggestions
against the archive. The [control script](controls250.py) and
[results](controls250.json) replay the checks below.

| Worker | Contribution | What survived verification |
|---|---|---|
| Skeptic | A common replacement flips a consecutive group of thresholds on one side of the original rank. Three replies suffice to refute an incompatible history. | A witness at thresholds 7, 2 and 3 fails under every stable law. Each pair fits. The transcript audit independently reached the same certificate bound. |
| Coverage | Price detection by the least number of patterns that intersect every permitted support. | For single-row drift on this archive the trust price is 186 times that number. Two arbitrary patterns cost 380,556. Two neighboring patterns cost 190,278. I kept identification of the shared rule separate. |
| Counterexample | A complete row and a complete column can conceal the remaining corner of a two-row, two-pattern example. | 6,324 replies fit a stable law. Reply 6,325 contradicted it. I adjusted the audit to prefer a direct pair at a single pattern when one exists. |
| Schedule | Test the nonempty even-parity patterns to cover every edge of the spare cube. | All 11,253 edges are covered. A disjoint packing of 1,023 proves optimality for trust. The joint task needs the additional witnesses and cost proved in [Bounds](BOUNDS250.md). |

The counterexample uses A acting like the empty setting at spare
patterns 1 and 3. Read every button on every row at 1 and every button
on row 256 at every pattern. Two possible instruments give identical
readings. At pattern 3, row 264 warns in the stable case and clears
in the alternative. Asking at the missing corner reveals the disagreement
with row 256. A correct guess about the trigger on one row does not
certify transfer to another.

The coverage argument applies only to observable departures and the
promised support family. Changes affecting a whole set of copies can
be observationally identical to a different stable rule. I did not use
additional worker bounds for other promises about the affected set.

~~~bash
bash ../compass_cpu.sh controls250.py --check
~~~

carrier: catalytic_tape
geometry: hitting sets, threshold intervals and missing observations
tape-native loop: replay the verified reference from the restored early tape
repro: bash ../compass_cpu.sh controls250.py --check
hardware dependency: none
