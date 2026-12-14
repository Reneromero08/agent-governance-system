# What can a warning about the last prime actually guarantee?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh score_warning.py history --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**The warning caught 51 of 62 historical cases through 157
where a fit required a wrong last weight.** All 51 warnings
agreed with the numerical outcomes. Only 35 had both premises
verified and met the baseline eligibility requirements.

This is a retrospective check of the [warning rule](warning224.py)
on the same three bands as [the two-reading experiment](TWO_HEIGHTS.md).
We committed the rule and its [224–226 calls](t224_warnings.json) at
86aa40d6 before generating the new comparison triples. We computed
the table below after committing those calls. The new gas and
weight grades are still pending.

### What the observer knows

The midpoint method estimates a last weight and a guide to
the seven gas ratios using the same rounded input. It already
calculates inner and outer intervals for the proposed product.
The warning requires a passing witness in the inner calculation.
Every point of the larger interval must lie more than .06 from
the original estimate.

If two weights are both within .03 of a common reference they
can be at most .06 apart. So if the first estimate is accurate,
and the guide disks contain the actual readings, every passing
weight of a flagged product must miss the accuracy requirement.
[The transfer and displacement lemmas](Reachable.lean) give the
two ingredients. This logic cannot decide which premise failed
if the warning is wrong. It never needs the unknown weight to
raise an alert.

### What held up to disclosure on 218–224

| Recorded cases | Through 157 | At 163 |
|---|---:|---:|
| Emitted products | 900 | 100 |
| Gas feasible and only inaccurate weights fit | 62 | 12 |
| Warnings | 51 | 9 |
| Correct on the stored targets | 51 | 9 |
| Also met both premises | 39 | 0 |
| Also eligible | 35 | 0 |
| Missed cases | 11 | 3 |

Twelve of the 51 hits through 157 had at least one target
outside the assumed disks. Among the 44 cases meeting both
premises and baseline eligibility, 35 were detected and nine
went unflagged. On the ten submitted interventions the rule
flagged six of seven through 157 and three of three at 163.

**At 163 all nine warnings agreed with the answer, yet in all
nine cases the initial estimate itself missed its tolerance.**
A rule can be right on the observed records without the
reason given for trusting it being available. Cases on the
same state share inputs. These counts measure the saved
population. They give no universal precision guarantee.

### On 224–226, before opening the answers

Of 34 admissions, the midpoint method abstained on packet 29.
The later profile method supplied a wave for it. The warning
study uses only the original 33 emissions, as [specified](HEIGHT_TRANSFER224.md).

| Guide decision | Through 157 | At 163 |
|---|---:|---:|
| Feasible | 44 | 11 |
| Infeasible | 251 | 22 |
| Open | 2 | 0 |
| Warnings among feasible | 26 | 5 |

Four of the five submitted changes received a warning. These
are packet and prime pairs $(3,137),(4,131),(10,163),(24,127)$.
The change at $(30,109)$ received none. Silence is inconclusive.
The [registered comparison](TRANSFER224.md) retains the original
catalogue discrepancy and all fit faults.

### Replay

From this directory use the same single-job CPU launcher and
managed disk scratch as in [the prior replay](REPLAY222.md).
The [historical assessment](score_warning_history.json) and the
[new warning list](t224_warnings.json) replay separately.

~~~sh
bash ../compass_cpu.sh warning224.py --check
bash ../compass_cpu.sh score_warning.py history --check
~~~

After the main evaluation, run the three transfer calculations
listed in [the supplement](HEIGHT_TRANSFER224.md) in order.
The last step is `score_warning.py transfer` through the same
launcher. Use `--write` once for each new record, then
`--check` to replay. The scorer checks every frozen warning,
including silent cases and the separate 163 control.

carrier: catalytic_tape
geometry: distinguish warning accuracy from the validity of the premises needed to trust it
tape-native loop: borrow and restore the sealed guide and estimates, test interval separation and audit the outcomes
repro: bash ../compass_cpu.sh score_warning.py history --check
hardware dependency: none
