# What did a twelfth term contribute on 224–226?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**Adding the inferred term at 37 changed eight wave verdicts.**
The [sealed comparison](TRANSFER224.md) used eleven measured
weights through 31 at millionth resolution. Every list identified
34 of 34 admissions from the first three roots at .03. Every
held-out fourth root passed .001 on both direct meshes. Only
the two richer lists also passed all seven normalized gas ratios
at strict 10 ppm for every admission. The lists have the same
measurement budget. Their reconstructions use different amounts
of the structure inferred from those measurements.

**No full pass can be claimed on this band.** One admission
failed the catalogue coverage requirement. Separately, 27
reference pairs fail the gas consistency test. Keep three
different scores in view.

| Recipe for the final wave | Nodes | Nodes and gas | With individual quality checks | With catalogue gate |
|---|---:|---:|---:|---:|
| Eleven transmitted weights | 34 | 26 | 6 | 0 |
| Eleven fitted weights | 34 | 26 | 6 | 0 |
| Fitted eleven and inferred 37 | 34 | 34 | 6 | 0 |
| Fitted through 47 | 34 | 34 | 6 | 0 |

The [four list audit](t224_wave_score.json) keeps all 34 in
every denominator. The nodes column requires reciprocal matching, a
resolved count and agreement on the fourth zero. Individual
quality also requires the reference checks, a clean fit, round
trip of the eleven transmitted cells and accuracy within .03
through 157. Only packets 4, 5, 10, 22, 25 and 31 cleared these
checks. They also passed the corrected guide test at .25 ppm.
The reference checks have their own thresholds. No individual
credit repairs a panel failure.

### What changed when 37 entered

Within the three fitted lists the location and fit are
identical by construction. The eleven-only lists missed the
gas threshold on packets 3, 9, 12, 14, 17, 24, 26 and 29.
The largest gas error went from 16.906 ppm on the fitted
eleven to .222 ppm with 37. The largest fourth-root discrepancy
fell from .000487 to .00000118. The fitted through-47 list
gave .222 ppm and .00000117. This is an improvement in final
wave synthesis under the selected fit. Earlier parts of the
observer still have access to the full model.

The [search](t224_results.json) went from 17 matches in the
first pass to 29 with the queue and 33 with either continuation.
Only packet 29 needed the [profile search](t224_primary.json).
Its fitted location was within .000124 of the first estimate.
It located the state under the two-reference criterion where
the fixed sweep missed it. The profile cost 233,848,566
products versus 90,523,215 for the fixed sweep. The comparison
is one triggered case and yields no catalogue-valid location
credit. All four lists retained every correct assignment.

Across the final 34 estimates, the largest observed absolute
error through 157 was .01786 or less. At 163, 29 of the 34
estimates missed .03. These accuracies are against numerical
reconstructions. Three packets broke the original input rounding
requirement. The fourth-root result and coefficient accuracy
do not remove those faults.

### The comparison instrument has its own limits

The original [two matrix grids](t224_survey.json) admitted 34
and 33 candidates. The unpaired candidate on the first grid
has index 6 there. Its location is 3.53 search windows from
the nearest proposal on the second grid. A [transferred location,
alternate seed and denser grid](t224_pencil.json) each restored
that case without losing another. Those are after-the-fact
diagnostics. The [scalar rechecks](t224_phase.json) do not
alter admissions either. The union of four phases covers only
the same 33 matched matrix candidates. There are no set-equality
or spectral completeness claims.

The two direct integrations differ in more than sampling.
They use different precision, orders, upper limits, radial
cutoffs and zero search steps. Their largest gas discrepancy
was .2508943 ppm. The .1 ppm quality limit was exceeded for
reference indices 8 through 34. For 18 admissions the largest
change was at imaginary part 20 and for 16 at 50. The largest
change across all four zeros was about .000000102.


I [replayed both integrations](window224.py) uncached in reverse
order. Every original result matched the journal. In each GP
process I then recomputed the ratios after changing only the
final integration panel. Moving its upper limit from 42 to 46
on the first mesh reproduces the original worst discrepancy.
When both limits are 46, the largest discrepancy falls below
$1.9\times10^{-11}$ ppm. At a common limit of 50 it stays
below $3.4\times10^{-9}$ ppm. All 27 flags disappear under
either diagnostic. [The complete check](t224_window_test.json)
isolates a dominant numerical effect on these inputs. It
cannot bound a common bias in either coefficient list.

I kept both original scores. Switching to each of the two
matched limits, or to 50 versus 54 on the finer mesh, leaves
[all 330 short classifications](sensitivity224.json), all
264 longer comparisons and every gas verdict for the four
wave lists unchanged. The additional checks use the same
integrands and common early panels. They are sensitivity
tests after disclosure.

### The grid can disagree on a hidden cell

The previous rounding checker stopped on the assumption
that a disagreement always referred to a transmitted value.
The two catalogue grids also disagreed on 37 for packet 9.
I [separated the inventories](digits224.py) and took their
union. The [two additional solves](t224_digits.json) at
160 and 192 bits agree with each other and with the fitted
cell in all six disputed positions.

| Packet | Prime | First grid | Second grid | Both further solves | Sent |
|---:|---:|---:|---:|---:|:---:|
| 1 | 17 | 129268 | 129267 | 129268 | Yes |
| 8 | 11 | 289204 | 289204 | 289205 | Yes |
| 9 | 7 | 1196784 | 1196783 | 1196783 | Yes |
| 9 | 23 | 194650 | 194651 | 194651 | Yes |
| 9 | 37 | −1469415 | −1469414 | −1469414 | No |
| 24 | 13 | −1874524 | −1874523 | −1874523 | Yes |

Values are integer millionths. Packet 8 is a useful warning
because agreement between both original grids failed to catch
a disputed rounding. Packets 8, 9 and 24 keep the input faults.

### What did two shared readings buy?

The [shared policies](t224_shared_score.json) both spent 46
readings over 23 packets and earned credit on 11 of the 13
eligible questions among 86. The strict gain prediction failed.
The proposed policy finished two eligible packets and the
control finished three. In hindsight, the maximum credits for
the four eligible packets were 7, 4, 1 and 1. Packet 4 needed
two sites to settle all seven questions even though each one
could be settled with a single carefully chosen site. The
other three packets needed one each. These hindsight choices
assume the answers are available.

When charged [separately](t224_stress.json), the proposed
policy earned 12 credits and the control earned 8 for 115
readings each. Seven questions had invalid uncertainty
premises. The [original radii](t224_original.json) left only
two questions and no eligible comparisons. The [cross-check](t224_cross.json)
and [pooled calculation](t224_pooled.json) retain the
unsettled cases. [FormalGen](t224_confirmation.json) replayed
5,634 scalar comparisons in the inherited confirmation step.

### What the same targets tell us

* [Local inference](LOCAL224.md) explains how freeing the
  weight at 43 helped identify 41 even when 43 itself
  remained unconstrained.
* [Two cutoffs](TAIL_RESULTS224.md) test the same target
  under different product lengths. The [gate](PREFLIGHT224.md)
  separates a sufficient precision budget from a fit.
* [A common grid](SHARED_LOG.md) replaces independent
  allowances for the unknown factors with a coherent
  frequency calculation. Its numerical test uses simulated
  products, separate from these direct wave readings.

See the [full replay](REPLAY224.md) for commands.

carrier: catalytic_tape
geometry: compare four frozen wave recipes and audit numerical agreement
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh grade224.py --check
hardware dependency: none
