# Does an edge alarm mean the candidate needs a longer search?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B retry210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## What is known

The blind [210–212 search](t210_search.json) made 29 forecasts
and abstained on packets 3, 21 and 28 of 32, numbered from zero.
The downstream four-reading software from 208 expects no
abstentions. It stopped at the first missing fit before saving
any four-reading predictions. I have seen the search traces,
the counts and indications of uncertainty. No comparison grids,
independent wave triples or integral answers have been computed
for this panel. I have not inspected the hidden coefficients
or spectral parameters in the catalogue.

For each abstention at least one tested candidate passed the
rank and Hecke tests and stopped only because the local search
hit its endpoint. The [registered score](TRANSFER210.md) must
still count all three as failures. Keep the 29 original
outputs unchanged and label all extra predictions.

## Secondary prediction

Take the first candidate of the second sweep with only an edge
alarm, following search order. Recenter the same local search
at the returned endpoint. Keep the radius .010 and all three
alarm tests. Repeat while the sole alarm is an edge, up to eight
additional fits. Stop and reject on another alarm or a result
outside the original global interval from 8 to the ceiling.
Never consult a band floor, catalogue position or hidden value.
Do not try another candidate. Record the work.

Predict that all three yield interior solutions and that the
unchanged wave predictions then pass the first-three match,
the withheld fourth zero and the seven gas tests for these
three. Also score the old and corrected prime weights and the
new gas choice rule separately on these packets. The criterion
for the original adaptive prediction remains 29 or more wins
in 32 admissions and strictly more than the strongest fixed
site, with all three abstentions scored as misses for both.

The later computations may batch both groups. Preserve the
original matching problem without the extra forecasts and
repeat reciprocal matching with the additional predictions.
Use the same wave and gas references for both. Before opening
the withheld fifth reading, seal the four readings. Before any
comparisons, seal the two sets of forecasts and the site choices.

carrier: catalytic_tape
geometry: follow the endpoint of a local interval under the original alarms
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: python3 -B retry210.py --check
hardware dependency: none
