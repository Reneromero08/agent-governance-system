# When the correction budget refuses a fit

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh failures220.py policy --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [registered search](TRANSFER220.md) reached 32 emissions
after the queue. The first call to the inherited policy stopped
with `Fitted coefficient outside envelope`. No policy result
was written. No comparison wave, independent weight estimates
or direct integrals had been generated. The original packet
and fit records remain untouched.

The queue accepted packets 24 and 25 after large local defects
of about .414 and .205. Both violate the location and cell
checks on refitting. Some fitted coefficients through 157
exceed the correction envelope. Packets 2 and 20 also failed
the rounding check, by smaller margins. They stay failed.

For every row satisfying that envelope, run the original
budget and decision code unchanged. When a flagged fit violates
it, record the offending prime list, **no certified cutoff**
and a diagnostic copy of the same formulas with the same
constants. Keep its original roots, forecasts and selected
products in all comparisons. Apply the identical question and
intervention procedures to these emissions too. They earn zero
credit. Keep raw diagnostic outcomes distinct from valid
premises, successful assignments and full scores. There is
no fallback to the true band, no extra queue and no change of
threshold.

This is an exception-handling change after a real failure in
forecasting. The original pipeline could not complete the
policy stage without it. The [cell study](CELL220.md) remains
separate. I had seen the first small fault when proposing that
diagnostic, and discovered the two severe faults as the
original queue finished. Its predictions still include them.

carrier: catalytic_tape
geometry: separate numerical predictions from the premises needed to certify them
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh failures220.py policy --check
hardware dependency: none
