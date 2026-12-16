# Study 274. Which side of the switch changed?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify274.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish spatial drift from a detector fault with one arbitrary reading
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived odd Picard fits and prior windows only
OFF-FRAME: calibrated log channels and synthetic interventions on the same measurements

The [two-height test](STUDY273.md) rejected a single wave with a working instrument. A gain change between heights can produce the same drift. Enter entropy as the boundary. We must know which changes are invisible when the instrument itself can fail.

## Freeze before computing any archive score

Use the same two spatial operators P and Q at z = 1/7 + i/11 and heights 7, 8, with the same normalization, sine series and input assumptions as Study 273. No new levels or bands. The old equal sum of 4 and 5 is a known example. All results are internal tests.

* Swap the outputs P+Q and P-Q between the two detector ports, downstream of coherent mixing and upstream of their gains. At one height a contrast has form s C + b + e, s = +1 or -1. An arbitrary common gain per pair cancels. Differential log gain b can be arbitrary and different at the two heights. It must stay fixed within each height across switch settings and repetitions. Each regular log has error at most 0.012 independently. **Additionally replace at most one log anywhere by an arbitrary value**, under either explanation. Allow even an arbitrary contrast substitution. The model does not grant protection against an upstream fault, a change with switch position or a second substitution. Exhibit a defeat outside the model.
* Supply the switch action and an integer linear search space. Derive the two drift contrasts by nuisance cancellation without data. Compare the four-setting schedule with no substitution, fixed repetition and an adaptive repeat of the most disputed setting. Use exact interval arithmetic over every possible single deletion. Require a zero false alarm guarantee on the stated model. Keep separate flags for rejection of a constant wave contrast and rejection of constant detector bias. Return unresolved when neither is excluded. A flag does not count components or identify a hardware cause.
* Report the cost per panel of two heights, not just the number of output flags. A pair of log magnitudes is one contrast. The same coherent outputs may be reused. Price reacquisition separately. Prove the worst-case repetition budgets within this contrast model, including the cost of a bad final reading. Audit the strict equality boundary.
* For every one of the 76 fitted series evaluate all actual spatial branches. Score all 2,850 unordered equal sums in the stored normalization, with no pair exclusions. Unit weight on Q is primary. Report a second, separately charged setting 2Q on all pairs to test the reciprocal alias. No optimization over heights, pair weights or amplifier settings. Keep the two settings separate, report the union and include all costs.
* For each pair compare its two-wave record with the single lower-ID member plus offsets chosen to make every forward observation identical. Also test a real mixture with compensating offsets hiding the drift, and clean single waves. Grade the finite spatial expansions as computed and charge finite numerical differences. Compare a conservative window test against the prior infinite-wave enclosures for IDs 4 through 11. Use the published Study 273 control for IDs 4 and 5 as a cross-check.
* Derive all-error bounds before looking at coverage. Challenge the implementation with substitution in every slot, including exact ties, sub-threshold changes, large values of either sign, and a targeted attack on a naive strategy. Results on selected adversaries do not stand in for the proof.

Carrier: catalytic_tape
Geometry: symmetric and antisymmetric responses to swapping the two output channels
Tape-native loop: borrow the two port readings, form a difference, restore, check exact equality
Repro: bash ../compass_cpu.sh verify274.py --check
Hardware dependency: none
