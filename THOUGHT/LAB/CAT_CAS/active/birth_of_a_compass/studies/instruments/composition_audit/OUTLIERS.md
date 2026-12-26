# Reuse earlier equations and isolate one unreliable peer

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B outliers.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset

This is a separate calibration of the [five replies](drift.json) at
`9128dc98`. The primary supplies a tied choice between 0 and 32 modulo
64. The common peer discrepancy stays in [-15,15]. Keep each installed
peer's own operands unknown, wiring arbitrary and stable during the trial.

## Archive reuse

Permit the known training displacements from [the previous design](DRIFT.md).
Search each of the 24 existing 64-command trays by actual single, double and
triple replies. Scan pivots from -15 to 15. At shift -t, a single hit j
satisfies a triple hit exactly when the target is 0 or 32. Distinguish
them with a double. Use only the measured pivot and orientation. Reverse
the interpretation of the two top tests as needed. The lower tests should
be invariant to this reversal. Use seeds 2281000+j for registration.
Fill any remaining positions with the smallest unused positive b for
1+b supported on the same primes, as in the earlier run. Use distinct
equations. Compare actual new installations to the lower bound from
missing residues. Count the calibration effort.

## One bad peer

Seek a simultaneous collision for the whole installed bank even though
only one peer's discrepancy differs by one unit. Every other peer
should have discrepancy zero. Check all pulse words by conjugacy and
the actual reply routine. Then strengthen the model to allow **one**
arbitrary peer exception. Try two copies per pivot. At a single pivot
exchange which world has one corrupt peer. Ask whether two copies
could ever guarantee a correct answer.

Install three independently calibrated peers per pivot and use two
reports. A disagreement requires the third. After that the entire
one-fault allowance is accounted for and each subsequent pivot needs
only one. Measure the worst return bits. No claim of optimal binary
depth for this corrected procedure.

Run all 62 hidden cases. Check all 93 possible one-bit inversions
and the undamaged case against a separate direct residue evaluator.
Run physical trials for the clean case and an actual +32 change on
each of the first two queried copies at each depth. Use fresh operands
and permutations at seeds 2282000 and 2282001. A faulty peer never gets
two replies. Record communication, pulses, weaker direct decisions,
and examples of failures and collisions. The main criterion is correct
reconstruction of the missing bit for every admissible case. These
controls concern differential faults. A shift common to the entire
bank can still exceed the range of the method.

carrier: catalytic_tape
geometry: joint command cycles and a shifted addition law
tape-native loop: borrow, disturb, extract, restore, calibrate, compose, compare, replay
repro: python3 -B outliers.py --check
hardware dependency: none
