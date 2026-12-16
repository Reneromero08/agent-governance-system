# Study 272. Choose the instrument before reading the wave

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only

Enter entropy as the boundary. For fixed signs, measure what can be lost to interference, gain and independent log errors. Can we derive a useful three-reading instrument without a single wave row or a learned dictionary?

## What is frozen

Use the same unknown real normalized coefficients, signs of $W_{31}$ and $W_{32}$, and log-magnitude convention as [Study 271](STUDY271.md). Use the same angular order and real part at all three sites. Subtract each extra log from the reference at imaginary time zero. Allow one common unknown gain and ±0.012 independently per log. Use exact mathematical sites. Charge three readings and the largest imaginary time. No new bands.

[The designer](design272.py) runs in isolated Python without site packages. It takes no files, arguments containing data, or standard input. An audit hook rejects file opens after standard imports. Its [output](design272.json) is frozen in this commit before the evaluation code or any archive access for this study. The investigators know the earlier work. The archive has already been studied. The test is independence of the design algorithm from wave data on a familiar task.

* Enumerate positive multiples of four through 64 and integer real parts 4 through 14. Each extra time makes the other low mode return to phase one. Use every positive return through 8907.93. Derive each orientation from an exact Gaussian power. The sign prediction is positive precisely when the oriented log difference is positive. A zero is a refusal.
* Use a hypothetical growth envelope $|W_{ab}|\le\sqrt{(a^2+b^2)/5}$ normalized at the first mode, with no minimum amplitude built in. This is a design class. No assertion that every wave belongs. Account for all directions through first coordinate 23 and bound the infinite rest by an integral. The objective is to minimize the larger of two sufficient coefficient thresholds at fixed noise. Do this by minimizing each separately for each common order and real part. Use the smallest multiple on a tie, then smaller order and real part. Do not fit a threshold to accuracy.
* The fixed choice is **order 40, real part 9, multiples 406 and 239**. Read the opposite sign at norm 10 and the same sign at norm 13. The predicted sufficient amplitude for both is strictly above 0.486 within the envelope. Validate the design independently using ball arithmetic. Construct a noise obstruction with opposite coefficients.

## Test before any adjustment

Score all 76 existing odd Picard levels, including the 4 earlier calibration levels. Also report 4 through 75 separately for comparison with Study 271. Reconstruct the finite series on the same radius-23 directions as the Study 271 order-8 calculation. Verify as many as possible of windows 4 through 11 against the existing infinite-wave enclosures and tails, without assuming the design envelope. Count joint exact-sign hits without added errors, guarantees with error, forced failures and unresolved cases. Never drop a row for a small coefficient or a failure of the design envelope. A single shared reference error applies to both contrasts.

Compare against the [later returns of Study 271](returns271.py), the first returns with the new angular and real settings, the new times with the old order and real part, and one-coordinate substitutions for order and real part. Include the fixed 271 times at the new settings. Give each control its own arithmetically correct orientation. Compare the full declared 176 order and real-part choices at fixed new times as a retrospective diagnostic if useful. All changes to the design after this commit are exploratory. A lower worst-case design threshold need not give more correct answers in the archive.

Carrier: catalytic_tape
Geometry: phase differences for two arithmetic directions
Tape-native loop: borrow log words, subtract the reference, read both signs and invert the subtraction
Repro: bash ../compass_cpu.sh verify272.py --check
Hardware dependency: none
