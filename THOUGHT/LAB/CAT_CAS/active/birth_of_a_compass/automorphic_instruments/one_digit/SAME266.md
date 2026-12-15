# Study 266. Force the adaptive reader to use the full list.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh same266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Omission proof](limit266.json) / [Adversaries](omit266.json)

## Can one transcript force every visit?

The baseline forces 91, and the shifted middle wave for
7513 defeats that last omission on a different transcript.
Choose a new public middle wave m in the same box. Preserve
the earlier 3 pi / 256 half-difference d for omission 7513
by requiring absolute m no larger than 1 minus absolute d.
Require at least 5/8 of that pair's maximum projected
quadratic benefit. This interpolates the earlier 61.995012
and 62.050160, leaving a small predicted margin over
62.025793. No clean measurements or actual roots in the
search. Count all attempted fits and keep the control.

Start with 5/8 of the earlier maximizing shift. Compare
a center which changes the maximum tangent reading as little
as possible. For each other omission optimize two waves
separately in the box about this same tape, intercept free,
with normalized absolute tangent discrepancy .999991 and
round to 1e-12. Use index 96 for 14, 160 for 36 and 3
otherwise, in units of pi / 256. Keep the fixed opposite
pair about m for 7513. Score using the projected first and
second terms, without direct logs or zeros.

Allow at most 16 further center trials. For failures or near
misses below 62.03 millionths, collect a local affine model
of projected separation versus m. Use the two linear programs'
marginals for the first term and freeze the mixed contribution
at its current value. Minimize maximum tangent reading change
subject to the benefit, the box and these cuts. Allow a common
nonnegative cut penalty with coefficient 1000 in millionths.
Such linearizations are search suggestions only. Stop after
any trial reaches 62.0268 on every prediction, or on a repeat
or solver failure. Test both starting centers regardless.
Keep the highest minimum prediction, ties to first.

Seal all 92 opposing pairs for the winning center, then
compute one real signed integer tape by rounding its log with
unit added log gain. Use that same tape on all omissions.
Check every retained reading and enclose all roots by the
independent method. Predict improvement of the weakest
projected margin over the simple shift and all 92 forced.
An unsuccessful search cannot prove adaptive savings.
Success establishes optimal visit count on this dictionary
for worst-case diameter, leaving all other dictionaries and
point accuracy open. No new data or bands.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh same266.py --check
hardware dependency: none
