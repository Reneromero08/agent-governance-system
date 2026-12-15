# Study 257. Can the pilot warn of bias on three unseen directions?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bank257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

[Study 256](STUDY256.md) found that the two clean failures at 61 had
a log span above 1.2. Its 380 trial successes hid a legal adversarial
miss. We freeze this test before any new odd packets or even reference
weights are read. All 76 level identities are familiar. Targets are
73, 89 and 97 at $(8,3),(8,5),(9,4)$ and conjugates, relative to
the larger member above 5. No new band. Require .03 on each ordered
weight including the even-sector uncertainty.

## Instrument and price

Same radius 68, angular order 64 and 1,535 sites $t_j=j\pi/\log73$
for every target. Unknown constant log gain per packet. The original
odd calibration must reproduce the frozen disk. The pilot has real
part 4. Every fresh packet uses real part 4, 5 or 6. Raw log errors
before centering can move independently by $9.5\cdot10^{-6}/2^b$
for integer depth $b$. Pilot depth is zero. Widths are quoted on
the stored numerical source. Read the four lines $5,25,p/5,p$
from the [fixed-factor reduction](ATLAS256.md), extended through
128 for a guard region past 97. Kaiser 12, pseudoinverse cutoff
$10^{-10}$. Select depth by the absolute sum of the last response
row times the depth-zero noise divided by $2|\cos(64\arg\pi_p)|$.
Divide by powers of two until at most .018, reserving .012 for
bias and the other three lines. This is a forecast. The full
nonlinear error will be independently judged.

## Predictions

Let $V$ be the range of the pilot log amplitudes, $d_p$ the angular
cosine and $A_p=p^2/|d_p|$. Predict that $V>1.2$ marks exactly the
clean failures on real part 4, on each target separately. Use a
second, more cautious warning if $V^6 A_p>1.2^6 A_{73}$. The sixth
power is a heuristic for the first high-order products beyond the
fit. It has no a priori guarantee.

* Main single-prime policy buys real part 6 on the first warning,
  5 on the second alone and 4 otherwise. Compare with the raw span
  trigger alone, the previous estimated gap below 1/3 rule and
  all three constant settings at the same depth law.
* Main joint policy takes the highest requested setting across the
  three targets, reprices for that setting, buys one packet at
  maximum quoted depth and decodes all six values on that packet.
  Test joint variants of every control. Predict 76 guarantees
  on all three single policies and the joint policy. Predict a
  smaller precision bill than always taking real part six.
* Cost each policy separately. Depth zero means pilot reuse,
  positive depth costs a fresh 1,535 sites and $1535b$ extra bits.
  With prices on the shared schedule, two bits can request a setting
  or abstain. Fixed constant choices need no setting message.
  Also record the least successful depth bounds and hindsight
  choices per level. A clear miss needs a realized perturbation,
  an open bound or a refusal cannot count as success.

The observer prices a random pilot and four signed probes per level
in shuffled order. No level, orientation, disturbance class, truth,
clean tape or alternate setting is passed to the observer. Bind
prices before fresh acquisition. Bind the resulting ordered outputs
before running the independent even-sector grader. Recompute every
paid estimate, verify gain and restoration, reverse the pairs and
shift identities. Grade all pilot decisions by interval reachability
and all raw final errors using two enclosures plus replayable attacks.
Use the independent even inversion at both mixed products per prime.
Retain the original results if its numerical enclosures need
refinement. A fitted repair will be clearly separated.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh bank257.py --check
hardware dependency: none
