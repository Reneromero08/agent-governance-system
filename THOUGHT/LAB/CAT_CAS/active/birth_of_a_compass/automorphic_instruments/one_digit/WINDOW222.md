# Can the observer choose its own cutoff without reading the hidden weights?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cutoff222.py archive --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Additional test before local scoring

The [original protocol](TRANSFER222.md) and [existence question](CUTOFF222.md)
remain fixed. The preceding blind choices, the 36 admissions, one
cell warning, the triggers and the 78 stress questions are known.
Independent wave comparison has started. I have seen no new
local scores, paired weight values or direct comparisons at the
time of writing this test. This study is conditional on a
supplied candidate location. Never use these predictions to
change a blind result.

The left end of the acceptable interval depends on hidden
weights. **The right end can be computed by the reader.**
If the maximum allowed width is .06, let $t$ be the last
cutoff satisfying that width, and $d$ the smaller residual
at the two displaced trials at distance .0001. Set
$e=\min(t,d)$. Both width and rival rejection permit equality.
This is the largest chance of also including the true pair,
which requires a strict inequality. A large choice helps
inclusion but can still miss the true values completely.

On 203 earlier trials the archived projection allowed this
rule to return a narrow interval 203 times, with both reference
pairs actually passing 91 times. The same joint test at
$5\times 10^{-6}$ passed 9 times. Choosing a single shared
cutoff by maximizing the number of historical joint passes
gives 31. Use the largest maximizing upper endpoint, exactly
$740883535207399037229949049721/561200591758390818215124258940518400$.

After all original disclosure decisions are committed, give
the local reader **only** the 11 transmitted weights, one
first-grid location and the known settings per packet. Rebuild
the three trial matrices and scores. Submit the cutoff,
interval and midpoint whenever the center passes strictly,
both rivals fail and the full projected width is at most .06.
Otherwise abstain. Compare the fixed cutoff, the one trained
constant and the per-packet choice on identical inputs. Seal
these outputs before local scoring. Audit all three scores
against the [registered function](gauge220.py). For each
choice report emissions, both references passing, midpoint
accuracy at .03 against both grid estimates at 41, and every
case of narrow width with an excluded reference. Charge all
abstentions zero. A retrospective paired-reference test must
agree with the per-packet joint score on every packet.

I predict every per-packet choice emits, at least one emitted
interval excludes a reference at 41, and the number of joint
passes increases strictly from the original constant to the
trained constant to the per-packet rule. I predict at least
one midpoint within tolerance despite a rejected pair. These
are separate outcomes. Selecting a permissible cutoff does
not validate the truncated model.

carrier: catalytic_tape
geometry: compare a common threshold and the last admissible threshold with the true inclusion cost
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh cutoff222.py archive --check
hardware dependency: none
