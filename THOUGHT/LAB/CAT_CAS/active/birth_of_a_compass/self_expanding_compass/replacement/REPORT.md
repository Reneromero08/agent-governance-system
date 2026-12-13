# Where the learned acquisition rule breaks

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, repeat discovery after outside transfer at fixed resources
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh synthetic decks and affine devices with frozen native programs

**The replacement passed both primary tests.** The final active
learner again solved 128 of 128 unfamiliar installations at the
hardest training scale. Its immediate predecessor again solved 16.
In the separate 64-wire task the shared measurement rule found 64
working instruments on 64 fresh devices with two restrictions.

## All 222 failures arose at the first question

Every regular device has two reliable binary questions that together
suffice. A new distractor almost perfectly partitions answers within
each context. It scores well for separating many conflicting pairs.
It can also split copies of the **same** answer into both branches.
Once that happens, four possible answers spread over two branches
can require at least three distinct answers on one branch. The
remaining bit can separate at most two. The [diagnostic](language.py)
checked the number of distinct answers at each actual failed root.

| Replacements | Final | Previous | Starting | Random | Exact | Gain over previous in points, paired 95% interval |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 128 | 16 | 0 | 2 | 128 | 87.5 [81.3, 93.0] |
| 1 | 100 | 11 | 0 | 0 | 128 | 69.5 [61.7, 77.3] |
| 2 | 91 | 9 | 0 | 3 | 128 | 64.1 [56.3, 71.9] |
| 4 | 51 | 0 | 0 | 0 | 128 | 39.8 [31.3, 48.4] |
| 6 | 48 | 7 | 0 | 2 | 128 | 32.0 [24.2, 39.8] |

Each row has 128 new independent devices, conditional on the same
lineage. At every level the reset learner and direct conflict count
tied the final policy. Withholding the four-frame products solved
none. **Zero replacements** was the highest consecutive level to
clear the descriptive 90% cutoff. Even one misleading alternative
broke that reliability level. All 48 controls passed.

Every greedy arm had one tree, 15 addresses, a maximum of 45 scored
branches and two units of measurement budget. The final learner
scored 20,639 branch candidates and the backtracking feasibility
reference examined 28,337. Across 418 successful deployments the
final learner made 20,064 measurements on 2,568,192 rows, used
41,091,072 reversible tap operations and passed 40,128 follow-up
inputs. Failed searches are included in the branch counts.

## Could a better search have fixed it?

After the primary run I [enumerated](language.json) the full set of
108 policies on these same 640 devices. The retained rule tied for
the best single program with 418 successes. Even choosing a different
program with perfect hindsight for every device could reach just 483.
Thus **157 devices defeat every permitted program** under the original
tie order. Trying more of the same programs cannot remove this limit.

As a retrospective diagnostic I widened the three integer coefficients
from −1 through 1 to −2 through 2. I kept all four price exponents.
The best fixed rule in this 500-program language solved 579 cases,
and per-device hindsight reached 597. Using the [original notation](../learning_to_inquire/REPORT.md),
the best programs replaced B − C by B − 2C and divided by price or
price squared. That change penalizes splitting copies with the same
answer. These are exploratory scores after inspecting the test set.
No coefficients were fitted back into the reader. The stronger target
would be for the reader to infer a better criterion on its own
development data and pass a new challenge.

## Fresh 64-wire replication

On regular devices the compact family succeeded on 64 unrestricted,
64 with two pins, 47 with four and zero with all coordinates disabled.
Local stopping, all single taps and random legal masks each solved
zero at two pins. The independent feasibility check agreed on every
case. All eight easy and eight impossible controls behaved correctly.
At two pins the learned procedure used 112,955 elimination and
substitution steps and selected 1,999 taps across the 64 instruments.
All restrictions and controls together used 40,052 transmissions
and 4,625,360 reversible tap operations. The price ceiling remained
one parity and one message bit. The paired bootstrap for the primary
gain is degenerate because all 64 pairs were wins. This finite result
does not establish perfect performance on other devices.

## Reproduction

[Protocol and pilot](PROTOCOL.md) `1bd3872c`, [frozen implementation](repeat.py)
`4bff0cc0`, [trees and families](fresh.holo) `6aaac2ef`, [restricted
answers](answers.holo) `7be0fb21`. The two sealed packets use 1,857,433
and 108,925 bytes. [Cold deployment](deployments.json) and [scoring](scores.json)
reuse both original FormalGen and Lean certificates, independent
spectra, exhaustive feasibility, per-row truth and tape checks.
Run `python -B run.py check` for the full repeat. Run
`python -B language.py check` for the separate post hoc enumeration.

carrier: catalytic_tape
geometry: choice of the first partition with a one-bit continuation
tape-native loop: borrow, measure, undo and verify the meter on every path
repro: python -B run.py check
hardware dependency: none
