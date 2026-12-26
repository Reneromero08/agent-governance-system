# Follow-up analysis after the noisy calibration trial

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_calibration.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 certify an action through noisy alignment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-action readings on independently relabeled cubes

This is a constructed example. We inspected the 240 fresh cases first.
Case 191 (numbering from zero with diagnostics first) had the most
surviving maps at first nontrivial strict release in the action arm.
Use its message and local offer 0. Re-pose the receiver with the identity
map as the hidden truth so the local task is the star at corner zero.
This re-posing is outside the paired score. All conclusions from here
concern existence. No changes to the [protocol](PROTOCOL.md).

## Question

Can the *same* extra query settle the action in one possible outcome
and the two forecast probabilities in another, controlling for cost,
message, true map, prior observations and surviving dictionary count?
The one-error allowance applies in both cases. Count clean fits as well.

Search the subsets of 20 informative facts true at identity. Compare
equal-sized subsets differing in just one fact. Require the two changed
facts to have a common first symbol. Preserve the counts of clean and
one-error fits. Prefer equal splits on the unresolved output, then
shorter transcripts and larger families. Break remaining ties by subset
codes in the order of [the certificate count](certificates.py).
These preferences were chosen after finding candidate examples.
Recount all maps directly, including exact purchase values for every
remaining (corner, offered edge) pair under the original 20-draw law.

Check a second boundary using the original two repeated (10, 0)
replies from case 191 in isolation. Find an alternate chart that would
need two false replies to generate both and would require the opposite
strict action. State the assumption this violates.

## Next step

carrier: catalytic_tape
geometry: the family of incidence maps consistent with a bounded number of false replies
tape-native loop: borrow, disturb by pi shifts, extract, restore and verify the sampled words
repro: python3 -B run_calibration.py check
hardware dependency: none
