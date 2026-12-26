# When to pay for a second view

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels

## Question

Can a reader facing two possible memory tables decide to buy advice
before seeing either the advice or the future public panel? Does the
overlap between two available questions carry value beyond knowing
each one's quality separately?

We fix the experiment here before fitting or scoring. The motivating
two-world example and the three finite constructions below are known
during design. The new test streams are reserved for evaluation.

## Order of play

Use the synthetic 28-purchase history from
[the preceding test](../steering_inquiry/two_futures.py), varying its
eight even rows without replacement. Check that the only missing
monotone label is word 8 and exactly these rows can expose it in
three steps, by matching all three replies. Each current panel offers
a sign for each candidate at every site. Each paid reply is a fresh
fair bit. All three replies are integrated exactly.

The first reader sees its current candidate partitions, the number k
of sites it will have on the middle panel, and the error count in 32
earlier known pilot bits. It decides whether to ask, fixes one site for
declining, and nominates two sites to choose between if it asks.
Repeating the same site is allowed. The sender already knows the
candidate correspondence and the nominated partitions. It sees the
k middle columns early and recommends the better first site, with
ties going to the first. It sees no future replies or final panel.
There is one binary reply, subject to noise. After the first purchase
the middle panel becomes public. The reader then takes the most even
available split of survivors at each step. All final panels allow any
two survivors to be separated. Pilot bits, agreement on partitions,
and the three ordinary observations are common setup. Only the
additional message incurs a fee. We are measuring marginal value.

## Data and split

Reuse the public projections of the preceding **records** bank
(3000–3383) for the estimates and **fresh** bank (3400–3783) for
comparison gates. Both archives were examined for other questions.
Measure a new bank of 192 streams (4000–4191, seed 5800000000,
stride 10000) on the same 96 templates. Each stream yields 32
consecutive triples. Use independent deterministic permutations of
candidate names, site order and signs. Use the first 4 and all 16
first sites, k in 1, 2, 4, 8, 16, and all 16 final sites. Keep every
case. Ignore archived hidden signs. Use the same current panel and
future for every policy. Expose only first panels and pilot counts
to the order writer. Seal the orders before computing test outcomes.

Each stream has four lines with independent bit error probabilities
0, 1/4, 1/2 and 1, with a common pilot history per line across tasks.
The half-error line returns an independent bit. Keep the rate labels
hidden from the policy. Correct inversion when more than half the
pilots disagree, and use the smaller count divided by 32 as estimated
residual error. Average test payoffs over the true channel exactly.

## Policies and decision criterion

For every k, pool the training success counts out of eight by smaller
first group size. Pool the absolute difference of paired success
counts by the sizes of the two smaller groups and their intersection,
identifying complements, exchange and row renamings. For a tie in
size between complementary halves, use the smallest equivalent
intersection. Also fit the same table ignoring intersection. Round
the two kinds of mean to the nearest 1/4096 of a count, halves up.
Use zero for an unseen difference or unseen mean. A duplicated
partition has zero difference by construction.

If the estimated means are x and y, the estimated absolute difference
is d and residual error is p, estimate the pair by
(x + y + (1 − 2p)d)/2. Take the best single and best pair independently,
breaking ties in local order. Ask only for a strict expected gain above
the fee. An ablation repeats the whole calculation without intersection.
Always, never and both comparison gates use the full policy's same
pair and singleton. Fit one gate by the two menu widths and pilot
error band (0, 1–10 or 11–16 residual errors). Fit another adding
the best available balance, measured as the largest smaller group.
For each gate ask if mean realized gross gain on its development cell
exceeds the fee. Decline on unseen cells. Use neither test feedback
nor the true channel to select an action.

Primary fee 1/32 of one repair. Weight every condition equally and
compare mean repair probability minus fees against always and never.
Require positive lower endpoints for both paired 95% percentile
intervals. Separately test a stronger claim by requiring the same
against both gates and the ablation. Use 10,000 resamples of whole
test streams with replacement, NumPy seed 5900000000. Treat these
as descriptive paired intervals for this generator and fixed fits.
Report all three other fees 1/256, 1/64 and 1/16 as sensitivity tests.
Report false purchases on the independent line and performance with
all 16 middle sites even if the pooled comparison passes.

## Exact controls

Recheck the original incompatible pair and the constant-message
case. Construct three known families of six middle boards with
first partitions 15, 51, 85 on eight rows. Use one middle column
per board. Take masks [23,43,60,90,102,105], [30,45,54,57,86,89]
and [53,29,27,60,90,102]. Recover the masks in measured panels up
to relabeling and polarity. Compare identical individual score
histograms with different joint outcomes. Compute best results
allowing one, two or three distinct first actions. Test whether
pairwise agreement on optimal actions implies global agreement.
These selected examples are existence proofs only.

## Next step

Verify the choices against explicit reply trees and exact
integer payoffs. Separate constructed information limits from
the learned decision on fresh simulated observations.

carrier: catalytic_tape
geometry: intersections of available partitions and joint repair outcomes
tape-native loop: borrow, measure, restore, plan, ask if worthwhile, verify
repro: python3 -B run_consult.py check
hardware dependency: none
