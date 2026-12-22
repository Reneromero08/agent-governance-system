# What survives a change of wiring?

FRAME: readout
OFF-FRAME: arbitrary current permutation with fixed calibration history
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_salvage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate calibration programs from failures of reuse
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads

Research-Gate: diagnostic theory and adversarial replay of compass-counterfactual/058

[Preregistered audit](SALVAGE_TEST.md) · [Original result](jacquard.md) · [Lean](Salvage.lean) · [Repair loop](salvage.py) · [Verifier](audit_salvage.py) · [Receipt](salvage_receipt.json)

**If the route can change arbitrarily, the past cannot guarantee even one more pointwise distinction than the current probes already transmit.** In 245 of 384 archived decisions we can preserve every measurement and reverse a predicted answer. This is a change of assumptions. The original guarantee for two recurring routes still holds.

## A falsifying experiment

On the first source tile in round four, receivers 0 and 3 received their pilot words from senders with operational addresses 7 and 3. Exchange those two senders on the current route. The pilot words match exactly. All earlier rounds stay fixed. The chosen mask gives opposite answers at the two receivers. A model using the entire log must make the same prediction for both possible worlds and be wrong in one.

The original library could make 16 independent binary choices on this prefix. Four distinct current pilot words support only four choices if any permutation can act. Within each word four different original labels must be recovered. The repair loop, given only the observed address names and an ordered counterexample service, generated two new queries. One marks addresses 4 through 7 and 12 through 15. The other marks 8 through 15. They happen to be two existing address bits. Replaying them on the current route restores all 16 choices. Deleting the first leaves addresses 7 and 3 ambiguous. Deleting the second leaves 0 and 8 ambiguous. The first image trace similarly restores 15 choices from four.

## Exact law

Fix the old history. During the current round the route maps receivers bijectively to senders. Each sender has an observed operational address. Its word is the string of bits it transmitted in this round. A library label records the answers to every downstream question that may be requested. In this audit the labels are exactly Jacquard's connected components before the original installation.

A label is predictable for every receiver in every consistent world if and only if equal transmitted words imply equal labels. Sufficiency follows by looking up the received word. For necessity exchange two differently labeled senders with the same word. This preserves every answer along the actual path, including the controller's future choices when conditioned on the same feedback. Randomized controllers can be compared with the same random tape. The guarantee concerns zero error. It gives no bound on average prediction accuracy under a prior.

Let M be the maximum number of distinct labels attached to one current pilot word. Restoring the whole library requires exactly

    k = ceil(log2 M)

additional binary broadcasts. Even on an adaptive branch, fewer than k broadcasts leave two labels with the same extended word by counting. The swap defeats all decoders on that branch. Conversely number the distinct labels in each pilot class starting at zero. Broadcast the k bits of the local index. Together with the pilot word these identify the label. All additional probes and the eventual installation must use the same current route. If only one specific binary command matters, M is at most two. Rehearsing that command itself always suffices.

FormalGen verified four Lean statements covering the involution, preservation of bijectivity, the exact forecast equivalence and equality of entire adaptive transcripts. The proof lock rejected a modified forecast statement. The counting argument and synthesis proof here are mathematical arguments outside Lean. The program binds the claims to explicit finite examples.

## Learning from rejected codes

The learner starts with all addresses coded zero. An examiner rejects a proposed code with a pair of addresses sharing a pilot word and a code but requiring different labels. It chooses the smallest larger address first and breaks ties by the smaller address. The learner increments the larger address. It gets no labels, pilot words, M or target program. Once accepted, it emits the bits of the learned integers.

Within one pilot class, order distinct labels by their first address. By induction over addresses, all earlier addresses have already received the index of their label. Smaller indices belonging to other labels cause rejections one by one. The first safe integer is exactly the label's index, including when the label has appeared before. Future conflicts change only later addresses. The result is identical to direct enumeration. This also explains why the ordering is substantive help. With a single pilot class and labels A, B, A, B, another legal rejection order gives codes 0, 1, 2, 3 instead of 0, 1, 0, 1. That costs two bits instead of one. The receipt contains the six rejections.

## Forensic replay

| Quantity | Source | Images |
| --- | ---: | ---: |
| Original installation prefixes | 192 | 192 |
| Chosen program loses pointwise guarantee | 124 | 121 |
| Whole library needs extra probes | 125 | 125 |
| Additional broadcasts for all libraries | 431 | 429 |
| Additional broadcasts for chosen programs alone | 124 | 121 |
| Offline examiner calls including acceptance | 108061 | 63796 |
| Deleted bits with explicit swapped worlds | 431 | 429 |

Across both panels the 860 extra broadcasts cost 220,160 site bits, against 62,720 if only the chosen programs need a forecast. These totals sum independent counterfactual repairs of the original prefixes. They are not a continuous retrained trajectory. Every code attained the analytic minimum. Every bit deletion had a constructive counterexample, with all remaining observations retained. The direct method requires no iterative counterexample calls.

Post hoc, 726 emitted masks disagree with every affine function of the observed local address. The other 134 are individual bits up to complement. This describes the chosen codes only. Another encoding could have different structure. The learner did not discover the verifier, ordering rule or update mechanism. All target labels came from the older compiler. No new holdout or competitive promotion is claimed.

The consequential decision is which future distinctions justify paying for a library before its use is known. A new experiment would need to show that this choice changes downstream action under a common acquisition budget.

## Replay

Preregistration a6de48fb0. From this directory run ../../../../../../.venv-linux/bin/python -B -W error audit_salvage.py check. The verifier checks both sealed histories, recomputes the prior partition twice, tests the physical decoder and swapped worlds, and reproduces the receipt byte for byte. The source packet remains unchanged. The live Lean compiler is required.
