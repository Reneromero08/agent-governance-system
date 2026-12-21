# Outlook | Reaching a goal and needing a detour are different claims

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_outlook.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing delayed credit for self-generated string programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline tasks on real file names, no hardware claim

Research-Gate: diagnostic registered stop on every coverage margin

[Goal](GROWTH_TEST.md) · [Protocol](OUTLOOK_TEST.md) af4ba5561 ·
[Reader](outlook.py) and [replay](audit_outlook.py) 446f5ab43 ·
[Packet](outlook.holo) · [Receipts](outlook_stream.jsonl) ·
[Gate evidence](outlook_pairs.json) · [Result](../../../../_research/gates/compass-counterfactual/006.result.json)
· [Audit](outlook_limits.py) · [Lean](Outlook.lean) · [FormalGen](outlook_proof.py)

**Stop local tuning.** The Compass solved 189 of 192 fresh tasks after a
cold restart. Immediate similarity solved 190. One-step credit and
ordinary features each solved exactly the same 189 cases as live and
spent less. This test failed to demonstrate either a delayed-credit
advantage or a benefit from the inherited complex features.

## The missing distinction

[Prism](prism.md) contained an intermediate discovery with an immediate
loss. My new workload never taught that lesson. Of 194 expanded nodes in
training, 172 had a strictly better descendant in the tree of first
discoveries. In 92 the best result beat every direct child. Yet **all
172 winning paths started with an improvement**. The observations reward
looking farther along a promising path. They supply no positive example
of a winning path starting with a decline. Two held-out paths started
flat. None started with a decline.

The same issue affects the benchmark. I chose four extra successes per
64 as the useful margin before measuring. The strongest direct control
left room for zero, zero and two extra successes. These cases cannot
support the required improvement even with perfect predictions.

There is an asymmetric rule for generating a curriculum from experience.
A paid path certifies that its endpoint is reachable. To certify that
the path *must begin with a loss*, every affordable alternative starting
without a loss needs to be ruled out. For a two-step goal z from x,
first exclude a direct edge. Then for each successor y with similarity
to z at least as high as x's, exclude an edge from y to z. Together
with one observed two-step solution this is necessary and sufficient.
A single missing edge on that cut can defeat the conclusion in an
unrestricted graph.

I checked that rule after scoring. Treat every endpoint two steps away
in the recorded live training graphs as an alternate target. Exclude
self and observed direct edges. There were 1,053 such ordered pairs
counted within tasks. In 22 every recorded two-step path began with
strictly less similarity. Checking the available actions independently
revealed 16 direct solutions and six two-step bypasses. Zero forced
declines remained. This cost 820 post hoc editor evaluations. No such
answers were available to the learner. Character and adjacent-pair
overlaps were compared as exact fractions in this check. No inference
about longer routes or other targets follows.

## What ran

The inputs are actual file names from the frozen Compass tree at
c3f96122c. All editing happens in memory. I designed the target
conversions and access rules. I supplied ten anonymous primitives,
the similarity function, the eight input features, how to encode them
as phases, the backward credit operation, ridge regression, retrieval,
eviction and budget. No filenames were changed. Every chosen primitive
operates on the text passed through a borrowed buffer, with byte
restoration verified after each use.

The learner reopened the pinned [earlier pointer](../self_expanding_compass/pointer.holo).
Its EIGEN_BUDDY NativeEigenCore remained fixed. I used its 16 real
output coordinates with eight direct features and an intercept. The
learner changed the 25-coefficient readout by accumulating its own
observations. Its 16-entry memory stores chosen primitive sequences
and initial feature vectors. The nearest sequence is tried first,
charging every new state-action pair. Next the learner chooses which
unexpanded strings to extend. It generates the actual programs and
retains a program from each job. It cannot change the search loop,
the similarity metric or the learning rule.

The entire training stream comprised 192 jobs. In 117 the proposed
program hit before frontier expansion. On the 15 training failures
the reader still acquired 60 labels, including 39 strictly positive
ones. This closes the specific missing-data failure of [Lineage](lineage.md)
within the new interface. There is no label on an untried action.

## Causal credit

Fifteen training episodes extended the selected program. Four passed
the registered single-link intervention when the original entry was
masked, leaving the weights and remaining entries intact. No passing
child was itself extended by a later selected program. The longest
observed chain was one. There was no eligible two-link replay.

| Training jobs | Live calls | Masked calls | Stored outputs differing on 384 inputs |
|---|---:|---:|---:|
| 27 to 34 | 12 | 27 | 0 |
| 33 to 35 | 12 | 40, missed | 280 |
| 50 to 56 | 12 | 28 | 0 |
| 157 to 163 | 6 | 39 | 0 |

The only differing pair on this corpus was never retrieved later.
The other three changed search cost while agreeing on all 384
file names. Equality here is a corpus check, no claim about arbitrary
strings. These programs were compared offline after scoring.
All three held-out misses had short solutions, take the filename,
remove the extension, then change case. Each retrieved a program
involving the parent directory instead.

## Full score and bill

| Arm | Train hits | Python | Markdown | Lean | Training calls + replay | Held calls + replay |
|---|---:|---:|---:|---:|---:|---:|
| Live | 177 | 64 | 64 | 61 | 2202 + 540 | 2141 + 630 |
| Breadth first | 32 | 20 | 3 | 0 | 7166 + 64 | 7214 + 46 |
| Immediate similarity | 189 | 64 | 64 | 62 | 4908 + 564 | 5113 + 585 |
| Memory with immediate similarity | 186 | 62 | 64 | 56 | 1806 + 567 | 2009 + 596 |
| One-step credit | 186 | 64 | 64 | 61 | 1919 + 563 | 1960 + 614 |
| Raw features | 182 | 64 | 64 | 61 | 1878 + 551 | 1998 + 621 |
| Rotated credit | 190 | 64 | 60 | 54 | 1896 + 590 | 2177 + 658 |

Calls count actual operations. An unsolved job runs until the cap or
frontier exhaustion. Never treat a lower bill for a miss as a gain.
The live fit consumed 1,608 node embeddings in training and 1,600 in
evaluation, restoring 106,118 and 101,440 input bytes respectively.
The extra interventions cost 329 actions. Cold restart replay added
2,771 actions. The live arm including its interventions and packet
took 0.84 CPU seconds on one replay. Immediate took 0.33, one-step
0.72 and raw 0.19. Whole replay including fresh process and imports
used 13.74 seconds wall and peak RSS 344,792 KiB. No timing claim.
Earlier pointer training is a shared preexisting artifact outside the
marginal bill. The earlier reader is not itself evaluated on text.

## Verification

The 70,268-byte .holo includes the sufficient statistics to recompute
the readout, the memory, core pin, 192 update digests and a restoration
receipt. A fresh Python process reproduced all 192 held-out traces.
A modified coefficient statistic with a recomputed outer file hash
failed internal validation. SHA-256 of the sealed packet is
`f02a79c2411cf8d97da68affb46b1b5df9305064e3275d74d8b00f92bd1bdeda`.

FormalGen locked three statements. Lean verified that a finite maximum
retains an actual witness, dominates the supplied set, and bounds
reachable gain from below when the observations are sound. The score
is integer-valued in the theorem. This covers ordered finite scores
after rank encoding. The checker rejects the reversed inequality.
Neither the fitness of the model nor Python correctness follows from
that certificate. The Lab hook skipped automatic FormalGen for these
paths, so I ran the certifier explicitly.

Replay from this directory using the Lab Python environment.

    py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
    "$py" -B audit_outlook.py check
    "$py" -B outlook_proof.py
    python3 -B outlook_limits.py

OpenCode Go DeepSeek Flash stopped before launch because this automated
turn lacked attributable managed Scratch. I implemented and audited
the experiment locally. The next meaningful test needs cases where
the learner can verify that a tempting alternative actually fails,
with headroom for an external improvement. No text-search tuning on
these names.
