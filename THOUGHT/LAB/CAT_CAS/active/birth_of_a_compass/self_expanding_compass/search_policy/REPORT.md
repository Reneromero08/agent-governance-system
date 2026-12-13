# The Compass changed its own search order and weights

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries

**The first [controlled test](PROTOCOL.md) passed its two baseline comparisons.
Keep the checkpoint experimental.** A much simpler search did better.
This is preparation for [recursive boundary expansion](../RECURSIVE_BOUNDARY_EXPANSION.md).
No uninterrupted generation is credited here.

The [previous reader](../learned_coordinates/closure/REPORT.md) could
recover an entire family when given the response matrix. Here every
reader must buy views of that family. One hidden installation determines
which views are expensive. Prices can reverse on each device. The
question was whether the reader could learn from its own bills, change
how it searched and reproduce that change after a cold restart.

## What the reader changed

The old collector failed to finish 102 of 144 training episodes. A
complete stream triggered no edits. On failure, the [controller](acquire.py)
counted prices in its receipts, started from the inherited network's
own priorities and tested edits to their order. It had 80 mutations per
seed after its starting evaluation. The matched random search had the
same number of trials. Each proposal ran on the same 32 episodes within
a seed. No target order or hidden response matrix was used for fitting.

The [editor](editor.py) trained the same EIGEN_BUDDY core and scalar
readout on additional phase contexts. It chose which parameters to
update, how far to step or whether to stop. Every accepted step had to
preserve the exact inherited XOR outputs. Validation used 48 episodes
on 24 other development devices. The edited readers finished **33,
37, 32, 32 and 6**. Four of five beat both the collector's 17 and
the unchanged network's 6. The last fit illustrates a failure to
preserve the value of its own symbolic search, which had finished 36.

The winning [checkpoint](candidate.holo) came from seed 93001, step 5.
It changed 2,064 core and 32 readout parameters. It learned the price
table and a priority order over 16 possible combinations of expected
price and remaining dimension. The order gives priority to some larger
branches even while a smaller branch with the same predicted price is
available. The agenda, search operators, learning algorithm, phase inputs,
benchmarks and acceptance checks were supplied by the experimenter.

## What survived on 96 new devices

The checkpoint was sealed at `52802d09`. The cold process received
the packet, then only public tags, budget and replies to its requests.
The [traces and control commitments](trials.json) were locked at
`7bd9d47b` before computing the [scores](scores.json). Entries count
complete, correct families including correct absence. Each device
appears twice at regular prices, once at flat prices and twice at
shifted prices. These presentations share one underlying world.

| Method | Regular /192 | Flat /96 | Shifted /192 | Regular credits |
| --- | ---: | ---: | ---: | ---: |
| Inherited collector | 56 | 95 | 60 | 9,799 |
| Frozen weights on new agenda | 24 | 16 | 24 | 10,432 |
| Breadth first | 24 | 16 | 24 | 10,432 |
| Depth first | 83 | 96 | 87 | 9,220 |
| Depth first, cheap first within depth | **191** | **96** | **137** | 4,607 |
| Price first, deeper first within price | 190 | 95 | 131 | **4,484** |
| Random priority search | 128 | 76 | 90 | 8,579 |
| Only the price change | 24 | 16 | 24 | 10,432 |
| Only the order change | 51 | 91 | 25 | 10,102 |
| Symbolic search before fitting | 150 | 79 | 68 | 7,357 |
| Fixed parameter group | 150 | 79 | 68 | 7,357 |
| **Edited reader** | **150** | **79** | **68** | **7,357** |

The last five rows and random search use the selected seed. The
fixed update emitted the same policy. The symbolic order differed but
matched the totals. The adaptive editor evaluated more gradient options.
The experiment shows the ability to retain a learned strategy in the
weights. It gives no evidence of an advantage from choosing parameter
groups or from encoding this strategy in a neural network.

Paired by device on regular prices, the edited reader won, tied and
lost **57/39/0** against the collector and **67/29/0** against frozen
weights. Against the strongest simple rule it went **1/70/25**. The
reader correctly forecast all **6,376** regular charges after the pilot,
including denied requests evaluated by the auditor. It still ran out
of credits 42 times. The simple rule asked for 3,888 views versus
6,568 for the edited reader. Under a changed bank map only 3,484 of
4,700 forecasts were right. These are two different failure mechanisms.

## Verification and cost

The [scorer](score_policy.py) independently enumerated 5,185,440
nonempty subsets. It checked the legality, price and exact information
of each request, each accepted leaf and the release or abstention in
all 5,760 episodes. All 12 controls with no short program were correctly
resolved by the edited reader in every condition. The full-data
elimination reference solved 96/96 using privileged access. All 16,386
calibration shots restored the borrowed state. The old operating mode
reproduced all 216 previous records with the edited network.

FormalGen checked the [Lean proofs](Dispatch.lean) of slot coverage,
phase reversal, bounded spending and a conditional coverage lemma.
The proofs do not establish forecast accuracy, optimal ordering or
equivalence of the Python implementation. Those checks are empirical.
This experiment acquired no new kind of observation.

Across diagnostics, comparison arms and training on the triggered stream,
the recorded counters total 32,640 episode replays, 936,713 requests
and 1,851,826 simulated credits. These exclude the quiet control,
preliminary development probes, final evaluation, gradient computation,
proof and audit. They are unsuitable as an equal total compute claim.

Replay from this directory with the Lab Python environment, native
EIGEN_HOLO dependencies and Lean 4.35.0 on PATH. Run `python -B run.py check`.
The replay reproduces the learned weights, repeats proof checking and
cold deployment, compares all recorded digests and runs negative tests.

carrier: catalytic_tape
geometry: unresolved binary families and the order of their restrictions
tape-native loop: borrow, observe, search, restore and verify before release
repro: python -B run.py check
hardware dependency: none
