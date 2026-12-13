# The Compass learned which part of a panel to hide

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only

The [predeclared core test](PROTOCOL.md) passed. A newly trained
EIGEN_BUDDY core found a way to ask the old diagnostic a more
informative question. After a cold restart, the Compass recovered all
607 minimal stable programs on 96 unfamiliar presentations. It separated
**1,528 of the 1,528 held-out pairs distinguishable with programs of at most
eight buttons**. The previous policy separated 888. An existing exact
algebra routine reached the same ceiling at slightly lower sensor cost.

## The failure that started the run

The old diagnostic compresses the calibration into summary features.
A button counts as removable when leaving it out preserves the rank
of the responses. Such a button participates in some stable program.
When several programs exist, their union can lose the information
about which buttons work together.

The [controller](learn.py) grouped earlier surveys by every feature
of the [previous switch](../diagnosis/diagnostic.py) plus the exact
removable-button mask. It tried each previous proposed button sequence
against other surveys in the same group. For example, zero-based buttons
`[4, 5, 8]` on archived rows 49 and 197 returned XOR responses **0 and 39**.
The same compressed state would have to predict both stable and unstable.

Two groups of six panels in total produced 14 directed counterexamples.
These are dependent comparisons. Repeating an identical survey four times
did not start training. After restoration, all 14 disagreements were
resolved. On those six original panels the recovered families answered all
3,066 nonempty subset membership tests correctly.
[Conflict replay](revisit.json) is a repair check on historical data.
The transfer test below uses separate devices.

## Which part was learned

The controller formed smaller views of historical response matrices and
picked the lowest dimension where one support failed to represent the
family. This produced 32 two-relation practice cases. Feedback came from
XOR stability and independence of the supports the agent found. No
held-out outcomes, wiring labels, desired lengths or target pattern
entered training.

We provided a language of 65,536 binary masks on 16 slots, the ability
to rotate a mask and reapply a diagnostic on selected rows, and a
recursive controller. We knew the prior two-button example. The search
space and the repeated-query mechanism reflect that prior knowledge.
We did not provide a paired-removal routine or choose a mask for the
network.

The [native actor](native.py) uses a 16-dimensional NativeEigenCore,
four attention heads and signed phase codes of equal amplitude. It
samples 24 programs per update, then fits the best five for 28 updates.
Only the deterministic sign of a neural checkpoint can be deployed.
All five seeds improved over initialization. The selected checkpoint
came from seed 82101 at update four. It emitted decimal 65534, or
`1111111111111110` in binary.

**The learned operation hides one slot at a time.** Rotating the mask
lets every button take a turn being hidden. The Compass asks which
buttons are still removable on each smaller view. It keeps a single
remaining cancellation, revisits unresolved groups and reuses identical
supports. The same operation learned on two-relation problems ran to
depth two on the three-relation panels and depth three on four-relation
panels. Recursion was supplied by the controller.

| Search | Seeds reaching the top observed practice score |
| --- | ---: |
| Native actor with feedback | 5/5 |
| Native actor with shuffled feedback | 2/5 |
| Uniform search, 672 samples per seed | 1/5 |
| Phase erased from the trained actor | 0/5 |

These are small controls. In the shuffled arm, updates receive shuffled
rewards and checkpoint selection still uses true practice performance.
Random search sometimes found the same operation. The result establishes
that a native actor learned an effective rule within this language.
It establishes neither unique neural efficiency nor mathematical novelty.
[All runs and checkpoint trajectories](discovery.json) are retained.

## What was proved

[The Lean file](Aperture.lean) binds the emitted mask to all 16 rotations.
For an abstract family of stable subsets it proves that a completed
recursive search returns exactly its inclusion-minimal members. Every
member contains a returned member, so filtering by **any** length limit
preserves existence. The previous [omission theorem](../diagnosis/Omission.lean)
explains how the rank probe supplies the union.

The proof assumes correct support queries, proper restrictions and a
completed search. The [independent census](census.py) traversed all
2,348,424 nonempty subsets across all 120 presentations after the
proposals were committed. It reconstructed the queried subfamilies
directly and checked the traces, rank costs, stopping points and outputs.
This is a finite check of the Python implementation.

[FormalGen](chain.json) linked `Aperture.exact_family` and
`Aperture.feasible` through seven exact measured fields. The evidence
seals bind the actual weights, theorem, frozen programs, banks and scores.
The two empirical mappings are marked assumed. Lean checks the theorem
and exact arithmetic. Replay supplies the observations. The proof and
admission code were written for the emitted program after training,
before constructing transfer panels. Another unproved program fails
admission. The system has no automatic theorem writer.

## What survived restart

The [packet](aperture.holo) includes the conflict witness, learned
weights, training trajectory through selection, runtime pins and proof
commitments. A fresh Python process receives the packet and public
response matrices. It blocks reads of the original Compass data and
training script, reproduces the neural output, rechecks the certificates
and executes the diagnostic. The warm and cold result hashes match on
all 120 presentations. The worker also handled independently shuffled
buttons and a new invertible basis for each presentation.

| Core cases | Presentations | Minimal programs | Previous | One round | Random views | Restored | Exact algebra | Eight-button ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legal member of a pair | 24 | 72 | 48 | 336 | 96 | 336 | 336 | 336 |
| Overlength member | 24 | 72 | 0 | 0 | 0 | 0 | 0 | 0 |
| Three relations | 24 | 157 | 368 | 368 | 556 | 584 | 584 | 584 |
| Four relations | 24 | 306 | 472 | 472 | 608 | 608 | 608 | 608 |
| Total | 96 | 607 | 888 | 1,176 | 1,260 | 1,528 | 1,528 | 1,528 |

The first two rows share 24 base devices. There are 72 base devices
overall, with 28 tied, distinct pairs per presentation. The reader made
both correct width decisions on all 24 matched devices. Against the
previous policy it won on 42 presentations, tied on 54 and lost on zero.
Against matched random views it won on 19 and tied on 77. The 352
additional separations over a single round all came from higher
dimensions. The unconstrained ceiling was 2,152 of 2,688 tied pairs.
The remaining 624 distinctions between the ceilings require programs
outside the length budget. Counts on a common device are correlated.

| Core policy | Diagnostic rank calculations | Trial uses | Acquisition shots | Evaluation shots |
| --- | ---: | ---: | ---: | ---: |
| Previous | 0 extra | 701 | 33,348 | 4,800 |
| One round | 9,903 | 345 | 24,804 | 5,952 |
| Random views | 52,051 | 593 | 30,756 | 7,232 |
| Restored | 52,051 | 183 | 20,916 | 8,512 |
| Exact algebra | Separate elimination | 182 | 20,892 | 8,512 |

The experimental arms use the old 16+16 draft budget, at most eight
trials and three installs. The learned rule can replace the old queue.
The exact solver is an independent reference. Each random comparison
spent exactly the same number of distinct rank queries as its restored
counterpart. Shots do not price computation. The restored reader saved
12,432 acquisition shots over the previous reader, with extra computation
and higher evaluation cost. [Scores](scores.json) include pulse counts.

## Limits that showed up

* Nine of twelve stress presentations completed. Three six-relation
  panels reached 16,384 rank queries apiece. Their raw partial families
  depended on traversal order. Before scoring we amended publication
  to abstain on truncated results. The stress group recovered 166 of
  325 minimal programs. With the old reader as fallback, the combined
  policy separated 328 of 328 attainable pairs. The stress diagnostic
  itself was incomplete. See the [amendment](RESTART.md).
* Twelve sealed twins had identical public surveys and queues to open
  devices. A stable program can reveal nothing new. The five arms
  made zero sealed installations in 60 such runs and zero false splits
  in 2,400 exact-copy checks.
* The [live gate](certificates.json) certified 709 installations and
  223 terminal claims across all arms. Independent verification checked
  39,757,824 simulated tape cases. Loans were restored. This is a
  software experiment in finite binary systems.

## Run the stored reader

Use the Lab Python environment with CPU PyTorch and Lean 4.35.0.
From this directory, provide one survey or a JSON array of surveys.

```sh
printf '%s\n' '{"lines":4,"response":[1,2,3,4,5,8]}' | python -B ask.py
```

This example returns three minimal cancellations. Button indices start
at zero. Use 4 to 12 lines and 1 to 16 nonzero masks. A witness is
stable under calibration. A new instrument still needs measurement
and verification. An absent answer rules out stable programs of length
eight or less. Unknown means the reader withheld a partial search.

Run `python -B run.py check` for the complete replay, or
`python -B chain.py check` for the two linked measurements. The
[protocol](PROTOCOL.md) was committed at `a61bd428`, training at
`906fca74`, verified memory at `6688fc48`, proposals at `ae8dede5`,
measurement banks at `5a8450fe` and scores at `1f594f76`.

carrier: catalytic_tape
geometry: families of minimal stable subsets under learned restriction
tape-native loop: borrow, calibrate, query, measure, undo, verify, restore
repro: python -B run.py check
hardware dependency: none
