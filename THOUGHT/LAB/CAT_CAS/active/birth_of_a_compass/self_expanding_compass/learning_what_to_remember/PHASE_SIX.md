# The same walk in two frames

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B phase_six.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover equivalent encodings of the island sampler from failed merges
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a pinned software sampler with four choices, synthetic graph families and a supplied rotation

The [frozen test](PHASE_SIX_PLAN.md) at `940df4d0f` gave the inherited
Reader 35 an additional two-bit rotation of the **sampled** choices
of the [Wall 1 Gen-6 solver](../../../c_wall_1_stconn/moonshot_core/candidates/cand_stconn_eigen_buddy_gen6_distilled.py).
Ordinary ordered scans remain unchanged. This differs from reordering
a whole graph. The learner received no graph or path outcomes. It had
learned its comparison rule from static sensors before this test.

## What the reader found

The loader recovered the installed programs from the weights. The
coordinate method needed 20 bits, the low 18 of the word plus both
rotation bits. Reader 35 merged one pair. Its only coupled generator
was `0x200020000`, which flips bit 17 of the word and bit 1 of the
rotation. The other 14 generators change individually invisible word
bits. The rule used 39 group tests, 36 proposed-shift tests and 437
point calls. Disabling it used 39, 36 and 40 respectively. The
symbolic counterexample service is supplied. A single call can
address an entire family of assignments.

For word x and rotation p, my independent reference key is

    K(x,p) = (x + 65536 p) mod 262144.

Changing x by 131072 moves the sampled neighbor by two places.
Turning the frame by two cancels it. An ordinary additive offset of
65536 and a frame step of -1 also cancel. This works through the
entire walk because adding the same salt preserves the difference
and the multiplier 1664525 is 1 modulo 4. The lowest 16 bits of
the key matter as a later salt can carry a difference into the
observed pair of bits. The SMT certificate checks the generators,
the direct arithmetic alternative, and a distinguishing salt for
any two unequal keys. This last count concerns the observer with
arbitrary salts, before restricting to any actual graph.

An XOR change cannot in general implement a quarter turn. The
direction of a one-bit flip at bit 16 depends on its starting value.
The linear reader thus uses 19 bits. The arithmetic key uses 18.
This gives a precise missed equivalence for the next generator.

## What happened on graphs

All 32 fresh traces agreed under the learned paired change and under
the direct quarter-turn control. Each one-sided change altered all 32.
Changing the word alone matched rotating the sampled choices alone,
including the sequence of neighbor requests, charges, draws and exit.
Each row compares eight positive and eight negative graphs at one
word per graph. The operation cap is 2.5 million per attempt.

| Islands | Arm | Paths | Wrong no | Positive caps | Completed no on negatives | Wrong yes | Negative caps |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,200 | Original | 7 | 1 | 0 | 7 | 0 | 1 |
| 1,200 | Word only | 8 | 0 | 0 | 8 | 0 | 0 |
| 1,400 | Original | 7 | 0 | 1 | 6 | 0 | 2 |
| 1,400 | Word only | 7 | 1 | 0 | 2 | 0 | 6 |

The 1,200-island connected instance at index 0, shuffle
`3285585474358722121`, returned false at 2,494,120 operations. BFS
confirmed a path. Changing 1280778856 to 1280647784 found it in
1,609,126 operations. At 1,400 the change rescues positive index 7
and loses index 6. No one word wins. If a negative or cap earns
a second full budget, the two words together find all 16 paths on
these cases. That is a retrospective observation with extra cost.
Neither a completed false result nor a timeout certifies disconnection.

Across five arms the [replayed trial](phase_six.holo) recorded 160
attempts with 170,088,280 draws and 24 cap exits. The owner unwound
every one. The independent monitor checked the exact word, restored
tape hash, draw balance and meter after exit without doing any cleanup
for the solver. Five separate deliberate interruptions included four
after draws. The declared meter excludes audit state, the extra
rotation interface and Python overhead. No physical space claim.

[PhaseWindow.lean](PhaseWindow.lean) proves emission, rotation, salt
and draw laws for this four-way window. The [post-trial check](phase_law.holo)
checks the arithmetic statements with the FormalGen lock and audits
the 4 by 4 addition table independently. The proof concerns arithmetic.
The actual graph walks and restoration are empirical checks.

```sh
python -B phase_six.py check
python -B phase_law.py check
```

carrier: catalytic_tape
geometry: joint changes of the tape word and sampled port labels that preserve every visible step
tape-native loop: lend a 32-bit word for a walk, undo every draw including interruptions and verify restoration
repro: python -B phase_six.py check
hardware dependency: none
