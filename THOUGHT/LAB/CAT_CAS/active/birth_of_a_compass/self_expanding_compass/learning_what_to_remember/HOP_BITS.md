# When the same borrowed word has different observable parts

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B hop_bits.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, isolate which bits of a reversible state affect a new observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four fixed synthetic families of directed graphs and a declared register meter

The Gen-5 island hopper at `6c9451812` incorporated the reversible
sampler from [the Compass control](BORROW.md). The word really does
steer the walk. **Which bits of that word matter depends on the
graph.** On the four-neighbor chains the high 14 bits are invisible
to every walk decision. On the depth-36 brooms changing just those
bits changed three of the five answers to connected graphs.

## From an invariant to a smaller generator

Each walk adds a salt and repeatedly applies
`x = (1664525*x + 1013904223) mod 2^32`. It chooses neighbor
`floor(x / 65536) mod degree`. When the degree is four the choice
reads exactly bits 16 and 17, counting from zero. Addition and
multiplication modulo a power of two never carry high bits downward.
So start with the low 18 bits, truncate the salt and the recurrence
to 18 bits, and use the same inverse constants modulo 2^18 on exit.
This gives the same choices for every salt and any walk length.
A subsequent walk can take a different salt. The argument applies
afresh once the borrowed state is restored.

[Lean](HopBits.lean) checks the reduction, every four-way choice,
the reduced inverse step and a three-way counterexample. For degree
three, starting words 0 and 524288 agree in the low 18 bits yet
produce different first choices at salt zero. FormalGen checked the
statement lock with a mutation and Lean checked the proofs.

How much can one infer from the choices alone? At salt zero, the
[finite check](hop_quotient.holo) compares full and reduced streams
for all 262,144 residues. After 13 consecutive choices in one stream
there are 262,084 distinct prefixes. States 253537 and 122260 still
agree. The fourteenth choice distinguishes every residue. Thus an
exact deterministic simulation of this family of uninterrupted
four-way streams for arbitrary starting words needs at least 18 bits
of distinguishable initial state if no further seed information is
available. This is a bound for those streams. It places no such
requirement on reachability algorithms in general or on a fixed
solver that can recompute its public seed.

## Paired historical replay

The [plan](HOP_PLAN.md) covers 40 known cases. For each graph the
[adapter](hop_bits.py) hashes the direction, vertex and index of each
neighbor request in order. It checks reachability separately with
breadth-first search. Each arm has 2,500,000 graph operations.

| Five connected graphs per row | Default | High 14 flipped | Zero | 0x243F6A88 | 0x85A308D3 | Reduced to 18 bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Depth 36 | 4 | 3 | 5 | 3 | 3 | Outside model |
| Depth 64 | 0 | 0 | 0 | 0 | 0 | Outside model |
| 500 islands | 5 | 5 | 5 | 5 | 5 | 5 |
| 800 islands | 3 | 3 | 4 | 5 | 4 | 3 |

Each entry counts paths actually found. No completed run on a
disconnected graph claimed a path. All timeouts were at depth 64.
The default, high-flipped, zero and two nonzero control words incurred
4, 6, 8, 6 and 2 timeouts respectively across the ten graphs there.

Flipping the upper bits changed 20/20 broom request traces and 0/20
chain traces. For the 20 chains the 18-bit implementation matched
the default request hashes, draw counts, graph charges and answers.
The declared peak fell from 2,723 to 2,709 bits at 8,000 vertices.
The Python adapter retains four-byte serialization and the harness
charges declared registers. This is an arithmetic state reduction,
with no measurement of physical memory saved.

An ordinary generator recomputing the default word from n and doing
no inversions reproduced the same request hashes, charges and
outcomes on all 40 graphs. On the 36 completed default runs the
reversible version performed 23,019,272 inverse steps. Graph charges
exclude that arithmetic. Steering and restoration are verified on
completed runs. No speed or search advantage from borrowing follows.

## A scoring issue confined to the separate depth-64 wall

I reran the [unmodified solver](hop_quotient.py) without tracing.
Both signs of seeds 29782 and 29784 exhausted the cap. The other
three connected graphs returned false, as did the three completed
disconnected graphs. The owner evaluator catches the exception on a
wall and sets the answer to false, crediting two timeouts as correct
negatives while also counting cap hits. Report **3 completed correct
negatives, 3 missed paths and 4 timeouts**. Restoration and register
balance checks are bypassed on those exits. That leaves restoration
unverified there. The 559/560 figure reported by Wall 1 excludes this
stress family. This study did not replay its entire panel.

## A fresh test of the word that found all five paths

After seeing the 3/5 versus 5/5 difference on the 800-island cases,
I froze the [two words, seed schedule and budget](HOP_FRESH.md) at
`781b6c1d6`. Each of 24 new seeds produced one connected graph and
one disconnected graph. Both conditions saw each identical graph
once per evaluation. They could not retry or combine answers.

| Initial word | Paths found / 24 | Correct negatives / 24 | Caps | Graph operations |
| --- | ---: | ---: | ---: | ---: |
| Default for n = 8,000 | 21 | 24 | 0 | 84,724,622 |
| 0x243F6A88 | 24 | 24 | 0 | 81,069,782 |

Only indices 1, 4 and 13 differed in outcome. All favored the
alternate word. If the direction of each disagreement is independently
as likely to favor either word, two of eight possible patterns have
all three favoring the same word. This does not establish a better
word. Charges fell 4.31% in aggregate, but rose on ten connected
graphs. Keep both seeds and the original failures visible.

Wall 1 supplied the solver. I supplied the reduction and the tests.
No weights were trained. A next learning test is to infer from
local degrees which changes are invisible and generate alternatives
only in the remaining directions. Test on unfamiliar mixed-degree
walks before granting authority to a learned reduction.

## Replay

Use the same Python and Lean environment as [the Compass](REGIONS.md).
All controls are in memory. The owner files and harness remain unchanged.

```sh
python -B hop_bits.py check
python -B hop_quotient.py check
python -B hop_fresh.py check
```

See [historical graph receipts](hop_bits.holo), [arithmetic and
caps](hop_quotient.holo) and [fresh receipts](hop_fresh.holo).

carrier: catalytic_tape
geometry: the quotient of generator states preserving every four-way walk choice
tape-native loop: add a salt to a borrowed word, step to sample edges, invert the draws and salt, check byte restoration
repro: python -B hop_bits.py check
hardware dependency: none
