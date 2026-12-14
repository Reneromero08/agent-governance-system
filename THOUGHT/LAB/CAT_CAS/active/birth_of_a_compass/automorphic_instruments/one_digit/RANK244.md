# Study 244. When the Compass asks for another bit

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade244.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a rank message from ambiguous pairs and certify its cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed four-packet recorder on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model

**The Compass chose the first bit from six comparisons. It learned that
one bit was insufficient when level 53 arrived.** In the recorded order,
the decisive evidence was a single set of four levels, 14, 16, 27 and
53, seen in two reflected orientations. Each orientation made the same
one-bit test fail on a possible reply.

The interesting distinction is who gets to choose the reply. The bit
handled every double swap against the replies actually sent. If any
feasible reply had to be safe, four mutually conflicting patterns
required four different labels. That costs two bits beyond the original
parity. This is a result about double swaps. Three-way rotations remain.

![Where the cost changed and the four patterns forcing the change](RANK244.png)

## What was hidden

[Study 243](FOUR243.md) learned which assignments give equal messages.
Its x recorder has a permutation v. The entry at position i tells us
the rank of the pilot associated with the ith smallest first prime
contrast. The y recorder sends its complete pilot order. The original
x recorder sends just the parity of v. A three-way rotation or a pair
of disjoint swaps can both preserve that parity.

The new recorder retains parity. Its extra message must be a single
fixed function of v. It cannot see the wave values, y list, island IDs,
candidate assignments or true alternative. It has no feedback when
encoding. The rules for this experiment were saved in the
[protocol](PLAN244.md).

The researchers already knew a useful comparison and a four-pattern
obstruction from a retrospective check. The [isolated reader](reader244.py)
received only a word length and pairs of words that must receive
different labels. Its operations were comparisons between positions
and arbitrary lookup tables on the comparison results. It had no
answer key, successful positions, cycle names, physical levels or
target number of bits. A fixed hash of slot pairs breaks ties in search
order. This adapts the counterexample-driven expansion idea from Neon's
Wave 25B. No other learner was modified.

The [adapter](fit244.py) used the matching prior, learned message
equality and interval model from Studies 242 and 243 to extract the
conflicts. We specified which ambiguities mattered. It trained on
nominal quartets from **IDs 0 through 42 only**. These were outside
the 243 census. We committed the plan, reader, training data summaries
and [selected codes](fit244.json) at `d8aa3d680` before grading.
All results use the same 76 numerical Picard levels. No new band or
independent physical population was sampled.

## The first bit

The 43 earlier levels give 86 signed rows and 2,123,555 quartets.
The independent gas window left 3,054 to decode. Among them, 348
quartets admitted a collision despite having no triple in the wide
wave window. They reduced to just two different pairs of conflicting
rank patterns. Counting all double swaps, including those in a tight
cluster, produced 368 quartets and eight conflicting pairs. The
reader was run separately on both sets. Both selected the same bit.

**Compare the pilot ranks of the first two x positions.** Send 1 if
the first is smaller and 0 otherwise. The last two positions work as
well. The tie-break chose the first pair. All six tests cost one bit.

![Comparison choices on training conflicts and on 33 held-out levels](SELECT244.png)

The strictly disjoint panel used **only IDs 43 through 75**. Neither
sign of any of these 33 levels entered the measured fits. Among 720,720
signed quartets, the original reply tied on 64. The frozen comparison
resolved all 64. The other training survivor also resolved all 64.
Each of the four remaining comparisons resolved zero.
The results repeated under deterministic stress. Some possible replies
still tied through three-way rotations on 114 quartets.

These 64 share data. They reduce to 21 unsigned level multisets. The
56 using four distinct levels reduce to 14 sets. More importantly,
the two rank conflicts on the disjoint panel were both already in the
training graph. The bit transferred to other levels. The disjoint
panel did not require extrapolation to an unseen double-swap pattern.

### Why the comparison works

With the supplied bounds, any two x reports that can take the same
packet have centers separated by at most 0.048000495314. If a swap
skips an intervening x rank, three centers fit in this span. Adding
the two wave-to-report allowances gives a wave triple within
0.088300495314. These decimals are rounded. All checks use scaled
integers and include the endpoints.

Consequently, outside that triple window a double swap must exchange
the first two and the last two positions. Both local comparisons
reverse. The reader did not receive this argument. The grader checked
the predicted motion on every relevant pair.

## What happened at level 53

In a separate replay we started with all eight measured double-swap
conflicts from training. For each subsequent ID the current rule
was scored on the entire incoming block before the learner could
see its conflicts. Both signs arrived together. The updated code
could serve only future blocks.

| Latest level available | Distinct incompatible pairs | Minimum extra symbols | Extra bits |
|---|---:|---:|---:|
| 42 through 52 | 8 | 2 | 1 |
| 53 | 22 | 4 | 2 |
| 54 through 75 | 22 | 4 | 2 |

The old bit missed two possible double-swap cases as level 53 arrived.
The signed rows were 28, 32, 54, 106 and their reflection 29, 33, 55,
107. Both fall **inside** the wide triple screen. Neither undermines
the one-bit guarantee outside it. No double swap against the actual
sender survived the bit. Rotations still gave rivals to the actual
sender in both cases.

The [streaming record](grade244.json) includes the first failure,
the new graph and its certificate. The learner found four rank
patterns with the same parity. Every two conflict somewhere while
the other recorder's message is identical within that history. The
six conflicts may be spread across multiple histories. A fixed encoder
must distinguish all six pairs.

| Rank pattern, lowest rank 0 | First lower than second | Second lower than third | Sent in that order |
|---|---:|---:|---|
| 0231 | 1 | 1 | 11 |
| 1320 | 1 | 0 | 10 |
| 2013 | 0 | 1 | 01 |
| 3102 | 0 | 0 | 00 |

This is a lower bound against **any** fixed binary rule on v. The
reader retained the learned comparison and appended the comparison
between positions two and three. Those two bits separate every
double-swap conflict in the measured archive. There were no further
double-swap failures on the next 22 levels, which added no new edges.
The switch was triggered by evidence at 53. It was not forecast in
advance. The change point depends on the order and the instrument.

### What makes the second bit necessary?

An [independent audit](audit244.py) joined the gas edges directly
and checked 14,581 candidate quartets across all 76 levels per arm.
It reconstructed the same nominal graph, checked the edge witnesses
and refitted after removing evidence.

| Available evidence about double swaps | Conflicting pairs | Minimum extra symbols | Extra bits |
|---|---:|---:|---:|
| Only alternatives to the messages actually sent | 11 | 2 | 1 |
| All possible replies except the triggering level set in every orientation | 12 | 2 | 1 |
| Omit only the first problem orientation | 18 | 3 | 2 |
| Omit only its reflection | 18 | 3 | 2 |
| All possible replies | 22 | 4 | 2 |

Each arm gave the same table. If learning were driven only by the
double swaps that survived on the actual replies, the system would
never have needed a second bit here.

## Distinguishing a failed test from an impossible budget

Each graph vertex is one of 24 possible permutations. An edge forbids
two words from sharing a label. The reader computes the minimum number
of colors, then the least fixed width able to carry them. It searches
subsets of rank comparisons, allowing an arbitrary table that maps the
joint result to the transmitted label. It minimizes local comparisons
at that width. All lower bounds for the fitted models have explicit
cliques. The reader also emits an odd cycle when two colors fail.

The [controls](audit244.json) try all subsets of the three abstract
double-swap motions. With no motion the reader spends zero bits.
With any one motion two simple comparisons work individually. With
any two motions **all six single comparisons fail**, yet the reader
finds a one-bit code by processing four comparisons locally. The two
motions form squares on the four patterns, which can be colored with
two labels. The third motion adds both diagonals of each square and
forces four labels. Choosing a bit and computing it are separate costs.

We also reran the first fit under all 24 reorderings of the inputs.
The surviving set moved with the inputs in every case. The learner
does not always privilege the same two slots.

### Archive safety and rule-wide safety

A separate frozen fit received all same-message pairs changing all
four x positions from the abstract Study 243 equality model. That
stronger input yielded 36 distinct conflicting pairs. It required
three local comparisons followed by a table sending two bits. The
observed graph needed only two direct comparisons. The resulting
two codes have different behavior on unobserved inputs.

| Extra code | Local comparisons | Unseparated abstract double-swap pairs out of 36 | Symmetries of message equality |
|---|---:|---:|---:|
| None | 0 | 36 | 27,648 |
| First learned bit | 1 | 12 | 192 |
| Two bits learned online | 2 | 4 | 96 |
| Two bits from the abstract model | 3 | 0 | 96 |

These group sizes count legal renamings of the 12 rank IDs. The
[tests](test_244.py) independently check all six list permutations
and the possible within-list renamings. The old exchange between y
and pilot no longer preserves the refined relation. The two larger
codes have the same symmetry count but different guarantees.

## Scores on the historical Study 243 panel

These 19,250,495 signed quartets contain at least one later level.
They include the disjoint panel and 18,529,775 quartets mixing earlier
and later levels. A warning means some reply admits a rival. An
actual tie requires a rival in the specific refined reply sent.
Each column counts quartets once. Pairs of counts show nominal / stress.

| Code | Double-swap warnings | Double swaps against sender | Actual ties of any kind |
|---|---:|---:|---:|
| Original parity | 2,571 / 2,724 | 2,471 / 2,624 | 4,677 / 4,830 |
| Frozen first bit | 2 / 2 | 0 / 0 | 1,898 / 1,898 |
| Frozen abstract two bits | 0 / 0 | 0 / 0 | 1,202 / 1,202 |
| Final archive two bits, fitted replay | 0 / 0 | 0 / 0 | 602 / 602 |

The frozen first bit resolved all 2,385 / 2,538 actual ties outside
the wide triple window. The last row replays the final code on the
whole panel after learning. It does not erase the two online warning
misses at level 53. All 602 remaining sender ties there are rotations.
Reducing rotations was not the selection objective. The lower count
does not make the archive code universally safer.

## Replay

From this directory use the same disk-backed Lab Scratch and Python
dependencies as Study 243. The CPU wrapper keeps numerical work at
reduced priority with one numerical thread. The [grader](grade244.py)
compares anonymous and source-order solvers, the full support hashes
and both Study 243 type hashes in each arm.

```bash
set -e
for step in fit grade audit figure
do
    bash ../compass_cpu.sh "${step}244.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_244 test_243 test_symmetry242 test_discover242 test_mera242 test_242 test_band_audit242 test_hop242
```

carrier: catalytic_tape
geometry: coloring incompatible x-to-pilot permutations
tape-native loop: order the borrowed wave records, extract signed contrasts, restore and verify SHA-256
repro: bash ../compass_cpu.sh grade244.py --check
hardware dependency: none
