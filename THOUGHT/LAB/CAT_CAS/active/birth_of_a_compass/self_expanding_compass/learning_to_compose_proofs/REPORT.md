# Reader 37 learns from disagreements and builds a six-call circuit

FRAME: bridge
CONSTRUCTION INPUTS: binary shifts on two through four inputs, the raw proof engine, a rule grammar and inherited attention
VERIFICATION INPUTS: hidden future candidates, independent relation checks, Boolean tables, Lean and full gate execution
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws

**One test rejected the first of five rules tied on 3,673 examples.** The revision
saved 30,248 checks on a five-input construction. Reusing the old
geometry produced the smaller register. A direct search starting with
the same geometry found exactly the same circuit parameters.

## What changed in the Compass

[The frozen protocol](protocol.md) uses 30 practice panels. The learner
compared 420 expressions over eight supplied measurements. Five made
zero errors on 2,903 positive and 770 negative relations. It compared
320 schedules by the early rejection of later candidates. It chose to
open each experiment once, then return in order, taking generators
followed by running XOR sums. [The installed program](reader37.holo)
holds the schedule and all five rules in 11 bytes. A Jacobian solve
changed 896 permitted weights, using seven pooled views for 56 new
responses. All 37 earlier programs decoded correctly, the maximum
drift on 728 protected readings was 2^-50, and undo recovered the
original bytes. This stage stores a symbolic fit. Gradient learning
from rewards is a separate experiment below.

[Raw proof replay](raw_matches.py) disables the earlier solution and
the 35,010-entry pattern catalog during generation. It uses Neon's
dual proof engine to obtain parity contradictions of 18 and 682 rows.
The learned recipe combines independent cycle residues. Every proposed
exclusion must pass a separate 16-row parity witness. Four roots
(1, 19, 4132, 8155) regenerate the four exclusion families. The old
answer is checked only after reconstructing the starting kernel.

| Evidence used from each failure | Failed maps | Projection trials |
| --- | ---: | ---: |
| First isolated witness | 4 | 3,442,078 |
| Raw residues | 3 | 3,442,060 |
| Learned composition | 2 | 1,445,900 |
| Full span or direct kernel inspection | 2 | 1,445,900 |

## How one question changed the search

The [separate construction test](lift_fifth.py) asked where the five
rules disagreed most among 176 proposals. The selected row was
**(13, 7, 20, 10, 23, 3)**. Every symbol is distinct. Yet
13 XOR 7 XOR 10 and 20 XOR 23 XOR 3 both vanish. A direct check
rejected the first rule. The first of the four survivors recognizes
a minimal binary dependence by testing whether support equals rank
plus one. The supplied grammar already contained rank. The Compass
selected the counterexample and revised its rule within that grammar.

The recovered four-input kernel embeds by adding a zero bit to each
slot and a sixth zero slot. Greedy extension adds six directions.
Every final space is checked in full before the readouts are solved.

| Starting space and screen | Literal checks in growth | False alarms | Dirty bits |
| --- | ---: | ---: | ---: |
| Empty, revised | 234,515 | 0 | 15 |
| Inherited, none | 103,060 | 44,516 | 13 |
| Inherited, initial | 88,792 | 30,248 | 13 |
| Inherited, revised | 58,544 | 0 | 13 |

Each inherited search considered 58,550 extensions. The revision
avoided 43.2% of direct checks but also made 103,060 predictions.
These counts exclude discovery and final certification. They do
not establish a timing advantage. [Removing verification](diagnostics.py)
lets the first rule prune useful directions and stalls at 18 bits.

## What thirteen means

With five input bits x, a 13-bit dirty register r and A0 zero, six
Boolean readouts satisfy the identity

$$\bigoplus_{j=0}^{5} f_j(r\oplus A_j x)=\operatorname{AND}_5(x).$$

| Shift | Five columns in increasing input-bit order |
| --- | --- |
| 1 | 1, 2, 4, 8, 16 |
| 2 | 32, 64, 128, 256, 512 |
| 3 | 33, 66, 136, 268, 528 |
| 4 | 1024, 2048, 260, 392, 4096 |
| 5 | 1025, 2050, 264, 396, 4112 |

[The degree-five solver](boolean_tables.py) finds a solution of 12,616
equations in 14,280 coefficients at rank 10,791. A different evaluation
checks 262,144 input and loan pairs. FormalGen locks nine theorem
statements and Lean 4.35 verifies [the packed identity and its projection
to each input](Thirteen.lean). The Lean certificate covers this identity.

[The compiled machine](execute.cpp) uses seven fixed permutations,
six intervening XOR queries on a **13-bit** input, 13 dirty bits,
eight clean bits and an output bit. Its branch on the high eight bits
lifts the five-bit identity to an AND of all 13 input bits. All 14,680,064
gate states passed the permutation checks. All 134,217,728 input,
initial loan and initial output combinations passed with the loan and
clean bits restored. Dropping the first toggle broke 28,049,408 answers.
Skipping the last query broke 134,201,344 restorations.

**Minimum only among extensions of this parent.** A 25-column map into
s bits has at least 25 minus s kernel dimensions. A word with a minimal
dependence among its nonzero slots contradicts the target by the
[earlier parity argument](../learning_from_contradictions/REPORT.md).
Choose one occupied slot as the zero shift by recentering. Complete
the other occupied vectors to a basis assigned to the five remaining
positions. Each subset gives one input by adding its vectors, and one
loan by adding their shifts. Toggling a position pairs equal arguments
at its readout. Toggling all occupied non-anchor positions pairs the
zero-shift readout by the kernel equation. All readouts therefore
cancel across the 32 subsets. The target fires once, a contradiction.
[The finite enumeration](nested.py) tests this obstruction by rank,
independently of the fitted screen. It clears all inherited pivots,
then tests both y and y XOR x before keeping a new representative y
after choosing x. Counting the canonical extensions gives

| Kernel dimension | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Surviving spaces | 1 | 4,155 | 174,127 | 716,324 | 393,282 | 18,576 | 264 | 0 |

Under 1,152 parent-preserving transformations the 264 fall into six
orbits of sizes 4, 12, 72, 72, 96 and 8. Each representative has six
rank-five slot projections and passes the Boolean solver and truth
check. This is a computer-assisted lower bound in the nested class.
A 12-bit search must allow the old six-space to change. The global
minimum remains open. [Construction evidence](thirteen.holo).

## Transfer under total work limits

Training and the rules were frozen in `312a42bd9` before the transfer
scores in `cdc6e93f2`. Each cell sums certified exclusions across
32 panels, each with 48 future candidates, at work caps 64, 256 and
1,024. A candidate may count at more than one cap. No hidden grade
enters selection. [The receipt](transfer.holo) includes per-panel
paths, costs, ceilings and paired outcomes.

| Frozen arm | Five inputs | Graph cycles | Clock mod 8 | Sum | Work | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 2,803 | 3,680 | 1,997 | 8,480 | 96,871 | 3,510 |
| Round robin | 3,520 | 3,616 | 2,538 | 9,674 | 96,717 | 3,436 |
| Learned | 3,456 | 3,561 | 2,369 | 9,386 | 60,241 | 1,572 |
| Learned order and composition alone | 3,477 | 3,619 | 2,445 | 9,541 | 62,357 | 2,494 |

Against direct, the learned policy won/tied/lost on 29/0/3 five-input
panels, 11/3/18 graph panels and 24/1/7 clock panels. Round robin
had the highest total among these arms. Removing the filter improved
coverage and raised verification cost. The adaptive arm exhausted all
five explanations on 31 of 32 clock panels. All 39,620 independent
certificate checks across arms agreed. Counting only checked classes
protects against false exclusions even when the rule misses evidence.

## Do attention gradients buy better tests?

[The second protocol](payoff.py) freezes Reader 37 as the source of
proposals. The scorer sees zeros and anonymous names in order of first
appearance. It receives neither rank nor a family label. On 72 additional
practice panels of widths two through four, each of 3,157 probes earns
the fraction of future candidates excluded by its verified answer
alone. There are 80 distinct input patterns. A fixed phasor encoding
and the inherited output head surround the actual EIGEN_BUDDY core.
Sixty Adam steps reduced mean squared error from 0.0850 to 0.0163.

Two reversible copies train on real and permuted rewards. Both change
all 896 writable attention entries. Locked bytes stay fixed. The
original Reader 37 is restored exactly by the journal. No claim is made
that either edited scorer decodes all legacy programs while active.
[Weights and the protocol](payoff.holo) were committed as `9f0728e98`
before [scoring](allocation.holo) in `64329dcb0`.

These are **different units**. Each arm gets the same visible pool,
may skip keys already verified, and has caps of 1, 4 and 12 requests.
Score again sums across three checkpoints on fresh panels 100 through
131. Neural arms evaluate 5,017 patterns each across 6,788 offers.
Neither inference nor proposal construction is in the query budget.

| Ranking | Five inputs | Graph cycles | Clock mod 8 | Sum | Checks | Subset additions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 778 | 295 | 253 | 1,326 | 1,119 | 30,371 |
| Permuted rewards | 1,095 | 3,720 | 337 | 5,152 | 1,107 | 22,845 |
| Actual rewards | 2,380 | 331 | 1,061 | 3,772 | 1,093 | 29,294 |
| Interleaved | 2,569 | 3,310 | 1,247 | 7,126 | 974 | 21,074 |
| Practice means by support | 2,615 | 3,383 | 1,944 | 7,942 | 974 | 23,401 |
| Fewest nonzero slots first | 2,881 | 3,991 | 2,040 | 8,912 | 974 | 19,812 |

The reward scorer beat its parent on 65 panels, tied 30 and lost one.
It lost to shortest-first on 92 and tied four. It also lost overall
to the permutation control. Keep the trained scorer experimental.

### Two different reasons for failure

1. **Missing information.** On 23 five-input and 12 clock panels,
   the same anonymous input has opposite certificate answers within a
   panel. On shift panel 100, (10,13,26,23,30,20) and (7,18,30,28,3,20)
   both encode as (1,2,3,4,5,6). Only the second passes. No deterministic
   function of that encoding can decide both. This limits certification,
   even if a useful ordering remains possible.
2. **Unfamiliar symbols.** On all 32 graph panels the first reward
   choice used eight edges. A simple cycle on seven vertices has at
   most seven. The network had only seen ordinal names up to five.

[The follow-up](vocabulary.py) was specified in `64329dcb0` after
diagnosis and before running 96 new panels numbered 200 through 231.
It replaces higher name indices by the maximum index observed in
practice. Only the representation used to rank changes. The verifier
still receives the original row. The weights stay fixed.

| Input to the scorer | Five inputs | Graph cycles | Clock mod 8 | Sum |
| --- | ---: | ---: | ---: | ---: |
| Original | 2,518 | 324 | 863 | 3,705 |
| Cap names at the practice maximum | 2,518 | 3,981 | 863 | 7,362 |
| Collapse all nonzero names | 2,247 | 271 | 19 | 2,537 |
| Shortest-first control | 2,895 | 3,981 | 2,039 | 8,915 |

[All 32 graph panels](vocabulary.holo) switched from eight edges first
to three. The capped policy matched the shortest-first graph score,
with the same 380 checks and 15,991 subset additions. It still trailed
overall. I supplied this repair. A useful next test would require the
learner to detect when its own observations alias incompatible replies,
request a distinguishing operation and justify its cost on fresh tasks.
Compare against shortest-first at the same cost.

## Reproduction

Use the Lab Python environment with CPU PyTorch, Lean 4.35, g++,
and managed disk Scratch in TMPDIR. Run here. Checks rebuild each
packet in memory and compare it to the recorded bytes.

```sh
python -B run.py check
python3 -B diagnostics.py
python -B payoff.py check
python -B payoff_eval.py check
python -B vocabulary.py check
```

carrier: catalytic_tape
geometry: minimal binary dependencies, nested kernel extensions and anonymous probe observations
tape-native loop: borrow the register, query and toggle, restore the loan and check every byte
repro: python -B run.py check
hardware dependency: none
