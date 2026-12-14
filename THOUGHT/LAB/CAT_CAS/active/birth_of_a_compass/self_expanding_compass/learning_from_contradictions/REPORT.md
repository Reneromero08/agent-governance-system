# Ten dirty bits are necessary and sufficient in the five-shift model

FRAME: bridge
CONSTRUCTION INPUTS: Neon's eleven-bit map, pairing certificates and a fixed extension algorithm
VERIFICATION INPUTS: exact readout solver, exhaustive reversible gates, an independent enumeration and Lean
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts

**The first map that the Compass generated after feedback uses ten dirty
bits.** The old map cannot be folded to ten. The new map changes which
directions can disappear together. Every admissible six-dimensional kernel
in this model is a relabeling of one solution. Its five coordinate
projections have ranks **2, 4, 4, 4, 4** in some order.

## Exact scope

For all four-bit inputs $x$ and dirty starts $r$ of width $s$, require

$$
\bigoplus_{j=0}^4 f_j(r\oplus A_j x)=\operatorname{AND}_4(x).
$$

Each shift is binary linear, $A_0=0$ by changing the starting coordinate,
and each readout is an arbitrary Boolean function. The first generated
answer has these columns, in order from least significant input bit.

| Shift | Four columns |
| --- | --- |
| 1 | 1, 2, 4, 8 |
| 2 | 16, 32, 64, 128 |
| 3 | 17, 34, 72, 140 |
| 4 | 256, 512, 132, 200 |

[Ten.lean](Ten.lean) gives all five readouts as Boolean polynomials and
proves the equation by kernel reduction with no axiom dependencies.
[Pairing.lean](Pairing.lean) proves the general parity contradiction
given five pairings. FormalGen checked both certificates and their
statement locks. The finite coverage argument below is computer-assisted
and remains outside Lean.

## What the failure taught the generator

Start with [Neon's 11-bit map](../../neon_compass_aids/knowability_bridge/compass_autonomous_wall3_loop_results.json).
A one-bit linear reduction identifies each address $z$ with $z\oplus d$.
For **every** nonzero $d$ there is a set of 16 queries with odd target
parity in which every readout address occurs an even number of times.
The smallest witnesses in the supplied cube family use one, two or three
directions for 141, 1,454 and 452 folds respectively.

The compiler sees the inputs and pairings. Pairing rows $a,b$ at call $j$
requires $r_a\oplus r_b=A_j(x_a\oplus x_b)$. Propagate symbolic starts
along a spanning forest, then eliminate them around cycles. Here each
proof leaves a single nonzero word $w$ which must map to zero for the
contradiction to recur. Forbid that word in future kernels. A proof with
multiple independent residues would need a joint constraint.

Write the word as five four-bit slots summing to zero, with the zeroth
slot implicit. Slot permutations and simultaneous changes of input basis
turn three retained words into 150 + 2,100 + 12,600 exclusions.
[folds.holo](folds.holo) stores all witness recipes. The first new
ten-bit candidate survives all 14,850 exclusions. Its failure supplies
the independent directions 11, 12, 8, 1. The same compiler produces a
fourth word and 20,160 more exclusions in [feedback.holo](feedback.holo).
The generator reopens that record before constructing the next family.

| Mask in the same generator | Viable initial extensions | Projection trials | Exact solver accepts |
| --- | ---: | ---: | ---: |
| Disabled | 16,383 | 0 | 0/32 |
| Folds | 6,798 | 1,996,248 | 0/32 |
| Folds plus one new failure | 4,062 | 1,608,864 | 32/32 |

This exploratory comparison gives every arm the same viable starting
plane, order and 32 complete proposals. The first arm fills its budget
inside the zero slice. Its candidates are cheaper to generate. Each arm
scans 65,535 initial words and visits 94,173, 50,950 and 103,248 entries
respectively during further slice construction. The oracle builds a
35,010-word template index. Finding the feedback example from scratch
also costs 1,996,178 projection trials. The result measures yield per
solver call. The candidates are related, and wall-clock speedup has not
been established.

I supplied the proof family, cycle elimination, symmetry operations,
subspace search and verifier. The loop computes the pairings, identifies
the new exclusion from its own first failure and regenerates the maps.
The frozen EIGEN_BUDDY Reader 36 supplies its inherited slot 34 probe
to enumerate valid slice extensions through seven 4,096-bit indexes.
Building the indexes still costs work. Learned scanning used 1,685
group requests, singleton 28,672, binary 1,331 and doubling 1,175.
All recovered identical sets. No weights changed. The fast replay uses
direct sets and gets the same first answer.

## Why nine bits fail

Let $K$ be the kernel of the concatenated four shift matrices on 16
bits. A forbidden word has a minimal dependence among its nonzero slots.
Drop an occupied anchor slot. The other occupied slots are independent,
so extend them to a basis $v_j$ on the remaining four positions. For each
subset of those positions form $x=\bigoplus v_j$ and
$r=\bigoplus A_jv_j$ over the subset. Toggling position $j$ cancels its
own readout. Toggling all originally occupied non-anchor positions together
cancels the anchor if the word lies in $K$. The target is true exactly
once. This proves necessity. [classify.py](classify.py) checks the
compiled mask against the rank test on all 65,536 words.

1. For $s\leq10$, $K$ contains a six-space even if the shifts have
   deficient rank. Fix the last slot to zero. Its intersection with
   that six-space has dimension at least two. The 24,500 allowable
   starting planes fall into seven orbits under symmetries fixing that
   slot. [generator.py](generator.py) tries every larger zero section,
   every possible last-slot image and every compatible lift of a basis.
   Binary least representatives clear the pivot bits. This is a linear
   complement, so adding a direction tests an entire new coset.
2. The seven searches give 192, 0, 32, 160, 8, 4 and 0 six-spaces.
   All 396 lie in one orbit of 33,600 labeled kernels under changes of
   input basis and permutations of the five slots. Readouts transfer
   by relabeling the register, re-centering the zero shift and translating
   the transformed input to keep the target at all ones. Each input
   translation is absorbed by a constant shift of each readout table.
3. None of the 405,108 possible one-direction extensions of those
   representatives survives. The rank profile explains why. In any
   hypothetical seven-space, take a six-dimensional hyperplane. Four
   projections already have rank four, so on **every** hyperplane those
   four have rank at least three. The remaining projection must therefore
   have rank two on every hyperplane. If its ambient rank is two, take the
   preimage of a line to get rank one. If it is three, extend three
   independent image lifts to a hyperplane to get rank three. Both
   contradict the profile.
4. [exclude.cpp](exclude.cpp) starts independently at seven dimensions.
   It tests proper zero subsums, enumerates 119,040 three-spaces in the
   slice and reduces them to 33 representatives using only input row
   additions. It grows cosets in increasing pivot order without choosing
   a projected image. It detects 54 six-space extensions in this
   different enumeration and zero seven-spaces. Thus $s\leq9$ fails.

## The actual query circuit

[machine.py](machine.py) builds six fixed permutations on a ten-bit loan
and six initially clean bits, each with an output toggle. Five intervening
calls XOR the ten-bit input into the dirty register. No gate receives the
input directly. Saving the original high bits allows the first query to
reveal the high input bits. On the inactive branch the second query
restores the loan to cancel the initial readout. Both branches undo the
clean register at the last query.

All 393,216 gate states passed the permutation test. All 2,097,152
combinations of input, loan and starting output produced the correct
AND toggle and restored the loan and clean bits. Dropping the first
readout causes 491,520 errors. Omitting the last query breaks restoration
in 2,095,104 cases. [ten.holo](ten.holo) contains the evidence, costs,
polynomials, gates' construction matrices, hashes and checks.

This settles the finite shift problem. Arbitrary nonlinear addressing,
other query counts, asymptotic scaling and autonomous invention of the
solver remain open.

## Replay

Run from this folder. The quick path uses Python's standard library and
the pinned sibling source. The full path uses the lab Python environment,
Lean 4.35, g++ and the launcher's managed disk Scratch in TMPDIR.

```sh
python3 -B run.py find
python -B run.py check
```

carrier: catalytic_tape
geometry: kernels of four binary shifts under five-slot symmetry
tape-native loop: borrow ten bits, apply five queries, extract the toggle, uncompute and compare all loan bytes
repro: python -B run.py check
hardware dependency: none
