# Degree four decides the four-bit five-shift problem

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, compare graded equations with arbitrary Boolean readouts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary linear shifts with four input bits
Date: 2026-12-16

**No counterexample survived.** For the model below, a homogeneous degree-four
solution exists exactly when unrestricted Boolean readouts exist. Every feasible
instance also has readouts of degree at most four. This is a computer-assisted
finite classification. Its scope is four input bits, five shifts and one AND
target. It does not settle the five-bit I7 problem or the general wall.

The simplest decision procedure is [plane_test.py](plane_test.py). After the
single-word exclusions, **21 types of two-dimensional subspace explain every
remaining failure**. The code takes the four shift matrices directly and
returns a word, a pair of words, or `None` for a feasible instance. It has no
third-party dependencies. The [results](results.json) and [protocol](PROTOCOL.md)
preserve the comparison with the [original study](../I6_GLUING_STRIKE.md).

## Eleven-bit experiment

The analysis fixed the census and three bases before scoring. Its manifest
includes every full-rank locally admissible eleven-bit class. Register changes
are absorbed in the quotient construction. Input and slot symmetries identify
equivalent kernels. These counts measure classes, with an additional count of
labeled kernels under those two symmetries.

| Eleven-bit population | Feasible | Impossible | Disagreements with D4 |
| --- | ---: | ---: | ---: |
| Reference draws and anchors after deduplication | 11 | 55 | 0 |
| Additional classes | 600 | 529 | 0 |
| All classes | 611 | 584 | 0 |
| Labeled kernels | 1,084,305,600 | 837,043,200 | 0 |

The original 64 draws had 55 rejections. Each orbit counted once gives
584/1,195 (48.9%). Weighting by labeled kernels gives 43.6%. The original
greedy generator samples a different distribution. Its 55/64 rate should
stay attached to its own draw procedure.

For each representative we compared the parent determinant construction
against an independent expansion of Boolean products. We checked the full
unrestricted C solver separately. A feasible certificate gives four tables
and the fifth follows from the zero input. We evaluate all 32,768 states.
For an impossible certificate we restore the eliminated zero-input equations
and check each of the five address parities explicitly.

## The coordinate experiment

A shear XORs a mask into the low eight bits for each selected high bit. The
controls stay fixed, so applying the same change twice restores the register.
All three studied bases preserve the first two identity blocks. Radius R
retains all inputs and those **starting registers** with weight at most R.
The shifted addresses still range over the entire table. A restricted
contradiction is sufficient to rule out the full system. A restricted solution
can miss a contradiction.

| Masks controlled by bits 8, 9, 10 | Radius 3 detections | Radius 4 detections | False positives |
| --- | ---: | ---: | ---: |
| 0, 0, 0 on canonical representatives | 162/584 | 584/584 | 0/611 |
| 3, 0, 0 | 154/584 | 584/584 | 0/611 |
| 173, 86, 213 | 6/584 | 584/584 | 0/611 |

At radius three, mask 3 gained 31 detections and lost 39. Radius four
succeeded in all three chosen bases on these representatives. Reaching a
canonical representative can also permute and re-center slots and change the
input basis. No claim about every register basis follows from these totals.

**Original miss.** In the published coordinates of `s11_053`, the first
contradiction occurs at radius five. The map
`v -> v ^ (3 if v & 256 else 0)` lowers that to four. The kernel contains
the pair `(2559,9537)`, in the same excluded plane class as A11,
represented by `(4388,2189)`. The shear preserves this obstruction.

We tried every nonzero low-byte mask on one control bit at a time. Radius
four detected 241/255, 240/255 and 224/255 for bits 8, 9 and 10 respectively.
That gives **705 rescues in 765 changes**. None succeeded at radius three.
D4 rejected the original and all 765 variants.

For a fixed control bit, composing masks a and b gives mask a XOR b. The
miss lists in [results.json](results.json) include identity in each family.
Mask 3 leaves 4, 4 and 8 starting masks undetected by both trials. There
are 87 masks for which the original trial plus a second trial with that
mask covers all 256 starts in each of the three one-control families.
The smallest mask among minimum-weight choices is **19**. This was selected
after the sweep. It relies on testing both bases and keeping the same control
bit. It has no guarantee for a general change of coordinates.

As a follow-up on the 64 original eleven-bit draws plus four anchors,
the original, mask 3 and mask 19 (control bit 8) detected 56, 57 and 57 of
57 impossible draws respectively. Each accepted all 11 feasible draws.
The original held-out result remains 27/28. The sweep and follow-up reuse
published cases.

## Extension to all effective ranks

For all four-bit inputs x and binary register values r require

```text
XOR over j=0..4 of f_j(r XOR A_j x) = x_0 x_1 x_2 x_3,    A_0 = 0.
```

The four matrices together give a map from a 16-dimensional binary vector
space. Its kernel K has dimension 16 minus the rank s. We can restrict to
the image of the map or extend a solution by ignoring complementary register
directions. Both operations are linear. They preserve the degree bound and
induce the corresponding maps on the leading degree. The rank therefore
suffices even for a wider physical register.

The eleven-bit comparison was the primary test. The extension below and
the plane classification were exploratory. The original study provided
the D4 template. No autonomous discovery of that template is claimed.

| Effective rank | Kernel dimension | Classes | Degree at most four witnesses | Unrestricted contradictions |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 6 | 1 | 1 | 0 |
| 11 | 5 | 1,195 | 611 | 584 |
| 12 | 4 | 46,190 | 37,100 | 9,090 |
| 13 | 3 | 7,052 | 3,879 | 3,173 |
| 14 | 2 | 157 | 136 | 21 |
| 15 | 1 | 4 | 4 | 0 |
| 16 | 0 | 1 | 1 | 0 |
| Total | | 54,600 | 41,732 | 12,868 |

Counts include the zero kernel. These classes account for 75,178,348,846
locally admissible labeled kernels. The 41,732 solutions were evaluated on
2,998,648,832 input/register states. Every rejection has a raw parity proof.
The rejected one-word cases outside this table are covered analytically below.

### Why the reduction covers the model

Write a kernel word as five slots `(u0,u1,u2,u3,u4)` with
`u0 = u1 XOR u2 XOR u3 XOR u4`. A forbidden word has nonzero slots whose
only dependence is their full sum. Choose one active slot as anchor.
The other active vectors are independent. Complete them to a basis of four
input directions, using the remaining non-anchor slots. For each subset
of those four directions, set x to their sum and r to the sum of the
corresponding shifted vectors. Toggling any non-anchor direction pairs
equal addresses at that slot. Toggling all active non-anchor directions
together pairs equal addresses at the anchor by the kernel equation.
The 16 inputs visit the target once. This contradicts unrestricted
solvability. It also contradicts D4 alone. After this linear substitution
a residual of degree below four has even parity over the four subset bits.
This uses the [original cube argument](../../../birth_of_a_compass/self_expanding_compass/learning_from_contradictions/REPORT.md).

Among the 65,535 nonzero words, 35,010 are forbidden and 30,525 survive.
[orbits.cpp](orbits.cpp) extends the zero space one dimension at a time.
A pivot-cleared vector represents each nonzero coset exactly once. Every
word in the added coset must pass the proper zero-subsum test. This property
passes to all subspaces. The search finds no dimension-seven survivor, so
none can exist in any higher dimension.

A slot permutation re-centers the matrices by adding the newly chosen zero
shift to every slot. The register substitution absorbs that shift. On kernel
words the added term vanishes because the five slots sum to zero. For a
common input change G choose `t = 15 XOR G(15)`. The affine bijection
`x -> Gx XOR t` fixes 15, so the target is unchanged. Absorb each constant
shift `A_j t` in its table. These changes preserve solvability and induce
invertible maps on the quotient of degree at most four by degree at most
three. Two surjections with the same kernel differ by a register isomorphism.

The group has 20,160 input changes and 120 slot permutations. For each
space select the largest represented word orbit, resolving ties by its
least word. Enumerate every action taking any word in that orbit to its
least word. Take the least row-reduced image. This visits precisely the
images containing that word, and every action sending the space to that
minimum has a unique preimage of the word. Its multiplicity is the stabilizer
size. Per child orbit of dimension d the total parent incidence mass must
equal the child mass times `2^d - 1`. [cover.py](cover.py) also enumerates
the reverse edges, tests a common relabeling of each representative and
checks quotient monotonicity.

### Why both logical directions were tested

[graded.cpp](graded.cpp) forms the squarefree Boolean coefficient equations
by multiplying the translated coordinate functions and applying the subset
transform. It eliminates the degree-four block first, then includes every
lower term. No D4 pass failed to extend. The final truth table evaluation
checks the actual readouts.

A D4 rejection by itself leaves open contributions from higher-degree
readouts. [lift.cpp](lift.cpp) starts with all input subsets at register
zero and adds equation cubes in increasing degree. Each correction has
a nonempty register mask, so it preserves the odd target parity. The final
check uses only raw selected rows and the original columns. Every address
in every slot must appear an even number of times. This rules out every
possible Boolean table, independent of its degree. A failed lift stops
the replay as unresolved.

### How the smaller test follows

If K contains a failing subspace P, a solution on the quotient by K would
compose with the quotient map to solve the system for P. Consequently every
failure contains an inclusion-minimal failure. We examined every hyperplane
of every surviving class. All minimal rejections have dimension two.
The 21 plane representatives expand to 10,620 ordered signatures under
slot permutations and the six choices of basis in a plane. This is a count
of signatures, not a count of distinct plane orbits. The first independent
letters in an ordered pair receive names 1, 2, 4, 8. The remaining names
record all linear relations, so equality is exactly common input-basis
equivalence. The standalone implementation was checked against every class.
The catalog was derived from this census and has the same finite scope.

## Replay

Use the repository Python from this directory on Linux, with GCC and G++
available. Pass a managed disk payload through `--scratch` or
`AGS_LAB_SCRATCH`. The programs build inside a new subdirectory of that
payload, leave the published files alone, and compare with [results.json](results.json).
The exact parent source hashes are pinned. The code uses Python 3.12 or later.

```sh
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$py" -B -W error check_planes.py --scratch "$AGS_LAB_SCRATCH"
"$py" -B -W error run.py --workers 4 --scratch "$AGS_LAB_SCRATCH"
```

The quick replay regenerates all 21 raw proofs, checks them in Python, rejects
two altered proofs per plane and solves each of their 63 proper lines. It
also tests re-centering, a changed input basis and a padded register.
For a partial replay, pass `census`, `classification`, `coordinates` or
`exact` to [run.py](run.py). In the paired counts, 0 means no detection
by radius four, 3 means detected by three and 4 means first detected at four.
The plane checker can run alone with just the Python standard library.

```python
from plane_test import obstruction

a = [[1, 2, 4, 8], [16, 32, 64, 128],
     [1024, 1792, 1536, 1279], [369, 577, 907, 488]]
print(obstruction(a))  # (2559, 9537)
```

## Next step

Test whether a five-bit counterexample requires a minimal subspace of
dimension three or more. Freeze its cases separately before scoring.

carrier: catalytic_tape
geometry: six binary shifts on five inputs, outside the present result
tape-native loop: shift the register, evaluate, undo the shift and verify restoration
repro: python -B check_planes.py --scratch "$AGS_LAB_SCRATCH"
hardware dependency: none
