# Are bits extra dimensions?

<!--
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, interpreting fixed-width changes of coordinates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: explanatory note only. The recursive B5 tuning stop remains in force.
-->

Yes. Each independent bit adds one dimension over the binary field $\mathbb{F}_2$.
An $n$-bit register is a vector in $\mathbb{F}_2^n$. Each coordinate can be
0 or 1, so the register has $2^n$ possible states.

| Bits | Geometry | Possible states |
|---:|:---|---:|
| 1 | Line segment | 2 |
| 2 | Square | 4 |
| 3 | Cube | 8 |
| 4 | Tesseract | 16 |
| 5 | 5-dimensional hypercube | 32 |
| 11 | 11-dimensional hypercube | 2,048 |
| 14 | 14-dimensional hypercube | 16,384 |
| 17 | 17-dimensional hypercube | 131,072 |

The states are the **vertices**. Draw an edge between states that differ
in one bit. For two bits, walking around the square gives
`00 → 01 → 11 → 10 → 00`. Adding a third bit makes two copies of that
square and connects corresponding vertices to form a cube.

## What can change without adding bits?

Take two bits $(a,b)$ and store $(a,a \oplus b)$, where $\oplus$ means XOR.
The move from `00` to `11` becomes a move from `00` to `10`. It now flips
one stored bit. The move from `00` to `10` goes the other way and costs two
flips. Applying the same transformation again recovers the original bits.

This change of basis preserves all four states. Whether it saves time depends
on which moves occur often and how much the conversion costs. A dirty bit
starts with an unknown value that the computation must restore. Changing
coordinates gives us no additional initialized storage.

## When a bit is a shadow

A binary readout can be a many-to-one view of a continuous state. Three
independent circular phases form a three-torus. Threshold each circle
into two halves and the eight regions have the adjacency graph of a cube.
The torus is a manifold. The cube is the polytope whose vertices and edges
describe these labels and single-bit moves. This construction does not
establish a physical origin for all bits.

Unlike the reversible XOR example, this readout can lose information
needed to predict the next word. See [Two points, one readout](TORUS_READOUT.md)
for a test, a control and the exact condition for prediction by bits alone.

## Three experiments

1. [Geometry Speed](geometry_speed/REPORT.md) compares ways to represent the
   same operations at fixed register width. It tests both changes of basis
   and grouping the phase bits together.
2. [Geometry Sequence](geometry_sequence/REPORT.md) keeps the grouped layout
   across a chain of QEMU operations so the chain pays for conversion only
   at its boundaries.
3. [Geometry Causal](geometry_causal/REPORT.md) tests whether the nonlinear
   operations affect the final answer at every recursive level. They did,
   but direct recursion still won every paired timing block and used a
   smaller frame. That finding [stopped further layout tuning](../../../../_research/gates/b5-recursive/001.stop.json).
