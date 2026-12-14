# When does a third reading reveal a contradiction?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch

**Binding asks whether two readings belong to the same object.**
It can fail even when each individual measurement is accurate.
A second issue arises even after binding succeeds. Each pair of
observations can fit the exact same row association while all three
together are impossible. We found one example in the Gaussian prime
data and checked its decisive inequalities in Lean.

![Pairwise overlap without a common point and the cost of rounding](GEOMETRY237.png)

### The three-way contradiction

The [retrospective scan](helly237.py) considered all 56 triples of
the eight [registered mixed settings](bound236.json) on the earlier
96 replay triples and 192 additional character triples, nominally
and at the prescribed stress shift. There were 32,256 overlapping
comparisons. Exactly one met the following condition. With one
discrete association, including the assignments of all three probe
lists, every pair must fit the reversed frame. No possible assignment
may fit the reversed frame with all three probes. These comparisons
are dependent. The search establishes existence. Its frequency is
not a held-out estimate.

It occurred in **Fresh 12**, zero based in the normal sample of
[the second 236 experiment](COMMON_PLAN236.md), settings 1, 2 and 6.
Those were measured as part of the full bank. The deployed two-probe
policy used different settings on that example. All three probes fit
the true direction. Only one base row assignment is possible in the
reversed direction. Each probe then has a single assignment. On its
first row consider $x=w_{2+i}-w_{2-i}$ and $y=w_{3+2i}-w_{3-2i}$,
in Alice's convention. Three of the resulting inequalities are

$$
\begin{aligned}
y-0.864501850484x &\ge -0.058662522924,\\
y+1.100263886242x &\le 0.056562518074,\\
y-17.666335250709x &\le -1.063060648366.
\end{aligned}
$$

| Pair | One feasible $(x,y)$ in the row box |
|---|---|
| 1 and 2 | $(.058,-.008)$ |
| 1 and 6 | $(.070,.010)$ |
| 2 and 6 | $(.060,-.050)$ |

The first two inequalities force $x\le .05864568933\ldots$
while the first and third force $x\ge .05977907895\ldots$.
There is a strict gap of 0.00113338962843. The
[Lean proofs](Future.lean) verify all three positive pair witnesses
with the full row box and both sides of each strip, and the negative
three-way result from the three displayed inequalities. The
[vertex calculation](helly237.json) covers both frames, all three
rows, interval projections and matching. A separate test enumerates
all $6^3$ permutations for the mixed lists.

Every individual strip clipped to the base rectangle has overlapping
projections with both other strips on both axes. Each family of
one-dimensional intervals therefore has a common point. The
coordinate box approximation would retain the false orientation
even with exact endpoint arithmetic. Keeping the slope of each
constraint fixes the problem.

This is the tight planar case of [Helly's theorem](https://homepages.math.uic.edu/~suk/helly.pdf#page=3).
For a fixed association, one row and convex constraints in the plane,
an empty intersection has a certificate of at most three constraints.
The example needs all three clipped strips. The theorem does not
give a three-question limit for an arbitrary disjunction of matches.
A short certificate after the fact need not be a sufficient online
memory.

### The precision experiment suggested by Neon

For the original two-probe records, hold the exact base boxes,
row permutations and admissible assignments fixed. Clip each of the
two strips by that row's rectangle separately. Project onto $x$.
When rounding, use $2^b$ equal bins on $[-4,4]$. Round the lower
endpoint down and the upper up, using the outermost bin for a
singleton at a domain edge. Each endpoint costs $b$ bits. Two
closed intervals meeting at just one point still count as compatible.
An already impossible discrete match stays impossible.

| Reversed frame eliminated | Exact gap in $x$, rounded for display | Bits each if both rounded | Bits for the old interval with new reading exact |
|---|---:|---:|---:|
| Fresh 75 | .007508713 | 11 | 10 |
| Faint 74 | .001495562 | 13 | 12 |
| Replay 38 | .000542714 | 14 | 11 |

The sweep out to 16 bits was extended after inspecting the three
gaps. Reversing which interval is kept exact gives the same
thresholds on these three cases. The necessary bit depth depends
on grid placement as well as gap size. The exact test is whether
the rounded upper endpoint on the left is strictly smaller than
the rounded lower endpoint on the right.

On the 192 new-to-236 nominal triples, rounding both endpoints of
both intervals gave 133 correct directions through 10 bits, 134 at
11 and 12 bits and 135 from 13 bits. With the incoming interval exact,
the steps were at 10 and 12 bits. All other answers were withheld.
Outward rounding cannot eliminate a true witness already present
in the original support. The [rate file](rate237.json) records every
bit depth. This counts bits per retained endpoint, excluding discrete
matches, the original coordinate observations and any other rows.

The earlier 9.49 ppm stress shifted the centers of log measurements
under the **same 10 ppm allowance**. It gave 84 and 46 correct at
every tested bit depth on the balanced and faint samples. Moving
centers can add or remove hypotheses. Outward rounding at fixed
centers only adds possibilities. The observations alone do not show
that stress and memory loss are equivalent.

### The algebra of a broken link

For rows $(u,0),(0,v),(-u,-v)$, cycle only the second coordinate
to obtain $(u,v),(0,-v),(-u,0)$. This is the reflected catalogue
in reverse order. A reader given only those displayed pairs cannot
distinguish the changed association in one frame from an intact
association in the other. [Future.cycle and Future.noDecoder](Future.lean)
check the identity and the collision argument. Zero-error abstention
is possible. Guaranteed recovery from those pairs is impossible.
The claim concerns the two scalar columns with untrusted links.
Additional raw channels can change the task.

Define distance by the minimum number of whole columns whose
associations must change, allowing a common row permutation for
free. Here the two distinct catalogues are at distance one. Adding
a third coordinate whose own multiset is asymmetric gives distance
two for the ideal pair of catalogues. The third column must disagree
under every common permutation, and one can align the first column
while the other two disagree. A distance of two can detect one such
change in the **exact** model. It need not identify the changed
column or correct it. If the third list repeats a symmetric feature,
even the distance increase is not automatic.

### Carry an invariant with the packet

Take two new zero-angle log magnitudes in a packet, at heights
$0$ and $2\pi/\log 2$. Their difference is invariant under reversal
of angular index. The $1+i$ factor sees phases $+1$ and $-1$, but
other primes contribute too. This is a composite tag. It does not
isolate a ramified coefficient. The common gain inside each pair
cancels. Gains need not agree across the x and y packets.

Take one tag with each column, costing **four extra magnitudes per
product**. The tag must move with its own payload. Independently
charge both tags for two log errors each, accepting differences up
to $4/99999$ plus outward tick rounding. Apply opposing 9.49 ppm
log shifts and keep every allowed permutation. This is a consistency
check, not cryptographic authentication. If all tags coincide, all
six pairings remain possible. If a fault can separate the tag from
its payload, the premise fails.

For comparison take the signed contrast at $4+i$ from the previous
21-pair [filter](instrument233.json) independently in both frames.
That costs 84 extra magnitudes per product. Keep x and y unchanged,
allow opposite perturbations in the new reports and test the same
cycle of y. An empty joint fit detects a fault. A diagnosis of one
unknown changed column requires its unordered list to fit and the
remaining two columns to fit together under the same direction.
Only one surviving location counts as localized.

| Group of 96 | Earlier wrong x,y calls | Unique tag repair | Signs after tag repair | Third prime alone | Three columns detect | Locate the bad column | Wrong if all links trusted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier replay | 89 | 96 | 89 | 94 | 89 | 87 | 1 |
| Fresh balanced | 87 | 96 | 87 | 94 | 88 | 84 | 0 |
| Fresh faint | 72 | 96 | 72 | 93 | 71 | 60 | 1 |

The tag eliminated all 89 earlier wrong associations, recovering
the correct links on all 96. Knowing the links still left seven
directions undetermined. The guarded single-fault direction counts
were 94, 94 and 93 with no errors, exactly the counts achieved by
the third prime alone. The experiment shows detection and localization
benefits without evidence of an extra direction gain over that control.
See [sealed reports](tag237.json) and [grades](grade237.json).

On [six reconstructed Picard levels](wave237.json) the zero-angle
tag was identical at recorded precision for each pair of mirror
lifts. All distinct levels were well separated. Of 220 three-row
subsets, all exposed the 3-cycle. Only 160 had a unique pairing.
The other $6\times10=60$ contained one complete mirror pair, so
swapping those two was invisible to this invariant. This is a
numerical result on a reused model catalogue. It is not an
observation of a physical singularity.

The [memory report](MEMORY237.md) gives the registration, complete
replay commands, bit counts, formal verification scope and limits.

carrier: catalytic_tape
geometry: a three-product catalogue as two independently sorted projection lists with bounded errors
tape-native loop: shuffle each visit, encode rank extrema, decode possible reports and verify against the underlying products
repro: bash ../compass_cpu.sh verify237.py --check
hardware dependency: none
