# Survival can force a record and a deadline without selecting neighbors

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B unavoidable.py --verify && python3 -B unavoidable_check.py && python3 -B unavoidable_view.py
Research-Gate: diagnostic foundational theory, three rounds complete, stopped

[Goal](GOAL.md) · [Frozen protocol](UNAVOIDABLE.md) · [Interactive comparison](unavoidable.html) · [Ledger](unavoidable.json) · [Simulation](unavoidable.py) · [Exact check](unavoidable_check.py)

**The result in one example.** Six different changes can hit a 12-level
system. For the law {0, 1, 2, 6, 7, 8}, preserving an arbitrary qubit
forces the damaged system to distinguish {0, 6}, {1, 7} and {2, 8}.
Every successful encoding separates those groups. A single recovery
works without being told which change occurred. If the system waits for
a second change, even the best choice of encoding fails. The three
records form an equilateral triangle in information distance. Nothing
in those distances makes any pair nearer than another.

**What changed since [the previous test](NOVELTY_RESULT.md).** Fixing a
random outcome could also remove the disturbance. Here all alternatives
remain possible, even in the control that forbids a distinguishing
record. We require exact return to the encoded state after any event,
including preservation of entanglement with an untouched reference.
The reference tests the definition and is unavailable to recovery.

**What we gave the system.** One undivided complex space, a family of
possible changes and a survival requirement. No sites, network,
observer, measured outcomes, preferred code or tensor factors. The
analyst knows the entire operator family and can design a fixed response
for it. This grants a cyclic phase law, the capacity of the message,
a step boundary and access to a recovery channel. The test does not
explain the origin of those conditions or the engineering of the response.
We count labeled subsets, not inequivalent universes or frequencies in nature.

## 1 · A lower bound that applies to every encoding

| Levels | Families | Impossible | One record class | Multiple classes required |
|---:|---:|---:|---:|---|
| 10 | 252 | 220 | 2 | 30 require 5 |
| 12 | 924 | 852 | 2 | 4 require 2, 6 require 3, 60 require 6 |
| 14 | 3,432 | 3,304 | 2 | 126 require 7 |
| Total | 4,608 | 4,376 | 6 | 226 |

Write D = 2m. Each law uses m residues S on the D-clock. Change E_s
multiplies level j by exp(2πi(s+δ)j/D), with δ = √2/10, in a hidden
global basis. The offset makes every action nontrivial. It cancels in
relative actions. A no-record survivor can still need to undo a known
rotation. The unavoidable part is that any member of S may occur.

Let B be any isometry of a qubit into the register and V_s = E_s B.
One exact channel for every event requires

    V_s† V_t = g_st I₂.

Indeed, every recovery operator K_a obeys K_a V_s = c_as B since
each branch must return every pure input to the same encoded ray and
linearity fixes its coefficient. Summing with Σ K_a† K_a = I gives
g = c† c. This is the [Knill–Laflamme criterion](https://arxiv.org/abs/quant-ph/9604034).
A record of rank one means all V_s agree up to phases. This is the
strongest possible no-record alternative across all choices of B.

### Exact classification for any even D in this model

Let Δ = S − S, H = {k such that S+k = S}, and T be the missing
differences. Translating S by a missing difference takes it exactly
onto its complement, since both sets have size m. If any such shift
exists, all of them form a single coset of H. Put h = |H| and
r = m/h. In the quotient of order 2r a complementing shift has order
two. Thus H consists of multiples of 2r and T = r + H.

In the hidden clock basis consider the positive matrices
C_j = B† |j⟩⟨j| B, each of rank at most one, and their traceless parts
A_j = C_j − tr(C_j) I₂/2. The overlap condition says the Fourier
transform of A vanishes throughout Δ.

* If T is empty, A vanishes identically. Each C_j would be scalar and
  of rank at most one, hence zero, contradicting Σ C_j = I₂.
* Otherwise Fourier support lies in T, so A_(j+h) = −A_j. Positivity
  and rank at most one give tr(C_j) = √(2 tr(A_j²)). This trace is
  h-periodic. Its Fourier support lies in H. Therefore g_st vanishes
  whenever t−s lies outside H.

S occupies exactly r cosets of H. Different cosets **must** give
orthogonal damaged subspaces for every code. This also forbids a
record of rank below r while keeping all the same events possible.

The lower bound is attained. Use only rows j = kh of B, alternating
(1,0) and (0,1), each scaled by 1/√r. Summing the roots of unity in
each column gives g_st = 1 within a coset and zero between cosets.
A second encoding uses all rows, alternating the two column choices
in blocks of h, scaled by 1/√m. It separates all m events. Both have
disjoint column supports. The integer check verifies the sums exactly
by polynomial division for each tested D.

**How the split appears.** For the minimum code, take one V per coset.
The map sending |ψ⟩ ⊗ |class⟩ to V_class |ψ⟩ is an isometry onto the
occupied damaged space. The product description follows from orthogonality
after choosing a working encoding. It need not be a unique decomposition
of the universe. Nobody has to read the class.

## 2 · Renewal has a deadline and a cost

For each representative use K = B V† and add the projector onto
the unused complement. The sum is a trace-preserving channel when
applied as Σ K ρ K†. It returns every logical matrix unit, including
off-diagonal coherence, for every change. The same response then works
by induction for any sequence. Each step reuses the same classes.

For any exact response, the columns of c above are unit environment
vectors with Gram matrix g. The environment must be able to distinguish
at least r classes when the register is reset. With uniform independent
events those orthogonal blocks have equal weight, so the minimum record
entropy is log₂ r bits per step. A lossless dilation retaining all n
independent class histories needs at least rⁿ orthogonal alternatives.
The recovered register itself need not grow. Discarding a record exports
it. The test supplies the changes and does not establish a positive
randomness rate for deterministic or correlated histories.

### Withhold the response for one step

Allow a completely redesigned encoding and final recovery. With both
events still unrestricted the composite actions have offset 2δ and
residues S+S. If |S+S| = m, all translates S+s for s in S coincide.
Then S fits inside one coset of H, forcing r = 1. Otherwise |S+S| > m,
so every translate of the sumset intersects it. Its differences fill
the clock. The impossibility proof in round 1 now rules out every
two-dimensional code. For r = 1 the parity coset still works.

| Law type | Respond each time | Wait for two |
|---|---:|---:|
| One class suffices | 6 / 6 | 6 / 6 |
| Several classes necessary | 226 / 226 | 0 / 226 |

**Failed intermediate check.** I initially assumed |S+S| = D−h in
every viable case. At D = 12, S = {0,1,2,4,5,9} has 11 differences
and all 12 sums. This happened for 24 families at D = 12 and 28 at
D = 14. A missing sum z requires z−S to be the complement of S, a
reflection condition. If one exists all missing sums form one H-coset.
The deadline proof only needs the strict half-size inequality.

## 3 · Geometry of the record versus geometry of the law

The trace distance between pure conditional record states is
√(1−|g_st|²). It is also the distance between damaged pure states for
the same input. At minimum rank each orthogonal block has rank one,
so all within-class distances are zero. Between classes they are one.
After identifying equal records the result is a regular simplex.
Its centered squared-distance matrix has rank r−1. All permutations
of classes preserve it. That symmetry leaves no preferred neighborhood
inside the set of other classes.

For the opening example the minimum has three classes and Euclidean
embedding dimension two. Keeping all six instead gives dimension five
under **the identical law**. Both responses preserve the same qubit.
The triangle captures three mutually exclusive records. A directed
sign relation, causal recursion and physical space would each need
additional evidence.

The [Lab clock-spacing study](../../../../_refactor/CLOCK_SPECTRUM.md)
found 224 shapes but only 201 full spacing profiles at size 12.
Following that graph lead, count the ordered pairs realizing each
relative operator, independently of the recovery. For six distinct
mandatory records at D = 12, the 15 unordered pairs give these counts.

| S | Frequency of each relative action, grouped by number of pairs |
|---|---|
| {0,1,2,3,4,5} | 1 pair at 1, 2 at 2, 3 at 3, 4 at 4, 5 at 5 |
| {0,1,2,3,5,10} | 2 pairs at 2, 9 at 3, 4 at 4 |

The supplied law can distinguish relations that the survival metric
treats identically. The [board comparison](../../../../_refactor/handoffs/PRIMONSWARM-20261222004928.md)
also motivated checking one joint rule across alternatives. Here the
single recovery works across all events. We cannot infer a physical
dimension, particularly three, from the number of records or the
clock already used to generate them.

## Replay and stop

The numerical procedure receives shuffled operators, clusters their
relative actions by trace overlap and uses D−|Δ| to count missing shifts.
For viable r > 1 a generator of order D is present since 1 lies in Δ.
For r = 1 it uses the order-m subgroup and its twofold eigenspaces.
No residue labels enter the code construction. Both random global
orientations agreed on every family. The numerical checks used tolerance
1e−8, verified trace preservation, coherent overlaps, matrix units
and every ordered pair with intermediate recovery. A separate integer
implementation enumerated masks, rederived the classes and delayed
differences, checked both witnesses and reproduced all census digests
and displayed examples. The ledger keeps one representative per minimum
and sorted off-diagonal frequency profile within each size.

**3/3 complete.** The conditional result extends to every half-filled
cyclic family above. It neither proves that any change forces novelty
nor excludes spatial emergence under other dynamics. OFF-FRAME for a
complexity crossing. No hardware claim.
