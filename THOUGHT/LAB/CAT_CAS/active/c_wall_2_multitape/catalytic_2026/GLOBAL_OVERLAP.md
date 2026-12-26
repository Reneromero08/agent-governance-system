# Can the same dirty tape serve all the cuts at once?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_overlap
CORE_TARGET: multi-cut communication for a deterministic multitape computation
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: counterexample to an inference about shared ports, no solver
Research-Gate: diagnostic answer to CatOS, no performance optimization
REPRO: python3 -B -W error global_overlap.py --check

## Fixed test

[CatOS 4.44](../../../../_refactor/handoffs/CATOS-20261226002359.md)
asks whether overlapping cuts force competition. Test one shared
register over three traversals of an arbitrary chain. Require the
leading dirty coefficient from [the return bound](GLOBAL_PORTS.md)
simultaneously on every cut, even varying just the two adjacent
blocks. Oppose this with a target having the same cut ranks and no
long-range interactions. Check if a change in one interaction breaks
the mechanism. Count scans, phases, address and controller costs,
restoration and clean competitors. The counterexample would fail
if it requires separate seeds, nonlinear lookup tables, precomputed
mixed products, a private register or superquadratic time.

One bounded theorem test. Exhaust all active inputs and seeds at
(blocks,dirty bits)=(2,1),(3,1),(4,1),(3,2). Independently check
both targets and every cut via mixed differences and sign rank.
Fresh tests at 5 and 9 blocks
with 3 and 5 bits respectively use all one-coordinate probes across
all block pairs, every starting tape, plus dense changing inputs.
Break the last undo. Stop on a counterexample, no schedule tuning.

## Result

**Individual cut ranks can all agree and still miss a factor of
m−1 in the dirty space needed across m blocks.** Here is an exact
criterion in a restricted dynamics. It explains when the same
bank can serve all cuts and when it cannot. It also gives a
counterexample to compulsory competition in general. It does
not impose the restricted dynamics on arbitrary simulators.

The [board reply](../../../../_refactor/handoffs/CATOS-20261226002359.md)
and the [CatOS Lean statements](../../birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v444_all_r_catalytic_spectral_and_telescoping.lean)
give a useful comparison. The even and odd spectral theorems bound
integer correlations. They agree on exponents with the [field-rank
proof](GLOBAL_PORTS.md) but do not formalize its all-field rank
statement. The flag theorem checks pack/unpack. It is not a proof
of the whole early-stopping reduction. This note uses neither as
an assumption.

### One bank, every boundary

All vector operations below are binary. Let block i hold four n-bit
words aᵢ,uᵢ,bᵢ,vᵢ. At the first block set b,v to zero, at the last
set a,u to zero. Define two bits

    F = XOR_{i<j}   (uᵢ·bⱼ XOR aᵢ·vⱼ)
    N = XOR_{j=i+1} (uᵢ·bⱼ XOR aᵢ·vⱼ).

On every contiguous cut the cross term in F pairs the two prefix
sums with the two suffix sums. N pairs just the neighboring blocks.
The rest of either answer is local to each side. Thus the sign
matrix on that cut has real rank exactly 2^(2n). Upper bound by
the number of possible prefix sums or adjacent pairs, allowing
local sign factors. For equality vary just the two adjacent blocks,
turn off all others and use the orthogonal inner product characters.

Start with any dirty n-bit z and one clean parity bit p=0. Perform
these local instructions on every block in each pass, in order.

| Sweep | Direction | Operations within block i |
|---|---|---|
| 1 | right | p XOR= uᵢ·z, then z XOR= aᵢ |
| 2 | left | z XOR= aᵢ, then p XOR= uᵢ·z, then z XOR= bᵢ, then p XOR= vᵢ·z |
| 3 | right | p XOR= vᵢ·z, then z XOR= bᵢ |

Between the two observations by uᵢ the net change is the XOR of
the bⱼ strictly to its right. Between the observations by vᵢ
it is the XOR of the aⱼ strictly to its left. Each shift is
undone exactly once. Hence the result is F, the bank is returned,
and the *same* d=n bits achieve the leading dirty coefficient
2d on every cut in the same three passes. This extends the
[paired shift](TEMPORAL_REUSE.md) to simultaneous sites.

### Which other interactions admit this schedule?

Specify the model to prevent a false generalization. Each block
has independent local data Xᵢ with a fixed baseline. Use r≥1
whole alternating sweeps, starting right. Every local operation
has the form

    p ← p XOR cᵢₜ(Xᵢ) XOR sᵢₜ(Xᵢ)·z
    z ← z XOR aᵢₜ(Xᵢ).

All local functions may be nonlinear in their input. There is no
feedback from p, other private state, or change of order. A sequence
of such operations inside a visit combines to one of this form.
Require a common bit and exact restoration for every starting z.
This is a representation question. Generating local maps uniformly
on a physical tape is a separate cost.

For any target, subtract its value at baseline and all single-block
terms by XOR. For each i<j define Mᵢⱼ on local input pairs by
the two-block mixed difference, all other inputs at baseline.
First require that the target is exactly the sum of these pair
terms and the removed local terms. Every protocol in the model has
this property by expanding its operations. An unaccounted higher
interaction is a failure.

Arrange the Mᵢⱼ as the strictly upper blocks of a partial matrix
with rows (i,x) and columns (j,y). Lower and diagonal blocks are
unconstrained. Write ρ for its minimum completion rank over GF(2).
Then the exact representation criterion is

    ρ ≤ 2 floor((r−1)/2) d.                                      (1)

**Necessity.** Write Δ for the change of a local vector from its
baseline value. For each i, Σₜ Δaᵢₜ=0 by restoration and Σₜ Δsᵢₜ=0
by independence of the answer from z. The sums here are XOR.
The only pair terms are a displacement seen by a later slope.
For i<j let Kₜₗ=1 if time t on i precedes time l on j. This means
t<l or t=l odd. For one dirty coordinate, suppressing input arguments,

    Mᵢⱼ = Δaᵢᵀ K Δsⱼ + Δsᵢᵀ K Δaⱼ.

In the second term the actual order uses the entrywise complement
of K. The all-ones contribution vanishes by the zero sums.
Crucially **the same K works for every i<j**. On zero-sum vectors
its bilinear rank is at most k=floor((r−1)/2). Columns 1 and 2
are the same prefix of length 1, columns 3 and 4 the prefix of
length 3, and so on. For odd r the last all-ones column vanishes
against the left vector. For even r the coefficients of the r/2
paired columns sum to zero. This leaves at most k terms in either
case. Apply the formula also to the unspecified blocks to complete
the whole matrix with rank at most 2kd.

**Sufficiency.** Naively merging successive triples could couple
distinct feature groups. Instead use the actual prefix matrix.
For h=1,…,k take the zero-sum vectors

    L_h = e_(2h−1) + e_(2h),     R_h = Σ_{j=h}^k (e_(2j)+e_(2j+1)).

Then K L_h=0 since paired columns agree. Also R_hᵀ K=0 since
every odd prefix meets the support of R_h in an even number of
positions. Finally K R_j is the interval from 2j to 2k+1, so
L_hᵀ K R_j = [h=j]. This last identity prevents interactions
between different feature groups.

Factor a completion into row and column features, padding to 2kd.
For each group h of 2d features read them at site i as words
(uᵢₕ,aᵢₕ) on the row side and (bᵢₕ,vᵢₕ) on the column side.
Subtract baseline features if needed. This preserves the specified
products since all their baseline rows and columns are zero.
Use displacements Σ_h (L_h aᵢₕ + R_h bᵢₕ) across the passes and
slopes Σ_h (L_h uᵢₕ + R_h vᵢₕ). The pair formula now gives exactly
the specified products. Any difference at a single site or constant
is corrected by a local c term. For k=0 only local terms remain.
This proves (1) including both parities and all seed values.

### Compute the invariant from cuts and gaps

Let Cᵢ be the rank of blocks with row index ≤i and column index >i.
Let Gᵢ be the same rank after dropping block row i. Then

    ρ = Σ_{i=1}^{m−1} (Cᵢ−Gᵢ).

Add block rows from top to bottom. Project onto columns >i.
The already chosen rows project to a space of dimension Gᵢ.
The new rows must add at least Cᵢ−Gᵢ dimensions. Conversely, lift
a basis of that quotient by choosing arbitrary free prefixes for
the necessary new rows. Complete each remaining row as a linear
combination of previous rows and those lifts matching its prescribed
suffix. Later stages only shorten the suffix. This attains every
increment at once. The formula is an algebraic characterization.
Constructing the matrices for arbitrary local alphabets may require
exponential storage. No free low-space factorization oracle follows.

For F, all Cᵢ=2n and all Gᵢ except the first equal 2n. Thus ρ=2n.
For N the same Cᵢ occur but **every Gᵢ is zero**, giving
ρ=2n(m−1). In particular at three sweeps F needs n dirty bits
and N needs n(m−1) in this model. The separate-bank construction
for N allocates a triple per edge on disjoint coordinates, all run
on the same three traversals. At d=n one may instead perform more
passes. For only three blocks, dropping the outer pair from F
doubles the simultaneous requirement while preserving both cut ranks.

### Cost and controls

On an ordinary multitape machine use symbols with four aligned
input tracks. A d=n bank head streams in the input direction,
rewinding within each block while the input head waits. Pass two
can operate one coordinate at a time. Local d-bit arrivals are never
copied. Input markers and a constant number of phases suffice, with
O(log(mn+2)) bits covering addresses, counters and control. Each
input coordinate is scanned three times, including two rereads.
The three passes use O(mn) steps and movement, 4mn single-bit
displacements and 4mn single-bit parity contributions before
omitting zero endpoint terms. Every operation has a local inverse.
Separate coordinates for the nearest-neighbor schedule can cost
O(m²n) steps with full bank rewinds, and n(m−1) dirty bits.
These are physical schedules for the explicit targets only.

The clean baseline needs **one n-bit register for either target**.
Going right, accumulate v against the preceding a prefix for F,
or just the preceding a word for N. Update by XOR for F, overwrite
for N. Going left, do the corresponding u against b calculation.
Reinitialize the clean word at the turn. Transport the answer to
the right if needed. Costs O(mn) steps and n+O(log(mn+2)) bits.
A one-coordinate-at-a-time scan trades O(mn²) movement for
O(log(mn+2)) bits. The loss for N is specific to the affine
restoring scheme. Overwriting a known clean word is a real escape.

### Replay

    python3 -B -W error global_overlap.py --check

[Program](global_overlap.py) · [Receipt](global_overlap.json).
Plan SHA-256 through “Stop on a counterexample, no schedule tuning.”
is b38710d6e02ea0f454c6c3774aed5a78367f3c12b11fb7c0ce5f8219e812bcf3.
The three-pass protocol matched direct pair sums on 640,960 seeded
runs, all with restoration. Suppressing final undo failed 359,128
returns. The code tests the two clean scans, character orthogonality,
and the cut and gap ranks on spanning inputs. It separately checks
the K identities on the displayed vectors at r=1 through 64. A padding bug initially
put the last block's data on its inactive tracks and failed the
negative control. A second check needed to distinguish the order of
the two tracks in a pair. Both were fixed and all cases rerun.

| Blocks | n | Rank of each adjacent sign table | ρ for F | ρ for N |
|---:|---:|---:|---:|---:|
| 2 | 1 | 4 | 2 | 2 |
| 3 | 1 | 4 | 2 | 4 |
| 4 | 1 | 4 | 2 | 6 |
| 3 | 2 | 16 | 4 | 8 |
| 5 | 3 | 64 | 6 | 24 |
| 9 | 5 | 1,024 | 10 | 80 |

**Stop.** Individual rank saturation does not require independent
banks. Joint compatibility, captured here by the missing middle
block in Gᵢ, is consequential. No general restriction on nonlinear
feedback, arbitrary schedules or unrestricted rereads follows.
The full [workspace goal](GLOBAL_CONSISTENCY_GOAL.md) stays active.

carrier: catalytic_tape
geometry: one chain with interdependent cross-block products
tape-native loop: observe and shift, cancel and shift, observe and restore
repro: python3 -B -W error global_overlap.py --check
hardware dependency: none
