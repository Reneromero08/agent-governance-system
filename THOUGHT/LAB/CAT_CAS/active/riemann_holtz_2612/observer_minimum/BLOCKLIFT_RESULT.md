# Where the square root enters, and what it would take to remove it

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: recursive_block_extension
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error blocklift_check.py --verify && python3 -B -W error blocklift_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 stays open.** The Lab's product equation is a cost
model under assumptions. There is no unrestricted space lower bound in
the argument. We can remove the demand to enumerate a whole Boolean
block for a particular extension. For the general simulation we still
owe a small-space block algorithm with few source probes, a way to
supply the field coordinates and a way to suspend its callers cheaply.

[Freeze feb8076dc](BLOCKLIFT.md) · [Derivations and tests](blocklift_check.py)
· [Independent checks](blocklift_audit.py) · [Receipt](blocklift_receipt.json)
· [Predecessor](../../../../_refactor/handoffs/KBQA-20261222054059.md).
Personal theory study. No hardware dependency or tuning.

## 1 · Audit the assumptions

The graph query for the exact phrase “square-root barrier” returned
no current match. Board and direct search located the
[Williams diagnosis](../../c_wall_2_multitape/catalytic_2026/wall2_williams/REPORT.md),
[multiscale argument](../../c_wall_2_multitape/catalytic_2026/wall2_williams_escape_leap/REPORT.md)
and [checkpoint comparison](../../c_wall_2_multitape/catalytic_2026/wall2_bennett_williams_checkpoint_tm_attack/REPORT.md).
The earlier [order result](RETIRE_RESULT.md) limits read-once algorithms.
This study permits arbitrary reaccess and asks for a single answer bit.

[Williams, §§3.2–3.3 and 5](https://arxiv.org/pdf/2502.17779) gives
an upper bound O(√(T log T)) via implicit Tree Evaluation. With
constant arity, a time block of scale B, a label of order B bits and
height of order T/B, the accounting is O(B + (T/B) log B) in the
relevant regime. Section 5 explicitly raises the issue of recursively
evaluating low-degree extensions. The [Cook–Mertz construction, §§4–5](https://iuuk.mff.cuni.cz/~iwmertz/papers/cm25.tree_evaluation_is_in_space_lognloglogn.pdf)
uses interpolation, field registers and encodings. The scalar tests
below do not replace their full register program.

### A conditional lower bound

Suppose a chain of H interfaces must cover T consecutive steps in
chunks of length at most B. Suppose also that some operation needs
at least cB simultaneously live bits and that another needs at least
dH simultaneously live bits, for fixed c,d > 0. Then

    BH ≥ T,    S ≥ max(cB,dH) ≥ √(cdT).

These peaks need not coincide. Variable lengths, reusing their memory
and removing a logarithmic label factor all preserve this implication.
The conclusion is about a *specified implementation contract*.

| Assumption | What actually follows | How it can fail |
|---|---|---|
| A chronological chain covers the work | H ≥ T/B | A composable summary may use another computation graph. A product of T permutations from a fixed group can be balanced to logarithmic depth. |
| Full block is available as a standalone state | Arbitrary B-bit blocks require at least B bits if every coordinate is independently recoverable without further input | A scalar question, structured data or a callable source can avoid standalone storage. |
| A pending path is kept explicitly | Independent binary labels across H levels take H bits if all must be recovered from the state | A fixed repeated path needs only a depth counter. A replay algorithm must still pay for replay. |
| All space charges are additive at peak | Simultaneity changes constants for these two bills | The maximum already forces the exponent. |
| Exact restoration forces a product of clean and borrowed bits | No such implication from restoration alone | A streaming parity computation needs one accumulator plus control and can leave arbitrary borrowed bits untouched. |

If a recoverable block has 2^B possibilities and d independent borrowed
bits must return exactly, a self-contained handoff must distinguish
2^(B+d) cases. This counting argument needs the stated recovery and
no side information. It does not apply automatically to decision
simulation. Likewise an O(B) upper bound is not an Ω(B) lower bound,
and O(H log B) is not proof of H independent obligations. The Lab
ledger's product shorthand must be read with these qualifications.
This also explains why a checkpoint model that starts with a
√T-sized configuration already pays the target exponent.

### What replaces the two costs?

Ignoring logarithms, charge B^a locally and B^c per active level.
For 0 ≤ c ≤ a ≤ 1, with a positive, minimize

    max(B^a, (T/B) B^c)    over 1 ≤ B ≤ T.
    B = T^(1/(1+a−c)),     S = T^(a/(1+a−c)).

A strict saving within this model requires **a+c < 1**. No such
conclusion follows about algorithms outside the model. Explicit
integer minimization used B=2^j, T=2^k, 0≤j≤k and 6≤k≤36. We round
each unit cost up. These are normalized costs, not benchmark bits.

| a | c | Power | Separate peaks at 2^36 | Simultaneous sum |
|---:|---:|---:|---:|---:|
| 1 | 0 | 1/2 | 262,144 | 524,288 |
| 1/2 | 0 | 1/3 | 4,096 | 7,841 |
| 1/2 | 1/2 | 1/2 | 262,144 | 524,288 |
| 1 | 1/2 | 2/3 | 16,777,216 | 32,120,832 |

The cube-root row is a conditional budget. The saving vanishes if a
parent at each level retains a square-root local evaluator during descent.
Simply substituting the bound recursively has another failure mode.

**Degree control.** The reversible Boolean map (u,v) ↦ (v,u XOR v)
cycles in three steps. Extend XOR as u+v−2uv. Without simplification
the two degrees follow (r,s) ↦ (s,r+s). The product is the unique
highest-degree term over odd characteristic. Exact diagonal polynomial
iteration over F_257 through depth 15 gave degrees (987,1597), though
the Boolean function is the identity of degree one. These are formal
degrees without reduction as finite-field functions. This shows a
failure of naive composition, not a minimum degree or a field-size
lower bound for all methods.

## 2 · A local escape by counting probes

**Bounded-probe extension lemma.** Suppose an exact deterministic
Boolean scalar computation uses at most s bits of configuration,
including control and addresses, and q≥1 probes to a read-only binary
argument. Assume effective bounds and uniform transitions. Count any
other changing input in the configuration or as probes. For a field
with f-bit elements and ordinary small-space arithmetic, one polynomial
extension has total degree at most q. With callable field coordinates
it is evaluable in

    O((s + f + log(q+1)) log(q+1)) bits

plus the peak of one coordinate provider. This combines a decision
tree expansion with [midpoint recursion](https://www.cl.cam.ac.uk/teaching/0607/Complexity/lecture11.pdf).
No claim of priority. The bound is for one invocation.

1. Collapse the deterministic work between queries. Stop a computation
   that leaves its space bound or repeats a configuration without a
   new probe, using a counter of O(s) bits for at most 2^s steps.
   Send malformed histories or excess queries to a rejecting sink.
   Pad halts by unit transitions. This totalizes behavior on branches
   that need not correspond to any actual input.
2. Replace a probe of i by two transitions weighted 1−zᵢ and zᵢ.
   If both end at the same configuration, add their weights. Each
   **occurrence** branches afresh. Its variable always has the same
   index. On a Boolean point only the genuine execution has weight
   one. Every other path has weight zero. Each path product has
   degree at most q. Summation preserves that bound.
3. Compute the q-step weight from start to accept by splitting the
   length in half, summing over middle configurations and evaluating
   the two halves consecutively. One frame holds endpoints, middle
   index, length, partial sum, first weight and control. No transition
   matrix is stored. For N configurations there are at most
   (2N)^ceil(log₂ q) unit calls per entry. Each might simulate up
   to 2^s deterministic steps and request a coordinate. This can be very slow.
   Repeating for multiple output bits multiplies work. Storing those
   answers all at once also adds the vector width.

A polynomial probe bound gives polynomial degree even with long silent
computation. A general space bound alone does not give that probe
bound. Repeating a test q times and accepting only all ones yields
z^q under this rule, though a single query suffices for the same
Boolean answer. Canonical multilinearity is sufficient, not required
for agreement on Boolean inputs. Changing the extension requires a
proof that the consumer allows it.

For a catalytic subroutine include all borrowed bits in s and specify
their initial values or charge access. Restoration on actual Boolean
executions does not guarantee it along inconsistent branches. The
weighted computation is ordinary arithmetic with private scratch.
We do not run a physical bank down different branches simultaneously.

**Adaptive test.** Read a, then b if a=0 or c if a=1, then a again.
Disagreement on a enters a trap. The canonical polynomial is
(1−a)b+ac. The rejecting completion gives (1−a)²b+a²c, with trap
weight 2a(1−a). All eight Boolean cases agreed. Across {0,1,2,3}³
the answers differed at 30 of 64 points and trap weight was nonzero
at 32. Ignoring the trap in the total mass fails at those 32 points.
The ten-state midpoint evaluator made 42,432 calls including 28,800
point reads and 21,120 products for the three terminals over this grid.
Explicit paths and independent formulas agreed. Off-cube behavior
must be defined even when the original program always halts.

## 3 · Transfer to destructive sweeps

Use the [existing cursor](REGEN_RESULT.md) to evaluate the terminal
head bits and first returned tape bit of two S5 sweeps. The first
outward scan ends at h. On the return, read the original coordinate
again, undo the corresponding left generator, recover its write from
the post-step head and feed it to the right step. The reconstructed
origin must be the identity. For fresh-read paths send origin failures
to the trap with scalar output zero.

**Independent identity.** Write L(x) for the first terminal head,
F(u) for one genuine two-sweep output bit and W(x) for the usual
product of field weights. The second word u unwinds from L(x) to
identity exactly when L(u)=L(x). In that case it produces F(u).
Thus the fresh extension is

    Σ_h (Σ_{x:L(x)=h} W(x)) (Σ_{u:L(u)=h} W(u) F(u)).

The valid mass is the sum of the squares of the first factors. This
explains both the degree bound 2w and why the result can differ from
ordinary interpolation. The audit computed this expression separately
from weighted transitions and explicit two-word enumeration.

On widths 1–6 every one of 126 Boolean inputs matched, and all 24
off-cube points differed from the canonical **output vector** and
had nonzero trap weight. Replacing the inverse by the forward generator
changed the answer or trap on 120 Boolean inputs. These tests used
F_257. No interpolation at degree 1,597 was performed.

**Direct challenge.** The audit also computed the canonical extension
without holding a tape row. Guess each of 120 final heads in turn.
Advance the two heads using the [folded rule](BUNDLE_RESULT.md) with
one shared source word, weighting each bit once. Remember the first
returned bit. Retain only equal heads at the turn. Each Boolean word
has exactly one consistent final head, so this sum is canonical.
Both methods can therefore stream this fixed pair in logarithmic
workspace for fixed field size. The direct method can have much
larger constants. There is no demonstrated catalytic advantage.

For the fresh weighted recurrence a dense implementation uses two
layers of at most 120² field entries plus O(120) setup and scalar
registers. It reads 2w coordinates with broadcast per column and
processes at most 2w(120+120²) weighted edges. The canonical fold
can use two layers of 2·120² entries per guess and 120w coordinate
reads. The actual checkers use sparse dictionaries, explicit words
and oracle arrays for validation. These dense bounds are algorithmic
estimates, not measured Python heap. Neither method receives a free
table of input-dependent answers.

### Does it scale to the core?

Four fresh Boolean inputs at each size passed the two-sweep projection
and complete balanced head and tape checks. The full-width comparison
uses the prior cursor, not a claim of running the huge midpoint sum.
The immutable harness again pruned that cursor. T=w², even w.

| w | Full cursor input probes | Cursor bits | Direct bits |
|---:|---:|---:|---:|
| 8 | 72 | 148 | 64 |
| 16 | 272 | 210 | 78 |
| 32 | 1,056 | 328 | 100 |
| 64 | 4,160 | 558 | 138 |
| 128 | 16,512 | 1,012 | 208 |

The cursor makes w+1 passes for ordered output and uses
7w+6 bit_length(w)+68 bits. At 128 it executes 1,073,152 layer
updates against 16,384 direct. Direct includes control, w+6 bit_length(w)+32,
versus w+7 in the bare harness. Both use zero dirty bits. For each
coordinate the lemma applies with q=w(w+1) and a rejecting sink for
failed turn checks. Its degree guarantee at width 128 would need a
larger field for generic univariate interpolation than the small test field. The balanced
cursor already has Θ(w) live bits before midpoint overhead.

### What remains after removing assumptions?

For a B-step block a uniform simulator with soft-O(√B) configuration
and polynomially many argument reads would yield a scalar extension
with soft-O(√B) space and polynomial degree, assuming cheap indexed
point access and logarithmic field words. This is conditional.
A large field point stored explicitly, a B-bit child label, a path
of separately materialized guesses, or a suspended local evaluator
per level can consume the saving. One must also account for the
packed alphabet and interpolations in the actual outer algorithm.
The lemma neither supplies that implementation nor bounds the probes
of the general Williams simulator by a polynomial.

**Stop at three.** The diagnostic for any proposed recursion is now
specific. Exhibit the coordinate provider at a nested call. Charge
the suspended state while that provider runs, how often it is called
and the degree of what it returns. An upper bound for one Boolean
child alone cannot justify a smaller exponent. No general lower bound
or C-Wall 2 crossing follows.

Replay the two commands above here and run
`python3 -B -W error core_wall2_harness.py candidates/cand_s5_regen.py`
from moonshot_core for the unchanged Boolean control.

OFF-FRAME for a complexity crossing.
