# Study 284. How arithmetic identifies an anonymous monitor

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify284.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover coefficient addresses using Hecke identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: anonymous signed monitor channels on the fixed archive

Research-Gate: diagnostic arithmetic binding on reused levels, no optimization or transfer claim

**The original five channels leave six answers. Two additional coefficient addresses give the Compass enough information to recover the wiring.** On this archive any two distinct pure calibration levels suffice under the stated model. This last statement follows from an inequality found after the frozen run. The actual deployment test used twelve calibration records and deliberately corrupted one.

![Arithmetic products and the reversal test](BIND284.png)

## What the reader knows

The main path has known addresses. On the protected monitor even the two new wires are anonymous. A single unknown permutation persists across the presentations and deployment. The reader knows the unordered address set, arithmetic, normalization, scale, signs, timing and the six-frame readout of [Study 283](STUDY283.md). It receives pure partner presentations without IDs, main readings, a coefficient catalogue, amplitude rankings or tagged pilots. If tagged pilots are available they can directly identify wires.

The [design](design284.py) used radius 25, the previous five addresses, and a supplied family of Hecke identities. It derived and [froze](frozen284.json) the checks at `40107e8b4` before scoring. The earlier selection of five addresses used all 76 levels. No bands, fits or independent populations were added.

## An address has a role in a relation

Write C(m) for the normalized real even coefficient of the pure partner in [280](STUDY280.md). Fold associates and conjugates into the closed octant. Let π = 1+i. Under the simple odd eigenline assumptions of [273](STUDY273.md), the operator Tπ preserves that line because its conjugate is associated. It commutes with the difference operator P producing the partner, so it acts by the same scalar x on Pψ/2. Taking coefficient 1 gives x = C(π). At index m the exact recurrence is

    x C(m) = C(πm) + [π divides m] C(m/π).

Consequently y = C(2,0) = x² − 1. For odd norm m, C(πm) = x C(m) and C(π²m) = y C(m). The second relation uses the lower term. This argument reaches the infinite Fourier series under the same assumptions and needs no simultaneous eigenvector for all split primes.

With just the five addresses, the square relation marks two roles. The remaining three can permute freely. Every row admitted exactly those six choices. Repetition cannot resolve a symmetry shared by the equations themselves.

For each odd-norm address (u,v) the search offered (u+v,u−v) and (2u,2v) when within radius. One added product leaves two indistinguishable targets. Two products on the same target leave the other two interchangeable. Marking two targets with the same multiplier still allows their entire pairs to exchange. Exactly two of six double additions had trivial symmetry. The first supplied

    C(13,13) = x C(13,0)
    C(18,4)  = y C(9,2).

The remaining channel is (11,10) by elimination. The other successful design replaces (13,13) by (21,1). Two additions are minimal in this menu. Other relations and other sensors are outside the claim.

## A rigid diagram can still give two answers

The [reader](verify284.py) tries all 5,040 permutations. It intersects the possible multiplier intervals for each product by sign, then asks whether any shared x can satisfy y = x² − 1. This is simultaneous feasibility for the three equations because the two products have disjoint remaining variables. Arithmetic uses integer ticks and rationals. A permutation of the input wires simply permutes the candidate list. The archive sweep works in canonical coordinates for scoring. The twelve-record trial actually scrambles the wires.

| Input to the test | Unique singles | Unique pairs | Shared wrong answer |
|---|---:|---:|---|
| Original five, enlarged boxes | 0/76 | 0/2,850 | Five wrong permutations on every row |
| Seven, original boxes | 73/76 | 2,849/2,850 | Reverse (9,2) and (18,4) on 53 and 62 |
| Seven, enlarged boxes | 72/76 | 2,849/2,850 | Same reversal |
| Seven, common physical reading under the model | At least 73/76 | All 2,850 by deduction | None across two distinct levels |

Every original assignment survived. In the enlarged boxes ID 49 also permits exchanging (9,2) with (13,13), and ID 57 permits exchanging (13,0) with (13,13). Those wrong answers occur once each. The first twelve had unique answers even with enlargement. The [audit](audit284.json) checks that all 70,300 triples uniquely intersect even with the looser boxes.

## Why two pure levels suffice

A working six-frame interval has diameter at most h = 0.00030 under the offset, drift, bounded 0.0001 noise and one arbitrary time model. The reader uses its midpoint with radius h/2. A competing assignment fitting those intervals must be within h of the true response at each wire. Expanding each archive interval by h therefore includes every candidate, but can let the two explanations pick **different** true values within a wide archive interval.

Here is the extra argument from the [audit](audit284.py). Write b = C(9,2), d = C(18,4) = yb. Swapping input and output demands that multiplication by y undoes itself on b. The residual from applying it twice is

    |b − yd| = |b| |1 − y²| = |b| x² |2 − x²|.

For a competing exact product d′ = y′b′, reversal requires |b−d′|, |d−b′| and |y−y′| each at most h. The triangle inequality through d′ and y′d then gives

    |b| |1 − y²| ≤ h (1 + |y| + h + |d|).

On ID 62 the left side is at least 0.00305328 and the right side at most 0.00094919. This removes the only repeated false permutation without changing the reader. On ID 53 the bound alone is inconclusive. The audit exhibits a point within its archive box obeying the exact equations. Negate b and d and exchange their addresses. The largest change is 0.000073281, inside ordinary frame error. Both explanations pass on one identical six-frame record. This is a counterexample for local responses. Existence of a second global automorphic wave with those values is unproved.

**The reusable invariant is the set of wrong assignments that can persist across presentations.** If each wrong answer can survive on at most s distinct honest levels, k distinct presentations with up to f arbitrary records suffice when k > s + 2f. The truth has at least k−f votes and a wrong answer at most s+f. Here s ≤ 1 for actual readings under the assumptions. Two distinct clean levels suffice, or four with one arbitrary record. This bound uses purity and distinct levels. The reader need not know their names.

## What survived deployment

The [planned replay](PLAN284.md) used the same 76 levels. Calibration scrambled all seven wires in order 3,4,1,6,5,2,0. Cycling the first record left the inverse 6,2,5,0,1,4,3 with 11 of 12 votes. The [score](score284.json) compares the recovered and known routes on every ordered pair at 1% replacement. Each working path had affine drift, bounded noise and a replaced frame. During deployment a whole address was also exchanged between the two explanations and then restored.

| Test | Correct |
|---|---:|
| Genuine mixtures accepted | 5,700/5,700 |
| Synchronized injections detected | 5,700/5,700 |
| Both decisions among the first twelve | 132/132 |
| Both decisions among the remaining 64 | 4,032/4,032 |
| Both decisions across the two groups | 1,536/1,536 |
| Genuine mixtures accepted after cycling five monitor labels | 0/5,700 |

The synthetic deployment uses midpoint inputs as in 283. At most one flag means genuine. Twelve injected trials retained only two flags after losing a witness. Calibration consumed 12 × 7 × 6 = 504 monitor scalars. The two-level bound would cost 84, or 168 for four presentations. Deployment still takes 60 scalars per case with selective access. This assumes the prior 80-scalar instrument design, archived inversions, common normalization and access to pure inputs. The two new channels are already in the 110 archived coefficients. No hardware or speed benchmark was run.

## Where correspondence fails

* **Mixed input.** With share w the square relation has residual w(1−w)(x₁−x₂)². The anchor alone excluded the true order on 2,787/2,850 equal mixtures using the original full intervals. Passing cannot prove purity, especially when x₁ = x₂.
* **A permanent fault throughout calibration.** Two wires read A,B. Let the second copy the first. In a competing wiring B,A let the first copy the second. Both report A,A for every possible presentation. The audit checks all 76. A bad record and a bad wire have different consequences. Identifying the faulty wire would need an intervention that affects the two copying explanations differently.
* **Scope.** The first twelve levels inherit the earlier wave arguments, the remaining 64 are conditional projections. The prior assumptions about the protected path still matter. An injector with access to that path can reproduce both records. The numerical successes are closed-archive diagnostics. No new Lean or spectral certificate is claimed.

Replay with `bash ../compass_cpu.sh SCRIPT --check` in this directory using managed disk Scratch, replacing SCRIPT with design284.py, verify284.py, audit284.py and plot284.py. The chart needs Pillow and DejaVu Sans.

Carrier: catalytic_tape
Geometry: permutations preserving a diagram of arithmetic identities
Tape-native loop: borrow monitor slots, infer their order, challenge and restore
Repro: bash ../compass_cpu.sh verify284.py --check
Hardware dependency: none
