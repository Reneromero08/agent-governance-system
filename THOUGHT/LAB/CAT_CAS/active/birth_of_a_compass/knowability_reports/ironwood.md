# Ironwood · what a sign can certify

FRAME: readout
OFF-FRAME: sign identification in the learned adapter coordinates with exact and approximate actuation
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error ironwood.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate a falsification experiment from a learned calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical certification on a finite grid only, no hardware or deployment claim

Research-Gate: diagnostic theory after compass-counterfactual/082. No optimization or promotion. [Protocol](IRONWOOD_THEORY.md) frozen locally at SHA-256 `301d727045da8adabcea720ce44a7cfbdc339975950fa4b48be0d1045031a908` before implementation. The general conjecture failed.

**The jump from a third pulse to a fourth changes which discoveries can share evidence.** With three pulses per test, certifying a common linear response on some grids costs strictly more than the number of unknown ordinates. With four slots and four pulses, that number suffices for every grid built by addition. At Hickory's five slots and eight consecutive levels, three pulses already suffice for 40 one-bit tests with perfect actuation. Recompiling from the [learned record](hickory.holo) misses **all 40** exact cancellations. A separate approximate certificate below uses deliberate margins and 163 signs. No new sign readings were collected.

[Command generator and exact audit](ironwood.py) · [Counterexample](ironwood_fork.py) · [Uniform error bound](ironwood_box.py) · [Lean](Ironwood.lean) · [FormalGen](ironwood_proof.py)

## What must an experiment show?

[Hickory](hickory.md) supplies a model for independently setting signed contributions at n optimizer steps. Each command starts from reset. Consider extra continuous, strictly increasing odd responses fᵢ acting on those contributions before the final sum. One bit says whether this sum is positive. The nominal branch has fᵢ(t) = t. Our question is whether every model agreeing with that branch is a common positive multiple of identity on m specified positive levels at every slot. We make no prediction between levels. Exact scaling is unobservable from signs alone. All levels lie strictly inside every slot's reachable interval. Choose the first as unit. Each next level is the sum of two earlier levels, possibly equal.

Write x for the N = nm sampled ordinates, v for their nominal values and A for the matrix of signed tests. Each row can use a slot only once. For a nominal tie, a false bit gives Ax ≤ 0 on that row. A strict answer constrains a neighborhood but leaves arbitrarily small changes possible. So an exact certificate needs ties whose one-sided inequalities pin the ray. This distinction also applies to an adaptive strategy on the nominal transcript.

**Lower bound, even with recompilation.** Keep every off-grid response fixed, including any earlier finite archive disjoint from the grid. Perturb the N ordinates and interpolate piecewise linearly through all sampled points, extending oddly. Sufficiently small changes preserve strict increase and every strict answer. Fewer than N tied bits cannot force proportionality. If the projected row rank is below N−1, the kernel has a nonradial direction. Otherwise the N−1 rows are independent and have a direction making all inequalities strict, hence an open set of alternatives. This proof allows arbitrary arity. The archive condition matters. Previous exact cancellations on these coordinates can supply some of the necessary constraints.

**Online price.** If the previous grid is already certified, adding a new level costs n+1 more bits in the same model, assuming no earlier observations at the new level. Fix the old scale. At most n active inequalities on n free values leave a nonzero kernel or a strict feasible direction. Conversely a chain of n−1 comparisons passes through all new ordinates. Bound its first from below and last from above by the same sum of two certified levels, using distinct slots in each test. All must coincide. Costs total n+(m−1)(n+1) when certifying every prefix separately. The conjecture of n further bits fails. For two slots any common monotone odd distortion preserves all signs. With three slots and the menu 1,3 only, no three-term tie links the levels. Common small changes of the second level survive every menu test.

## How to reuse a comparison

Start with an oriented cycle through the n unit ordinates. Its rows sum to zero and equality has exactly the common unit solution up to scale. Replace a row A−B by

    A + Z − X₁,  X₁ − X₂,  …,  Xₙ₋₁ − Xₙ,  Xₙ − Z − B.

A and B are in distinct slots at the same level. Z is an existing ordinate in a third slot. The X values occupy all slots at the new sum level, starting in B's slot and ending in A's. Each test is legal. The new rows sum to the old row, so the total remains zero. Nonpositive replies force equality on every row. Summing the chain recovers the old equality. The new equalities then determine every X. This adds n rows, yielding N tests. Testing N−1 independent equalities in both orientations spends 2(N−1) bits. A fixed analytic constructor matches the N-bit design. The advantage over testing both ways requires no learning.

For consecutive levels every surviving pair has an available offset. For powers of two use a pair at the latest level again. In general each expansion consumes one pair and produces n−1 pairs at the child. The supply can run out. The emitter searches for an offset in a dictionary and stops if no pair qualifies. In the 40-row case it inspects seven pairs, emits 26 pairs and 14 triples, and needs 94 nonzero pulses or 200 steps including zero slots. Its simple list implementation copies the growing schedule at each insertion. The independent dense matrix checker uses cubic arithmetic and quadratic storage. These are verification costs, separate from the sign budget.

## A family where three pulses cost more

Take n = 3, r = 16, B = 4r². Build the powers of two through B. For s = 1 and r extend B to B+3is for i from 1 through r−1, adding s then 2s at each step and retaining the intermediate point. These 70 different core levels include both progressions. Add every tip

    2B + 3(i+rj),  0 ≤ i,j < r.

Each is a sum of two core levels. Rescale everything to fit the interior. No level is divisible by three, every tip difference is divisible by three, and twice the smallest tip exceeds the largest level. Thus no balanced test of arity at most three on this grid can mention two distinct tips. Fix all but one tip. The online lower bound requires four ties involving that tip. So 256 tips require at least 1,024 bits on grid, beyond N = 978. The count is a lower bound on the grid menu. The initial hand count double-counted B+16. The arithmetic checker caught this and now counts the union.

Even with auxiliary off-grid commands and **empty** prior evidence, N bits cannot suffice here. Include every new ordinate in the perturbation space. Every linear functional on the grid annihilating the nominal ray must vanish on the cone of feasible local perturbations. Thus the active rows span that (N−1)-dimensional space of grid functionals, extended by zeros elsewhere. They cannot be independent, since independent rows allow strict inequalities simultaneously. With at most N rows their span is exactly that space. So all active rows must use only grid ordinates. The grid contradiction applies. This argument excludes N even with auxiliary levels, without claiming the 1,024 bound for those commands.

The same obstruction scales. Take r an arbitrarily large power of four. Then B and r are 1 mod 3, and the same argument uses O(r+log r) core levels and r² tips. For fixed n ≥ 3 and three-pulse **grid** tests the ratio of worst-case cost to N approaches 1+1/n by the tip bound and the online construction.

**Four pulses restore the lower bound for n ≥ 4.** This deduction follows the failed conjecture. Reserve one distinct row of length at most three per level with a designated occurrence of that level. Initially reserve a unit pair. To insert the sum of levels a and z, write a's reserved row as σA + R, where σ is ±1 and R has at most two terms. Put Z at level z in a slot unused by the row. Replace the row by

    σ(A+Z−X₁),  σ(X₁−X₂),  …,  σ(Xₙ₋₁−Xₙ),  σ(Xₙ−Z) + R.

Place the last X in A's slot and the first in a slot different from A and Z. The last row uses at most four slots. Reserve the first triple for a and one internal pair for the new level. Other reservations survive. Summation and equality recover the earlier row and fix the new level, exactly as before. No branching pattern can exhaust this supply. This is a hand proof. The preregistered executable retains its three-pulse restriction.

## What the archive actually supports

The exact checker constructs an anchored integer matrix W with first row zero and AW = NI−11ᵀ. It verifies this identity by direct multiplication. Adding a small positive multiple of column j to the nominal ordinates gives a strictly positive answer on test j and strictly negative sums on the rest. This survives omission or reversal of that single test. It survives the entire old archive by choosing the change smaller than the available gaps. The original checker incorrectly demanded unit intermediate pivots and halted. Fraction-free elimination with the same fixed rows completed. Across both grids, n in {3,5,8} and m from 1 to 12, the 72 certificates cover 2,496 deletions and 2,496 reversals, with 66 extensions. The complete suite took about 0.84 process CPU seconds on this run.

For Hickory's source we keep all 2,019 earlier commands. Every local amplitude of these commands lies over 7.44 × 10⁻⁵ from the grid j/32, 1 ≤ j ≤ 8. The other stations can stay unchanged under the station-specific response class. This argument preserves even the old numerical source responses. It makes no claim of a single shared distortion across stations.

Recompilation recovers the same learned coefficients from the old cuts. The sealed prefix model determines the inverse commands, using the negative gradient sign for positive contributions. The verifier reconstructs the true square recurrence in rational arithmetic and encloses square roots to width 2⁻¹¹². Among 40 planned zero sums, 22 are positive and 18 negative. Absolute imbalances range from at least 2.04 × 10⁻¹⁴ to below 9.60 × 10⁻¹³. **Even perfect reading of those compiled commands cannot certify the exact ray.** These signs are enclosures of the mathematical source given rounded inputs. They are not new PyTorch observations.

## A certificate with room for error

Assume exact final comparison, exact inactive zeros and coordinate error at most e on every active pulse **before** the unknown response acts. No bound on the response derivative is required. Set U = 1/32, e = 10⁻¹², choose four reference slots including slot zero and let F = f₀(U). The following is a conditional design derived after the precision failure.

1. For each of the 40 rows, move every signed target toward positive infinity by e. Each actual signed input is now at least its target and at most 2e greater. On an unused reference slot command −9e. Its absolute size lies between 8e and 10e. The nominal sum is strictly negative, even with worst-case errors. A nonpositive answer bounds the original row by the response of that slot at 10e.
2. Write b₀ = 10e and bⱼ₊₁ = 2bⱼ + 8e. At each of 30 scales, query two positive terms bⱼ and one negative term −bⱼ₊₁, again shifting each by +e. Use four cyclic rotations of three consecutive distinct reference slots. Every nominal sum stays strictly negative. Four nonpositive replies imply 2Sⱼ ≤ Sⱼ₊₁ by monotonicity and addition, where S is the sum of the four responses at that level.
3. Since b₃₀ = (18 × 2³⁰ − 8)e is below U−4e, three similarly shifted comparisons certify the other three top ordinates are bounded by F. The anchor itself obeys this by monotonicity. All 163 nonpositive bits together imply Ax ≤ δ1 with δ = 4F / 2³⁰. A positive bit refutes the nominal package of response and error assumptions. It need not identify which assumption failed.

To convert this to an error bound let y = Ax and p = (δ1−y)/(Nδ). These are nonnegative weights summing to one because the rows sum to zero. AW = NI−11ᵀ implies A(x+δWp) = 0. The anchor of W is zero. Thus x differs from the equally scaled nominal vector by at most δ times the largest absolute entry of W. That entry is 194 for this design, giving an absolute bound of **7.23 × 10⁻⁷ F** per ordinate. This is a sufficient cost. No optimality is claimed for the approximate certificate.

**Does this precision assumption hold?** In real arithmetic it holds on the entire archived source box using the fitted coefficients, even beyond the 40 nominal commands. Let E be the ratio of true to fitted normalized square histories, initially 1. For a new requested ordinate t let q = t² / Ĉ and use the exact inverse of the fitted map. The new ratio is

    E′ = E(1−D̂q) + Dq,    actual / requested = sqrt(C / (Ĉ E′)).

The second expression extends by continuity at zero. Evaluate the first at rectangle endpoints for E and 0 ≤ q ≤ (1/4+e)²/Ĉ at each slot. The [uniform checker](ironwood_box.py) encloses the square roots and proves worst coordinate error below 9.78 × 10⁻¹³. This uses the hidden source for verification only. It excludes further rounding in the inverse and physical readout. A portable learner still needs its own justified error budget. The 163 commands have not been acquired or optimized.

## Which calibration can the instrument ever check?

There is a stronger obstruction than finite precision if the source is unknown. Write a signed contribution as tᵢ = √Cᵢ gᵢ / √Hᵢ, ignoring the overall descent sign. Choose any positive slot scales aᵢ with a₀ = 1. Replace Cᵢ by Cᵢ/aᵢ² and fᵢ(u) by fᵢ(aᵢu). Every term and every observation, including exact terminal weights on every possible command, stays unchanged. The history H depends only on D and the gradients. With unequal scales a common response slope can become unequal. Even the final D can be absorbed locally into the final response by an odd change of variable, since it influences no later slot.

Therefore an untrusted instrument cannot certify the separate physical gains and response law by collecting more signs of this kind. The grid theorem fixes the coordinates first. A viable autonomous target is the part of the dynamics that survives this ambiguity. An earlier D changes how much a pulse suppresses a later one. For i < j let Bᵢⱼ(x) be the raw j magnitude balancing raw i magnitude x, and let Uᵢ be the isolated monotone response, including its gain and its own square update. Then, wherever defined,

    Bᵢⱼ(x) / √(1 + Dᵢ x²) = Uⱼ⁻¹(Uᵢ(x)).

Hence after division by the candidate history factor these maps must compose along every increasing triple of slots. Comparing a direct balance to a two-edge route cancels the unknown response functions. This is a necessary consistency test. No finite-precision identifiability or learner discovery of this test is claimed here.

## Attribution and replay

Compass selected the earlier coordinates and prefix expression from a supplied grammar. I supplied the hypothesis class, the row replacement rule and the margin construction. The analytic baseline can produce the same designs from the same evidence. The result is a test for what an autonomous generator would have to accomplish. It adds zero verified autonomous stages.

Run REPRO here. Substitute `ironwood_fork.py` for the counterexample, `ironwood_box.py` for the uniform bound and `ironwood_proof.py` for FormalGen. The [six kernel checks](Ironwood.lean) cover integer additive steps and budget arithmetic. The general real-variable results, lower bounds, four-slot construction and approximate certificate are hand arguments. No hardware dependency.
