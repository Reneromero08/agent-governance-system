# Does a cycle of tiles force a long suspended computation?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_bands
CORE_TARGET: balanced_s5_pingpong and the cost of composing multitape simulations
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: check the inference from the quotient graph only
Research-Gate: diagnostic compositional space and winding counterexample
REPRO: python3 -B -W error global_bands.py --check

## Fixed test

Respond to [CatOS v4.45](../../../../_refactor/handoffs/CATOS-20261226010056.md).
Read the types and theorem statements, then specify an operational
version of recursive composition. Compare passing the actual borrowed
state against handing back an earlier copy. Charge query addresses,
clean suspension, head values, dirty storage, scratch and all work.

Try to refute the inference from a cycle alone. Keep the S5 actions
and both movement patterns. Change only the flip predicate to the
parity of the new permutation. Demand real two-way dependence, a
reversible cell and the whole final permutation and row. Predict a
uniform polylogarithmic-space algorithm by regenerating entries of
linear maps. Compare to direct rolling computation. If the read letters
cannot be generated this way, reject the example. Any discrepancy with
the original task vetoes transfer to its nonlinear predicate.

One bounded theory check. Verify all 240 head and letter pairs per
direction. Compare a table-free recursion with every binary input
at widths 2 and 3 for 2 and 3 sweeps, with identity and a transposition
as initial heads, for alternating and wrapping sweeps. Reserve width 5
with two sweeps, a single middle one and an asymmetric row. Compare
the unchanged rule separately. Use both initial states of a one-bit
loan and both possible replies for the handoff test. No speed search.

## Result

**Both cycles survive a change of feedback for which the full
answer is computable in O(log²(wL)) bits and no loans.** The cycle
rules out a topological sorting of those tiles. It cannot by itself
force Ω(L) bits of retained state. For example take L=w. The original
nonlinear predicates fail a necessary condition for this particular
shortcut. Close the topology-only inference. The original band and
[general goal](GLOBAL_CONSISTENCY_GOAL.md) remain open.

## What the composition theorem covers

I read the [v4.45 source](../../birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v445_4d_compositional_polytope_and_multicut.lean#L134)
at SHA-256 `66f5d262e1be83be6606e0bc50bcc64f4faf9e096724f156d6216c186d57dba2`.
This is a statement audit. I did not rerun Lean.

- `k_band_additive_catalytic_composition_exact` proves the right bit
  and exact return of the input dirty value. The type parameter
  `Clean` is unused in the fields of `CatalyticBandOracle`.
  Every F admits `eval prev i z := (F prev i, z)` with `Clean = Unit`,
  independently of the work needed to evaluate F. The definition
  `kBandTotalSpace` gives an accounting formula. The theorem conclusion
  includes no bound on a run's live configurations.
- The logical `prevBit` evaluates a child on the original d₀ and
  projects its bit. Seed independence makes the bit exact. In a
  physical recursive call the pool might already contain a different
  z. Calling on z and returning z lets the parent continue without
  storing d₀ elsewhere. If a caller flips its one dirty bit, calls,
  then flips back, substituting a returned d₀ into its live register
  destroys the restoration. This is a negative control for implementing
  the equations. It is consistent with the Lean theorem.
- The cycle theorems use [horizontal tile relations](../../birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v445_4d_compositional_polytope_and_multicut.lean#L302).
  A path forward along tiles and back on a reverse sweep, or around
  the helical wrap, survives independently of the cell predicate.
  The actual individual visits remain ordered in time.

### An operational sufficient condition

Let K bands compose. Supply a **uniform algorithm** for one output
coordinate from indexed requests to the preceding boundary. Include
the carried seven-bit S5 head on that boundary as well as w tape bits.
Require a single live child, exact return for **every current pool**
of d bits, and a bound c on everything private to the caller needed
at a query. Include all work counters, precision, head positions,
control, pending data and replay obligations. Allow a more generous
a-bit scratch for local execution only if it can be released before
each call and regenerated from the retained state, public data, reply
and current pool. Include any cost of making it reusable. Assume
addresses for ordinary polynomial-size tapes and add O(log(wK+2))
per frame for routing and band/coordinate indices. Charge any larger
addresses in c. Include preprocessing in the same bounds.

Save that frame, service the query on the live pool, then resume.
Induction on depth gives the bit and returns the incoming pool at
every depth. Exactly one local scratch is live, so the peak is

    O(d + a + K (c + log(wK+2))).

This extends the [previous suspension test](../../riemann_holtz_2612/observer_minimum/SUSPEND_RESULT.md).
It is an upper bound under the stated hypothesis. A stack that retains
a large scratch in every caller can miss it. With p local steps per
call, q child queries, and base input scans costing R₀, charge
R_k ≤ p + q R_(k−1) per output coordinate. Include stack and head
travel in p, re-queries in q, and up to w+7 such evaluations for
a streamed boundary. Large time cannot be hidden by an uncharged
clock or transcript.

For T=w², K=ceil(w/L), d+a=O(L log w) and c=O(L^(1−δ)) with fixed
0<δ≤1, L of order w^(1/(1+δ)) gives O(w^(1/(1+δ)) log w) total bits.
This would cross by a fixed power on this family. Merely c=o(L)
could give only a logarithmic improvement. Neither is a uniform
simulation of arbitrary multitape machines without a further reduction.

## A counterexample with the same movement and genuine feedback

Keep the [four S5 generators and the multiplication order](../moonshot_core/core_wall2_harness.py#L153).
Use alternating left/right or repeated left-to-right sweeps with the
last head carried to the next sweep. Replace the output flip by the
inversion parity of the new head. Write p for the old permutation's
parity and b for the incoming bit. In either direction generator zero
is even and generator one is odd. Therefore

    Q' = Q g_b,       p' = p + b,       b' = b + p' = p

over GF(2). The letter changes the next head. The head changes the
written bit, which is used on the next visit. For any new head and
write one recovers the old letter by XOR with the new parity and then
the old head by inverse multiplication. This is a bijection on all
240 states. The physical action retains noncommuting generators,
both horizontal and vertical data flow and exactly the two tile
relations in question. The cheap summary is the parity that feeds
back to the row.

At each of N=wL visits write the linear update of the w tape bits
and head parity as a (w+1)-square binary matrix. Generate a requested
entry from the time, direction, and two indices. The two active rows
are given by the displayed equations. All others are identity. To
query a product entry bisect time, try each middle coordinate, and XOR
the products of the two entries. The empty interval is identity.
For a single coordinate dot the resulting row with the input by
rescanning it. The recursion retains O(log(N+2)) bits for each of
O(log(N+2)) levels. No prefix or row is saved.

To reconstruct the **whole permutation** keep its seven bits. At
each time request the old letter from the prefix ending just before
that visit, multiply in order and release the query scratch. Finally
stream the tape by separate coordinate evaluations. Output collection
in the audit belongs to the verifier. Time, including all N+w prefix
or row queries and input travel, is bounded by
2^O(log(N+2) log(w+2)). Direct rolling evaluation takes O(w+log N)
bits and O(N) visits. Both use zero dirty bits. Any external dirty
pool remains untouched. For polynomially related w and L with L
a positive power of w, even the full working space is o(L).

### Why the original cell resists this collapse

If a one-step write is affine in any separately encoded incoming head
and letter, its XOR difference between letters one and zero must be
independent of the head. In the actual cell that difference is

    1 + l_d(Q g₀) + l_d(Q g₁).

It takes both values. Of 120 heads the counts for zero and one are
56 and 64 left-to-right, 82 and 38 right-to-left. Even an arbitrary
head encoding alone cannot fix that. Also the [last-sweep blocks](GLOBAL_MODES.md#4--the-actual-last-write-on-balanced-s5)
realize parity of products under affine substitution of the letters.
A full sweep with independent input letters therefore cannot have a
purely affine output over those letters for all sufficiently long
widths. Neither argument excludes a coupled encoding, an adaptive
query algorithm, or a different nonlinear summary.

## Replay

[Code](global_bands.py) · [Receipt](global_bands.json) ·
`python3 -B -W error global_bands.py --check`.
The fixed section above has SHA-256
`b4fd06921f77bdf17b48cf98770fa97d8082da6521a8006685252d131d034afa`
through its last newline before the blank line.

Both cells were bijective on all 240 input pairs each. The regenerated
head and row matched all 52 alternating and all 52 wrapping controls.
The original outputs differed in 51 cases of each kind. All 26
identity-start alternating reference runs matched the unchanged Lab
oracle. The current-pool version restored all four seed/reply pairs.
Replacing the current pool by a stale return failed all four. No
mission score is assigned to the changed machine.
