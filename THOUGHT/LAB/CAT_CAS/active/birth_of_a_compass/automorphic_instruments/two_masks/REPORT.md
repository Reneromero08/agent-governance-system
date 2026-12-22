# Two erased primes recover a scale, but cannot authenticate the pairing

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recovery of a common scale from complementary prime erasures
OFF-FRAME: scalar reflection grammar, integer parameter bounds, critical-line access

Research-Gate: diagnostic theorem, finite falsification and a post-test binding check. No optimization. [Forecast](PLAN.md) · [Period proof](CLOCK.md) · [Source and audit](SOURCE.md) · [Results](audit.json) · [Lean](TwoMasks.lean).

**Two complex readings per observer identified the reflection scale and gamma shift in 54/54 matched cases.** Each observer alone had multiple answers. In 216 crossed pairings both entire measurement streams coincided with those of a third genuine wave. Global compatibility is a test of possible common origin. It does not certify actual common origin.

![A true pair of records from different sources agrees on another source](PAIRING.png)

## How to ask the missing prime a question

The [previous calculation](../blind_classes/RIGIDITY.md) used identical infinite depleted series. Here the values come directly from the critical line. One observer loses every multiple of 3, the other every multiple of 5. At prime p take readings a distance 2π/log p apart. Every hidden prime power has made a whole number of turns. Dividing two normalized complex phases cancels the hidden factor. What remains is the reflection scale D as a position on a circle, log D modulo log p.

The [two reader processes](observe.py) independently enumerate integer scales 1 through 1,000,000 and gamma shifts 0 through 12. They see their own masked complex values, at t=0.4 and one and two periods later. A third reading repeats the ratio and offers a shift test independent of the scale. The join sees only compatible scale and shift lists. No cross-feed of raw readings enters this decision.

| Decision on the masked critical line | Outcome |
|---|---|
| Lose 3, first two readings | 9–11 scales left, exact 3-power orbits |
| Lose 5, first two readings | 7–8 scales left, exact 5-power orbits |
| Repeat the same mask on both sides | Same ambiguity, no unique answers |
| Choose the smallest survivor on either side | 18/54 correct on each side |
| Intersect the two different lists | 54/54 unique and correct |
| Repeat with the next pair of readings | Same result, sharing the middle point |

This gives a finite answer to [The Final Polytope](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md) for the supplied reflection class. If a shared source is guaranteed, each side can recover the scale from its own orbit and the other side's exponent of the erased prime. A single bit in each direction suffices on this panel. [The audit](audit.py) tested this smaller exchange separately. It cannot by itself check whether the remaining factors match.

## What was supplied and what was recovered

The sources are mathematical cusp waves on three new imaginary quadratic fields, two angular orders each. For each base take all nine combinations of a copy at 3 and at 5, absent, added or subtracted independently. Signed copies produce valid higher-level combinations. The panel includes both primitive and enlarged scales. There are 54 records with 18 distinct tapes per mask. They are algebraically related cases, not independent statistical trials.

- **Scale stage.** Supplied a scalar self-reflection grammar, integer parameter bounds, multiplicativity across the deleted prime, real coefficients and complex critical-line access with known frequencies and absolute error ≤10⁻¹⁸. The base family, field labels, shifts, signs, local weights and actual scales are hidden from the reader. The minimal sampled absolute value exceeds 0.039. A zero or undecidable argument must stop this instrument.
- **Arithmetic stage.** Supplied the copy grammar, a base scale prime to 15 and local denominators of degree at most two. [The fit](factor.py) used two more readings per mask at t=0.85 and 1.4, together with the original t=0.4. It inferred all local coefficients to interval width ≤2·10⁻¹³. The two local signs left 24 cases with two explanations. Comparing corrected amplitudes at the already recorded common height decided all 24, giving 54/54 correct copy pairs and global signs. That comparison requires additional communication. No autonomous discovery of the grammar or communication advantage over a fixed schedule is claimed.
- **Independent check.** At withheld t=1.91, the predicted doubled phases passed 108/108 checks. Inserting each held-out complex reading and restoring the missing local factor enclosed the full function from an independent unmasked construction. The largest error bound was below 8.56·10⁻¹³. This is conditional reconstruction, not prediction of an unseen magnitude. [Source details](SOURCE.md) include the initial reciprocal-phase error and its replay as a negative control.

Initial scale identification consumes 216 complex samples across the panel. The third point adds 108. Follow-up local inference adds 216. The holdout adds 108, for 648 checked points before reuse. The point model is stronger than the earlier right-half-plane sampling protocol, so the counts are not directly comparable. The full scalar law follows from the spatial proof for these sources. A finite sample fit alone would not establish the law.

## The obstruction after recovery

Write each wave within a base as (u,v), its copies at 3 and 5. The left channel reads only v. The right reads only u. Pair a left reading from A with a right reading from B and **every adaptive query** is answered exactly as by C=(u_B,v_A). All nine C exist. The example in the figure uses A=(0,+1), B=(−1,0) and C=(−1,+1).

Exhausting all 54² ordered pairings gave 54 correct joins and 2,430 rejected joins with different base or shift. All 432 mismatches within a base were compatible. Of those, 216 give a third wave distinct from both sources. A separate 216 count changes the scale relative to the left source. These counts can overlap and must not be added. The [figure](plot.py) checks equality of the two clock tapes in its example.

[FormalGen and Lean](kernel.json) checked five statements about the abstract observation boundary. These cover the adaptive transcript, failure of any alarm accepting all valid worlds, the exact injectivity requirement on a trusted check, the impossibility of a single binary label for three alternatives, and sufficiency of three labels. The proof lock rejected a statement mutation. The analytic identities, arithmetic and numerical bounds are outside this Lean proof.

### Post-test intervention

Give the left observer a trusted full reading at the held-out frequency. With its inferred local denominator P₃ and masked value H₃ it can read

    Re[(L P₃(3⁻ˢ)/H₃ − 1) 3ⁱᵗ] = u_A.

Rounding gives a three-valued answer. [Binding check](binding.json) used the grader's existing full value with an extra 10⁻¹⁸ componentwise error. It caught all 324 mismatches where the right-supplied coordinate differed and accepted all 54 correct pairs. The other 108 swaps preserve that coordinate. The check certifies the reconstructed wave against the left source, not the identity of both senders. This is extra trusted access, not a free consequence of the masked readings.

The [Compass correlation question](../../../../../_refactor/handoffs/COMPASS-20261222095351.md) now has a concrete obstruction. Switching queries within this pair of channels cannot buy the lost association. The next consequential test is whether an observer can select or construct a genuinely shared measurement of the two coordinates, with no full-wave oracle, before accepting a unique joint answer.

## Replay

Run `bash replay.sh` here with python-flint 0.9.0, Pillow 13, DejaVu Sans and FormalGen's pinned Lean 4.35.0. The checked replay took 4.98 seconds with peak 742,156 KiB including Lean. Numerical libraries ran on one thread with reduced process priority. The designer knew the family. The stored shuffled order is the replay key. No separate OpenCode review ran because the delegate skill could not obtain managed Scratch for this automatic turn.

Carrier: software_orbit
Geometry: two logarithmic periods and a product of hidden coordinates
Tape-native loop: recover the scale, test omitted factors and cross the two tapes
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
Hardware dependency: none
