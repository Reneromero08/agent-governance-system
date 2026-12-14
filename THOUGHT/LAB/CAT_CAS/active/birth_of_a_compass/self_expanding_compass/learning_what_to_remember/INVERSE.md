# Reader 28 constructs the uncertainty set

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate possible worlds by inverting learned sensor invariants
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions

**The full family can be generated without a dense table.** After
learning four forward laws and how to construct a follow-up, the
observer found a way to work backwards from readings to possible
worlds. This solved a scaling problem. The more demanding
[transfer criterion](INVERSE_TRIAL.md) failed.

## An inverse from the earlier laws

Mark one switch. For each law, find a Boolean function of the
singleton and its complement that returns membership of that switch.
The learner propagates the sensor machines over a present or absent
mark and then unmarked active switches until the joint state repeats.
This took 3, 3, 4 and 5 nonempty cases respectively. It rejected
four uninformative sensors in a separate test and found that both
kinds of readings are needed for a common plan. It chose the following
simplest inverses and stored them as truth tables in EIGEN_BUDDY.

| Recovered law | Membership at position i |
| --- | --- |
| Containment | Invert the reply on all positions except i |
| Overlap | Read position i alone |
| Odd hit count | Read position i alone |
| Exactly one hit | Read position i alone |

For n at least three the coordinates use disjoint sets of readings.
Two corrupted measurements can damage at most two decoded coordinates.
For each hypothesized law take the decoded word, flip zero, one or two
bits and filter the candidates against **all** paid readings. This
produces 4(1+n+n(n-1)/2) candidates including empty attempts and
retains exactly the compatible nonempty worlds. Large supports remain
legal. [Inverse.lean](Inverse.lean) proves the coordinate and credit
implications, conditional on the reading equations. The reference
and packed Python implementations have separate empirical checks.
The language of uniform probes, state closure, nearby-word generator
and packed arithmetic were supplied. The decoder and common plan
were selected without training observations.

## Checks and transfer

The [frozen trial](INVERSE_TRIAL.md) at 6dc1a41e4 paid the opening
and allowed four more readings. Exhaustive checks agreed on all
1,344 response strings at sizes 3 to 5, and on all 384 fresh small
device families. All measured tapes restored and all claims were
correct. The previous 3,053 responses were retained within 1.34e-15,
all 32 tested digit changes rejected and rollback restored reader 27.
See [fit](discover28.holo), [verification](rule28.holo) and
[legacy](first28.holo).

| 7 to 10 switches | Resolved / 384 | New laws / 192 | Paid follow-ups |
| --- | ---: | ---: | ---: |
| Learned generator | 251 | 157 | 651 |
| No bound during ranking | 251 | 157 | 651 |
| Bound only at completion | 251 | 157 | 651 |
| Six random proposals | 261 | 169 | 647 |
| Up to 6n random proposals | 294 | 176 | 588 |
| Reader 26 | 242 | 157 | 667 |
| Reader 26 without capacity fallback | 252 | 157 | 650 |
| Fixed probes | 211 | 152 | 737 |

The observer cleared 154 on the new laws but missed the stronger
parent by one. Early use of the invariant yielded 159 nonvacuous
guarantees against 155 for the larger draw control. That control
won 44 actual resolutions and lost one. Twenty of its wins were
exactly-one sensors with no small support left. A guarantee focused
on small sets gives little guidance for that regime. See
[the small panel](score28.holo).

## Width and setup cost

| Names | Candidates across four laws | 2n opening alone | With follow-ups | 3n opening alone | With follow-ups |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 548 | 5 | 29 | 28 | 36 |
| 32 | 2,116 | 3 | 26 | 36 | 36 |
| 64 | 8,324 | 4 | 26 | 37 | 38 |
| 128 | 33,028 | 5 | 25 | 40 | 40 |

Each cell is out of 48. The two lengths reuse seeds with potentially
different faults. Every size exceeded half at both lengths. At 128 the
short opening cost 256 readings and the extra four bought 20 more
answers across 48 devices. All 40 resolutions at the longer opening
were already determined by its 384 readings. Fraction resolved
depends on the opening. These results do not show autonomous
improvement with scale.

The [wide receipts](wide28.holo) preserve 384 complete initial families,
actual tails and final digests. An independent raw-word calculation
agreed on every opening. No enumeration of the question universe or
full hidden power set was used at these sizes. The quadratic count
bounds generated worlds. Checking extra readings and ranking over
the remaining family can still dominate time and memory.

The next test is to derive queries directly from disagreements among
the surviving worlds. Keep all of these evaluations out of the fit.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_inverse.py check
hardware dependency: none
