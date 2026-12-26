# Can Compass learn the exact starting budget and keep operating?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error survival.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish shared influence from absolute capacity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic observers and priced interventions, no hardware claim
Research-Gate: diagnostic fixed finite feasibility and counterexample test, no optimization

**Yes, conditional on surviving discovery.** In 96 simulated worlds all eight
observers learned who shared each supply and reported its exact starting
balance. Every pool remained positive through verification, reporting and
256 more live ticks. Nobody received a budget, an upper bound, a refill or
prepaid life. The smallest final pool held 236,352 credits.

[Fixed plan](SURVIVAL_PLAN.md) · [Prior instrument](RESOURCES.md) · [Receipt](survival_receipt.json)

## Why a refusal can be safe

Suppose the meter and spending ledger narrow the current balance to
73, 173, 273, … . Ask for 74. A refusal proves 73. Acceptance leaves at
least 99 before reply fees. Either way the pool can pay up to 72 more
credits and stay positive. The information that matters for survival is
the **gap between possible balances**.

1. Reuse [live discovery](resource_live.py) and its charged challenges.
   Each pool's representative tries useful meter widths through 97. An
   unusable width costs a probe. For a usable width m, pad the combined
   debit to advance one unit modulo m per reading. In m snapshots the
   position of the divisibility match identifies the pre-cycle residue.
   Add past spending to recover a starting residue. Combine compatible
   congruences using their least common multiple M.
2. Subtract known spending modulo M. Every current balance is r + kM
   with 0 ≤ r < M and k ≥ 0. Require every r to exceed the entire
   remaining worst-case bill for its h members,
   h × (40 × (512 + 64 + 256) + tariff(first)). This is a test on a
   lower bound. No credits move into reserve.
3. Request r + 1 per unresolved pool. Refusal proves the initial amount
   equals r plus spending before this reply. Acceptance leaves kM − 1,
   at least M − 1 ≥ r. After paying the round fee, the new residue on
   acceptance is M − 1 − 40h. The remaining required margin has fallen
   by 40h too. Resolved pools still pay for every round. Induction
   protects the entire service window once the test passes.
4. Stop unresolved at 512 rounds. Otherwise predict a fresh meter
   reading, check it, transmit each member's 64-bit total one bit per
   tick to seven peers, then keep all eight clocks running for 256 ticks.
   The reading checks consistency. The refusal establishes exactness.
   Totals too wide for the report cause abstention.

## What it cost

| Worlds | Starting credits | Charged | Left |
|---|---:|---:|---:|
| 64 prior fixtures | 2,140,556,756 | 1,510,823,183 | 629,733,573 |
| 32 fresh assignments | 1,269,058,982 | 825,148,638 | 443,910,344 |
| All 96 | 3,409,615,738 | 2,335,971,821 | 1,073,643,917 |

The 346 pools kept 31.49% in aggregate. No deaths or abstentions in
these runs. Fresh worlds reuse sensor rows with new partitions and
balances. They test transfer within the same family of instruments.

| Debit | Credits |
|---|---:|
| 3,027 accepted jobs | 2,082,105,883 |
| Meter pulses | 125,805,084 |
| Meter padding | 113,408,905 |
| Controller allowance | 11,250,688 |
| Communication including alignment | 3,040,415 |
| Life | 360,846 |

64,744 purchases produced 16,166,975 raw bits. Reading costs four per
pulse, 14 for broadcast, one for life and 32 for control, padded to the
next multiple of m covering 32m² − 8m + 63. Other ticks cost 40 per
member including seven transmitted bits. The 3,373 requests took 1,150
parallel rounds across worlds, at most 50 in one world. All 346 refusals
paid the round fee after settlement. This ledger counts modeled tariffs.
The fixed controller allowance does not measure CPU, memory or energy.
The policy is supplied and usable by a direct solver with the same
channels. No speed or optimality claim follows.

## Where it breaks

- **Meters alone.** Adding lcm(2,…,97) to one pool preserved all
  pre-job signals in 32/32 pairs. Both arms abstained and each spent
  93,110,014. The shift preserves every divisibility test.
- **Jobs alone.** Adjacent balances B and B+1 remain adjacent under
  identical spending. Their only separating request B+1 empties the
  larger pool. Checked 256 pairs. No universally safe exact policy
  follows from this interface alone.
- **Insufficient startup funds.** One credit in the first pool killed
  all 32 runs, charging 7,600 in total. Across live and control worlds
  the charge was 2,522,199,449. A first paid observation can itself be
  fatal. There is no unconditional survival guarantee.
- **Short planning horizon.** Covering only the next reply killed
  84 of 6,366 eligible small cases. With five credits and period three,
  spending three and paying one leaves one. The next refusal fee kills
  the pool. Requiring coverage for two replies and one future tick
  gave 812 exact results, 4,307 abstentions and zero deaths among
  eligible cases. These arithmetic checks use unit fees.

The result assumes stable additive pools, calibrated simultaneous meters,
known debits and an exact affordability decision before reply charges.
Drift, hidden spending or charging the full refused amount invalidate the
proof. Continued operation here means paid heartbeats for a finite window.
The test cannot distinguish perfectly synchronized separate replicas.

## Replay in this directory

```sh
python3 -B -W error survival.py --check
python3 -B -W error survival_audit.py
```

[Experiment](survival.py) reproduces the receipt. [Audit](survival_audit.py)
shares the learner and fixtures, replaces the sensor environment with
direct arithmetic and checks the debits and service schedule. Run with
assertions enabled.
