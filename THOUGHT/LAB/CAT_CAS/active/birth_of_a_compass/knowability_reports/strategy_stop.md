# Learned questions from terminal rewards | Gate 027 stopped

FRAME: readout
OFF-FRAME: diagnosing an anonymous measurement on a finite dispatcher
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B strategy_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning question choice from terminal feedback on unrelated tables
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim

Research-Gate: diagnostic partial evidence from an interrupted census, compass-counterfactual/027

**No complete capability verdict. No competitive win.** The trained
policies transferred a question strategy to both completed families.
A fresh device in the third violated a structural assumption of the
evaluation harness. We preserved the stop and verified only the spent
prefix. No replacement, further transfer, tuning or selection.

[Preregistration](STRATEGY_TEST.md) · [Capability plan](strategy_capability.plan.json)
· [Price plan](../../../../_research/gates/compass-counterfactual/027.plan.json)
· [Stop](../../../../_research/gates/compass-counterfactual/027.stop.json)
· [Recovered evidence](strategy_stop.json) · [Previous gate](protocol_questions.md)

## What learned

Five independently initialized neural policies trained on unrelated
random binary tables of eight rows and twelve questions. They saw
only terminal identification outcomes as reinforcement. Their paired
controls saw exactly the same problems, initial weights and sampling
noise with the live rewards rotated by one episode per batch. No Lab
example, decision tree, entropy formula, split heuristic or expert
demonstration entered training. The five final networks were sealed
before the Lab response archive was opened.

The experiment supplied the candidate set, a shared network that can
represent answer distributions, the decoder that filters possibilities
after each answer and REINFORCE with Adam. The Compass learned weights
that select questions. It did not invent the learning algorithm, the
measurement vocabulary or the goal. The transfer tasks used fifteen known
structural types in new installations, with new menu orders and prices.
The live policy saw predicted binary outcomes, context, cost and budget.
No deployment updates. All arms shared the same private stock bindings.

## What the two completed families show

Each cell counts correct complete partitions out of 600 evaluations
(five policies on 120 installations per family, not 600 distinct devices).
All other outputs were abstentions. Unit access allowed five questions.
Metered access allowed six simulated credits at one to three per question.

| Policy | Ring unit | Grid unit | Ring metered | Grid metered |
|---|---:|---:|---:|---:|
| Learned | 600 | 600 | 491 | 479 |
| Starting weights | 180 | 166 | 139 | 113 |
| Rewards rotated | 170 | 170 | 117 | 112 |
| Chooser denied updates | 231 | 235 | 229 | 221 |
| Random order | 225 | 207 | 122 | 129 |
| Most balanced | 600 | 600 | 262 | 248 |
| Entropy per credit | 600 | 600 | 468 | 473 |
| Cheapest informative, balance ties | 600 | 600 | 467 | 473 |

Every fit beat all four causal controls on each completed schedule.
No discrepancies under relabeling. Metered totals by seed were
86, 101, 99, 102, 103 for Ring and 100, 97, 103, 78, 101 for Grid.
The strongest simple comparator trailed by 23 and 6. The registered
margin was 12 on **every** family, already missed on Grid. Learned
policies also spent more metered credits than entropy per credit
(2,917 vs 2,615 on Ring and 2,915 vs 2,605 on Grid). The metric was
success within budget, not equal realized spending.

### What the policy actually chose

[Post-stop trace analysis](strategy_choices.py) on the two complete
families found that **4,800 of 4,800** equal-cost choices maximized the
smaller side of the remaining split among affordable unasked questions.
Only 84 of 1,200 entire paths matched the hand-coded balance policy.
Different ties can implement the same principle. This is behavioral
evidence within the observed menus. It does not uniquely identify an
internal formula.

Under variable fees 4,519 of 4,787 choices maximized balance. Every
one of the other 268 cost less than every maximally balanced choice.
224 questions revealed nothing. Only ten of those had an affordable
informative alternative. This analysis did not set a gate threshold.

## An unexpected counterexample in the physical model

On Layer device 79 (zero-based, seed 515513), stations 0 and 1 are
copies. The fourth installed word uses station 0 twice and stations
1 and 2 once. In each of four replicas and both settings of station
0, every permutation cycle was odd. Squaring a cycle of length n
splits it into gcd(n,2) cycles. For odd n squaring preserves its
cycle lengths. Hence the doubled station and its single-use copy
make the same contribution. States 1 and 2 that were distinct in
the archived table collide. So do 5 and 6. The [receipt](strategy_stop.json)
includes the observed cycle lengths and both partitions.

All 26 question representatives in this test used the ordinary full
L2 word. It was unchanged on this device. The harness still required
agreement on all eight installed words before crediting a result.
That stronger assumption failed. Restricting it after seeing the device
would change the test. The device supplies a counterexample to universal
transfer of the eight tables, with no evidence of an incorrect L2 diagnosis
at that point. It does not invalidate the earlier finite census.

## Reproduction and scope

The [plan](STRATEGY_TEST.md) was committed at 494517993 and preflight
passed before implementation. Frozen source at 24a686cb5.
The original record command stopped at the physical assertion before
flushing the deployment ledger. Original [training outcomes](strategy_training.json)
and [weights](protocol_strategy.holo) were already on disk. A guarded
[reconstruction](strategy_stop.py) reproduced the four printed totals
for all arms and every printed live seed count. The [prefix](strategy_prefix.jsonl)
contains those 2,400 evaluations and the first 79 Layer evaluations.
The failing device has a separate fault receipt. No partial Layer score
was substituted. The checker regenerated the sealed fits byte for byte,
reconstructed cycle partitions independently and verified neural actions
with a second tensor implementation. It shares menu generation and source
decoding with the harness. No complete result files were produced.

Training took 21.16 child CPU seconds, peak 326,792 KiB. Each training
arm consumed 245,760 synthetic episodes. The common 025 source archive
was sunk. The packet is 98,759 bytes. The receipt records calls, credits,
members, pilots, letters and paired seed outcomes for completed strata.

[Trainer](terminal_strategy.py) · [Service](strategy_service.py) ·
[Interrupted harness](audit_strategy.py) · [Verification routines](verify_strategy.py)

From this directory use the stopped-run replay. The original full harness
is intentionally left frozen at its failed assertion.

    py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
    "$py" -B -W error strategy_stop.py check
    "$py" -B -W error strategy_choices.py

**STOP_LOCAL_TUNING.** A future study would need to address how to
recognize invalid measurement assumptions, using fresh installations.
