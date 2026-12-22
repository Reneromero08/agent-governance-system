# All 65 settled questions returned to familiar states

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_rivals.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating signed countermodels from ambiguous experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim

Research-Gate: diagnostic stopped signed countermodel census for compass-counterfactual/033

[Protocol](RIVALS_TEST.md) · [Criteria](rivals_capability.plan.json) · [Capability](rivals_capability.result.json) · [Paired results](rivals_pairs.json) · [Registry](../../../../_research/gates/compass-counterfactual/033.result.json)

## Where recursion stopped

The Compass constructed two complete signed worlds from its observations
and predicted what each would say before purchasing a short measurement.
On the first full13 device at purchase 13, the short probe CBC selected
the second world and settled ABCBACABCBABCBACABCBABCBACA, one of
33,816 long disagreements for that destination. Both worlds reproduced
all prior readings. Each of the 65 settlements also checked against the
actual hidden map. This is a capability inside a supplied language.
The experiment designer provided the sign reversal, the grammar and
the scoring rule.

The decisive bottleneck is visible in [menu](coframe.py). In the uncut
run each state has exactly one usable parent, its earliest reading.
Consequently a settlement on a previously observed state can never
become a parent under the registered definition. The full records
give 440 purchases, 365 long questions, 77 correctly proposed destinations,
76 matching measurement columns and 65 long settlements. All 65 were
repeat states. None had a child. These results leave open indirect
influence through updated transitions or weights.

The planner proposed an unseen destination **once** even though it
encountered one 254 times. That one proposal got the destination type
right and the anonymous column wrong. Two structural effects matter.

1. A newly attached vertex has only the arriving edge in the partial
   graph. Consecutive letters cannot repeat. Therefore a counted walk
   entering it must end there. A known destination can have continuations.
   The ranking rewards immediate long predictions. This argument alone
   does not determine which option wins.
2. Any permutation of anonymous rows within a class of identical prior
   readings preserves those readings. For a fresh independent coordinate
   every such class splits in half. Its precise row assignment is free.
   For example, old columns AA and CC admit F0 and C3 as third columns
   in hexadecimal. Both give eight distinct addresses. Even allowing
   the complement 0F of F0 misses C3. With class size m and k classes,
   there are binomial(m,m/2)^k balanced assignments before identifying
   complements. Each extends to a full cube by numbering the remaining
   rows within each half. This freedom disappears for a known coordinate.

Thus an experiment may correctly predict a **split** while failing to
predict its exact column. Check the invariant split prospectively and
let a measured transition or partition serve as a reusable operand in
a future design. Preserve the independent whole-column task and remove
the learned operand under equal recovery budgets. This proposal is
untested. The original zero stands.

## One sealed census

Each family has eight devices with 64 unseen interventions per device.
Every returned live forecast matched the entire response column. The
other 1,170 were abstentions. The tests were generated separately.
Self-selected questions earned no test points.

| Measure | Tree 11 | Mesh 12 | Full 13 | Minimum in each |
|---|---:|---:|---:|---:|
| Live exact | 112 | 58 | 196 | |
| Best competing total | 132 | 82 | 196 | |
| Live minus best | -20 | -24 | 0 | 8 |
| Settled long questions | 17 | 19 | 29 | 8 |
| Devices with recursive settlement | 0 | 0 | 0 | 2 |
| Live minus first gap | -20 | -1 | 7 | 8 |
| Strict depth at least three | 0 | 0 | 0 | 1 |
| Whole-axis depth at least three | 2 | 0 | 0 | 1 |
| Strict link lost by undoing the update | 0 | 0 | 0 | 1 |
| Source minus warm restart | 0 | 0 | 0 | 8 |
| Live minus best of equal, cyclic, frozen | -5 | -24 | 0 | 8 |

Only the settlement criterion passed in every family. STOP_LOCAL_TUNING.
The price receipt floors negative signal at zero. The signed differences
are above. Direct and learned first gap tied at 380 overall, equal
destination weights gave 389 and coverage alone gave 395 against live
366. Coverage uses learned destination probabilities with the parity
requirement removed. The complementary stream was identical. No
weight advantage or depth-three strict chain was established. These
are correlated tests on a fixed census.

The maximum strict depth was two. The cut allowed repurchase and kept
all observed edges. A known transition had zero prospective disagreement
and could win on recovery mass in a tie. The operand was repurchased in
121 of 143 cuts. Changes in recovery priority limit comparisons with 032.

## Costs and checks

| Live including source | Columns | Scalar readings | Actions | Updates |
|---|---:|---:|---:|---:|
| Tree | 196 | 308224 | 1547264 | 184 |
| Mesh | 204 | 635904 | 3341312 | 192 |
| Full | 220 | 1389568 | 7019520 | 208 |

The single live training stream used 52 columns, 48 updates, 205 menu
options and 511 destination hypotheses. It is charged once per using
family. The targets used 440 updates, 2,619 options and 8,236 hypotheses.
The 143 operand and 143 weight forks separately used 3,736 columns,
20,193,280 scalar readings, 129,282,048 actions, 3,685 updates, 23,188
options and 74,021 hypotheses. No tape failures. See the capability
receipt for all controls. Recording used 49.40 process CPU seconds
and 420,704 KiB peak RSS, replay 50.58 seconds and 396,932 KiB.
Independent verification took 2.52 process CPU seconds after synthetic
checks. Child process costs are outside those CPU readings.

Before freezing acquisition a small enumeration found a dummy-index
offset error (16 versus 20). It was fixed before opening the panel.
Twelve synthetic checks include missing slots and loops. Lean checked
the signed composition and perturbation rules and rejected mutations.
Formal verification covers those rules only. The verifier reconstructs
live completions using the shared constructor, checks consistency and
all addresses, independently counts the chosen disagreements and
rebuilds physical answers and cut depths. Byte replay checks selection
and training. Endpoint JSON wraps the exact .holo payload.

Run beside this report with the repository Python and bytecode disabled.

```bash
py=../../../../../../.venv-linux/bin/python
"$py" -B -W error audit_rivals.py check
"$py" -B -W error verify_rivals.py
python3 -B rivals_parent.py
```
