# Reader 81 | When does diagnosis earn its cost?

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, training interventions, current lamps, target, guard and price
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run81.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, value causal tests by guarded control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: diagnostic stopped on both registered margins

[Protocol](protocol81.md) · [Result](../../../../../_research/gates/compass-semiosis/004.result.json) · [Paired ledger](pairs81.json)

The Compass learned which local switch effects to expect from feedback.
We supplied the representations, action choices, payoffs and maximization.
A sandbox test tells it exactly what one switch does at the current state.
It cannot identify a complete mechanism from that response. On a failed
test the only permitted fallback is abstention. No online adaptation.

## What changed downstream

One frozen trial. Each bank has 64 machines, 30 ordered lamp pairs and
three prices. The same state resets every time. These are paired finite
totals over 5,760 decisions per bank. Dense is stress only.

| Net credits | Mixed tables | Parity | Dense |
|---|---:|---:|---:|
| Both representations |30614|55132|-4509|
| Projection only |30164|47888|-7029|
| Affine only |10946|55140|3180|
| One pooled estimate |370|2600|3170|
| Always direct |14040|52680|-26820|
| Always test |14700|34020|-5730|
| Always skip |0|0|0|
| Tests disabled |28380|55140|-9660|
| Price hidden at 3 |29566|55129|-8494|

The strongest entire rival per bank sets the bar. Mixed gained 450,
below the required 576. Parity lost 8. No promotion or tuning.
Compared with hiding price, actual price added 1,048 and 3 respectively.
The [full counts](counts81.json) include each rival and candidate by price.

| Bank | Tests at 1 / 3 / 7 | Repairs | Failed executions | Guard changes | Additional repairs vs disabled | Failures prevented | Fees |
|---|---|---:|---:|---:|---:|---:|---:|
|Mixed|444 / 424 / 0|3412|179|61|307|88|1716|
|Parity|5 / 1 / 0|5514|0|0|0|0|8|
|Dense|1497 / 1184 / 0|1150|1096|721|520|500|5049|

On mixed machines the exact gain is 10 × (307 + 88) − 1,716 = 2,234.
Of 407 negative tests only 88 prevented failures relative to disabled.
The other 319 repeated decisions the controller would already have skipped.
Guard changes fell from 147 to 61. A failed execution includes any
guard change or failure to toggle the target. Test fees count even on skip.

## Invariants and the ceiling

For estimated success p the three returns are 0, 20p − 10, and 10p − c.
All are nondecreasing in p. The best switch can therefore be ranked once
regardless of price. The test beats both alternatives exactly when

    c < 10 min(p, 1 − p).

[FormalGen and Lean](Diagnosis.lean) checked the equivalent integer identity
and five-credit ceiling for scaled weights. No price-seven test occurred.
The theorem assumes an exact reading and replay, equal stakes and no
second action. It says nothing about calibration. At p = 1/2 and price 3
the test earns 2 in expectation. If the diagnostic were an independent
coin, executing on heads would instead earn −3 at those same odds.

The [independent audit](audit81.py) exhaustively fitted masks and counted
which goals had any legal repair after the decisions were sealed.
These are descriptive checks, outside the selection criterion.
Count each goal once across prices, giving 1,920 per bank.

| Bank | Any switch works | Chosen switch works if executed | Sum of predicted probabilities | Unseen selected bins |
|---|---:|---:|---:|---:|
|Mixed|1354|1194|1155.94|0|
|Parity|1838|1838|1835.21|1|
|Dense|1760|513|950.99|0|

Parity's free policy already reached the absolute ceiling of 55,140.
On mixed machines 160 feasible repairs were unreachable by testing only
the chosen switch. On dense machines that gap was 1,247. Every selected
dense signature occurred in training. Familiarity alone cannot establish
that a signature still predicts the same consequence. The next distinct
question is whether a failed intervention can change the ranking of
other switches on a fresh system. Under independent random replies a
failed probe alone gives no information about another row. That provides
a null for any claim of transferable causal understanding.

## Replay and costs

[Reader](reader81.py) · [Harness](run81.py) · [Fit](fit81.json) · [Decisions](traces81.json)

Training used 256 machines with 17 visible rows each and 2,048 extra
six-lamp interventions shared across pairs. Each evaluation bank used
1,088 visible rows and separately charged purchases and executions above.
Resets were free. Full world construction and offline audit have no
decision access. All 448 complete tables were distinct. The audit
reconstructed the full fit and each candidate decision by the threshold,
then checked simulated outcomes and the gain identity.

[EIGEN_BUDDY](control81.holo) carried 1,259 bytes of fitted tables as
ordered nibble references. The restored counts drove decisions. The
212,012-byte software packet includes inherited state. Sixteen symbols
cost 1,060,992 raw page bytes and 4,084 delta characters. Reopening
verified the previous register and read 146 pages with 6,622 weight
queries. Record took 108.64 s and 515,684 KiB peak RSS. No hardware,
speed or advantage of this encoding claimed.

Use AGS Linux Python and Lean 4.35.0 from this directory.

    python -B run81.py check
    python -B audit81.py
    python -B certify81.py

OpenCode Go deepseek-v4.1-flash supplied three explorations, three drafts
and three reviews. I corrected a reversed test inequality and a mistaken
prior interpretation. The two counts encode wins and total, giving 1/2
before observations. The paired identity includes failed actions.
