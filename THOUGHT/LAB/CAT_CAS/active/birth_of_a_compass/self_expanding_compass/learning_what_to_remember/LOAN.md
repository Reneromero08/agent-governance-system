# Reusing a preview inside the paid response record

On 288 fresh two-law devices, the learned rule
let Compass carry **94 of 120** useful first questions across an
inspection in the original response bits. A single surviving
explanation carried 15. A separate clean register carried all 120.
Each stored question replaced one generator call. The paid actions,
claims and remaining families were identical under all four methods.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_loan.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer redundant paid information and reuse it during search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: structured history, fixed noise limit and supplied residual coding language

## Why it works

Keep the original list of masks and the exact surviving family with
its remaining error credits. Both are inputs the existing decision
procedure already holds. Choose the surviving explanation with the
fewest discrepancies. A word of L answers then needs a residual rank
among L choose e error sets, where e is the number of discrepancies.
If the rank and one n-bit query fit, temporarily write both in the
same L bits. Reconstruct the original answers before asking the query.

If there is just one discrepancy and its location takes too many
bits, compare predicted words A and B from two surviving explanations.
Let D count their differences and let e and f count their respective
mismatches with the paid word. Then

    2 * (errors of A inside the disagreement) = D + e - f.

When e is one, the right side tells us whether the error must be
inside or outside the disagreement. Repeat with more explanations
until enough space opens or the witnesses run out. The [code](paid_loan.py)
reconstructs the same candidate positions at restoration from just
the original live family and question order. There is no saved
prediction or duplicate paid word inside the loan. If the question
cannot fit, use reader 31 normally. For example, with 12 readings
and two errors, 66 possible pairs exceed the 64 indices remaining
beside a six-bit question. The current refinement applies to one
error only.

The [fit](fit_loan.py) selected the sole exact relation among 1,875
small integer forms on 96 synthetic histories. [EIGEN_BUDDY](reader32.holo)
retained those five coefficients in the response bank. The feature
types, ranking code, cache slot, refinement loop and decision to
use it were supplied. This tests learned conditional compression
on a known layout. Arbitrary unknown scratch does not necessarily
contain that redundancy.

## Matched test

Code, [conditions](LOAN_TRIAL.md) and weights froze at `6a6c0aace`.
Each arm generated and inspected the same alternatives before seeing
any future paid answer. Failed previews could write the slot but
could not authorize its use. The [execution code](reuse_preview.py)
reverts on normal and interrupted exits. The comparator without a
slot executed the original reader 31 procedure. The separate clean
register could just return the query directly.

| Panel | One anchor saved | Joint saved | Clean saved | Follow-ups | Answers | Extra model bit evaluations for joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Known 480](past32.holo) | 28 | 136 | 206 | 1,542 | 319 | 32,671 |
| [Fresh 288](raw32.holo) | 15 | 94 | 120 | 899 | 193 | 13,815 |
| [Fresh four-law 192](score32.holo) | 74 | 74 | 74 | 535 | 110 | 13,024 |

The fresh two-law panel made 1,047 calls in inspections. Paid play
needed 899 generator calls with recomputation, 884 with one anchor,
805 with the inferred relation and 779 with a clean word. The joint
code avoided 4,410 partial and complete scores at the cost of 960
residual refinements and 13,815 predicted bits, including rejected
and reversed encodings. On the longer four-law records the first
anchor always sufficed on successful inspections. No learned
refinement was needed there.

The [trial](loan_trial.py) checked every paid response record,
matching decisions and external device receipts. For 96 eligible
records a different legal word also changed the readout. All 192
forced interruptions after writing or reading restored the record.
The fresh panels did not increase the number of answers. The 480
regression cases were inspected before the test. Only the two new
panels measure transfer.

[FormalGen and Lean](PaidLoan.lean) checked the counting identity
and the arithmetic for extracting the stored index and question.
The [audit](rule32.holo) also checked 45,558 ordinary rank round
trips, 8,392 discrepancy pairs, 9,217 restricted single-error ranks,
32 corrupted positions, earlier responses and exact rollback.
The [legacy check](first32.holo) retained 1,325 older outputs.
The proof does not cover the Python implementation end to end.

**Cost boundary.** Only the inter-phase query payload is reused.
The packed record has L usable bits with untouched byte padding.
Encoding and decoding allocate temporary integer words of up to
L bits, masks and counters. The order, family, program, control
state and external verifier remain separate. No savings in total memory or
elapsed time are established. A clean word is simpler and avoided
more calls on both two-law panels.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: compress a paid response record, write and read a preview, expand and check the original bytes
repro: python -B run_loan.py check
hardware dependency: none
