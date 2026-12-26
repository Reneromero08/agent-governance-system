# 📌 Experiment 25b · Does an observer give the same answer after borrowing different tapes?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
Research-Gate: diagnostic preregistration for qch-observer/001. No speed or physics claim.

**P0 · KBQA · 2026-12-26 UTC** · [Roadmap](../ROADMAP.md) · [Board](../../_refactor/handoffs/KBQA-20261226103038.md)
· [Plan](../../_research/gates/qch-observer/001.plan.json) · [Wave 8](../wave8_eigenbuddy_complex/REPORT.md)
· [Original Friend](../../CAT_CAS/4_holographic/25b_wigners_friend/2_deep_observer.py)
· [Runtime](../p0/RUNTIME.md) · [Type 1 requirement](../CHARTER.md)

## Persistent objective

Require independent evidence for exact return, independence of the observable
answer from the loan, and erasure of unintended records. Keep any failure as
a regression. A good tape hash alone establishes only the first of those
properties on its declared representation. Keep the coherent model distinct
from the software observer.

## Frozen panel

1. Reconstruct Wave 8 with its original D8 and key-value tasks, training
   data seeds 202601 and 202602, architecture builder and optimizer.
   Freeze seed 201 before probing. It is the plain model's successful
   D8 seed. Include weaker models and both tasks without selecting on
   any new outcome. Train only the two complex models per task, plain and
   Weyl. Record hashes and check the original accuracy controls. Retain
   exact weights to replay without training.
2. Use the original generators with each registry seed, default training
   size, 4608 test and 4608 longer rows. Take the first 4096 of the
   designated length disjoint from the original data. Batch 256 in order.
   Generate eight loan matrices using independent CPU Torch generators
   seeded by 1000 times the panel seed plus 1 through 8. Round standard
   normal times 1.5 to the Q16 grid. One 24-float loan per row, reused
   across arms. Charge the session's second copy as initialized space.
3. Plain uses the real two-level EigenBuddy session split at half length
   with SHA checks at both returns. Weyl uses the actual two-pass wrapper
   with uncomputation. Compare the final observer head under every loan to
   zero on that same path. Repeat zero, loan one and direct. Check one
   exceptional nested exit per plain panel. Evaluate one-pass zero and
   direct exact task solvers with identical external questions. Count
   internal changes, logits, argmax (first on ties), lost and gained
   correct answers, wrong-to-wrong changes and the direct path difference.
   A failed return disqualifies a witness. Check raw bytes and Q16 values.
   Retest the first observed flip in each panel with only that row's loan
   altered. Publish full input, scores and loan for it. No tuned thresholds,
   margin search, synthetic classifier or new training after unblinding.
4. Check the reversible Friend as an exact finite circuit. Couple the
   memory, process, undo and check interference and the joint reference.
   Include the QCH double commutator, an escaped record and a sign-only
   disturbance. These are controls for what a software digest cannot see.
   A reversible circuit is not evidence of a physical collapse.
5. Charge training, staging, direct computation, forward and inverse
   evaluation, both live states, controller and saved tensors, hashing,
   verification, failures, storage and wall time. Report process peaks,
   tensor accounting and machine limits separately. One diagnostic panel.
   No tuning on it. A reproducible change anywhere answers the existence
   question. Only the all-strata decision in the registry could support
   general transfer across this panel. A null result is a finite test.
