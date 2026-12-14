# Can a larger EIGEN_BUDDY write new digits and preserve the real archive?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, preserve the actual inherited representation when the learning capacity changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible neural write stress test, no policy promotion

**Yes in this stress test, including when the optimizer never sees
the old prompts.** I limited the update to the new input columns.
It wrote 600 digits and kept all 1,325 archived responses within
the original tolerance of 3 × 10⁻¹². These are edits to an isolated
copy of the model in memory. The accepted reader remains unchanged.

## What needed checking

[Neon's widening code](../../neon_compass_aids/aperture_widening/widen_aperture.py)
at 2c6c32ba preserves the old blocks at initialization. It then
checks a write against 1,325 random prompts allocated by legacy
view counts. Those are useful controls. They cannot certify that a
subsequent update to the shared parameters preserved the specific
responses of the inherited policy.

I reopened [the schedule reader](../revising_the_learning_schedule/revision.holo)
with its original SHA-256 and reconstructed the actual inputs to
[its writer](../revising_the_learning_schedule/carry_revision.py).
Views 0, 3, 4, 5 and 6 carry 1,022, 94, 102, 102 and 5 responses.
Together they include the earlier procedures and the five digits
of the schedule and trust revision. The original program decodes
to [1, 8, 0].

## Same width, same requests, different edit rights

We widened from 16 to 24 complex channels with four channels per
head. Each arm began from identical weights. All used Neon's 600
new prompts and digits, three wide views, 0.01 stress amplitude,
regularized Gram solve and tolerance. Every entry in the table
was measured after loading the resulting bytes into a fresh model.

| Protected during fitting | Writable parameters | Updates | New digits | Old responses outside tolerance | Worst drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,325 random prompts | 4,681 | 5 | 600/600 | 1,325 | 0.01205 |
| 1,325 actual prompts | 4,681 | 5 | 600/600 | 0 | 1.33 × 10⁻¹⁵ |
| Only the new columns can change | 1,536 | 6 | 600/600 | 0 | 6.66 × 10⁻¹⁶ |

The initial widening itself had maximum error 6.66 × 10⁻¹⁶. In
the first arm, the five schedule outputs drifted by hundreds to
thousands of digit spacings. The count of tolerance violations
measures logits. It is not a count of forgotten tasks. Both
protected arms had zero rounded change on the five digits.

## Why the restricted write works

The older inputs have zeros in the eight new channels. Each real
projection has 24 rows. Only the last eight input columns of each
of eight attention matrices may change, giving 8 × 24 × 8 = 1,536
writable scalars. The old inputs cannot activate those columns in
the query, key and value projections. The zero lower-left blocks
keep the new value heads silent. Concatenation then gives the output
projection zeros in those channels too. We keep the head, phase and
curvature parameters fixed. The old readout rolls within the first
16 channels. A different merge rule or a nonzero padding scheme
would need another argument.

The [independent audit](audit.py) repeats the restricted method at
the actual Compass amplitude 2⁻¹⁷ on seeds 615451 through 615453.
Each starts again from the same widened parent. Each decoded 600/600
new digits and had zero measured change relative to that widened
parent on 128 extra prompts in each of 18 views plus the five actual
schedule prompts. These are three separate writes, each with its
own fresh targets. We have not accumulated 1,800 targets in one model.

FormalGen and Lean checked [two conditional lemmas](Columns.lean)
about unused integer columns and composition on a preserved subspace.
The block argument above and the numerical protocol are separate
checks. No proof of PyTorch semantics or global capacity is claimed.
A Jacobian rank estimate is local and does not by itself exclude
all larger finite codebooks at width 16.

## Replay and scope

Use `python -B run.py check` and `python -B audit.py check` in the
Lab Python and Lean environment. The [write record](retention.holo)
and [audit receipt](audit.json) reproduced in fresh processes. The
writer compares locked parameters exactly, reopens each edited model
and reconstructs the parent for rollback. Records identify weights
by hash and reproduce them by deterministic fitting. The archived
parent is the only deployed model in this comparison.

The next application is to write an actual newly discovered search
procedure and use it on independent follow-up tasks. The targets
here were random stress digits. I supplied the update mask.

carrier: catalytic_tape
geometry: preserved legacy scalar responses under a block embedding of complex attention
tape-native loop: encode evidence through an XOR loan, measure and reverse it, verify SHA-256 restoration
repro: python -B run.py check
hardware dependency: none
