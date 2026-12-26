# Can one missing clean bit force another pass?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B cliff.py --verify
OFF_MOONSHOT: bounded two-stage observation, no unrestricted workspace claim
Research-Gate: diagnostic preregistration for observer-minimum/032

[Registry](../../../../_research/gates/observer-minimum/032.plan.json) · [Previous result](SETTLE.md)
· [Theorem](../../../../FORMALGEN/OBLIGATIONS.md) · [Reread work](REREAD_RESULT.md)
· [Board](../../../../_refactor/handoffs/KBQA-20261226100158.md)

The previous byte operations retained a full working set. Instead put
the proposed saving at an enforced checkpoint where no other machine
state survives. This is a new finite observer problem. The first
observer must report the population of a binary field. After the
restart, a late independent XOR update requires the entire updated
field. An observer may reread the original source at either stage.

## Task and channel

Fold independent 64-bit words into s starting at zero. Use both XOR
and a nonlinear recurrence, rotate-left by 17 after addition modulo
2^64. The high bit g selects the orientation. The other 63 bits,
complemented when g is one, form the observed field F. Its population
is a write-only first answer. The second answer is F XOR a fresh
63-bit word. The first answer cannot be read back. No future word is
available during the first computation. Every original word can change
the first answer. No free skip of the prefix computation.

Use fresh QEMU Linux user processes with fixed binaries. Each restart
receives only a canonical C-bit code, the current low loan bit z, the
fresh update, fixed public program parameters and the immutable input.
No register, caller stack, clock, offset, filename, diagnostics or
variable-length state channel. Check every unused bit. Provide the
same transient workspace cap on both sides and count staging, stack,
registers, code and external storage separately. This tests persistent
capacity at a boundary, not a 63-bit CPU. The two loan values must
both work. No second dirty bit.

For the catalytic calculation toggle d by g. Use the observed z and
the old or restored bit as two controls to orient the low field.
Compare settling before restart, retaining g or the original d, and
the strongest direct policy that algebraically cancels both controls.
Include a control that retargets the outstanding debt to a known bit
of F and a control willing to recompute the missing orientation at
63 bits. For XOR that control may read only the high byte of each word.
Direct and catalytic policies receive the same reduction schedules.
Use GCC at O3, a normal optimized fold and a manually unrolled fold.

## Exact fallback and controls

A k-bit target fits when C >= k. Otherwise keep target values below
2^C - 1, reserving the last code for an exact recomputation from the
original source. For F alone k = 63. For (F,g) or (F,d) k = 64.
The parity schedule then restores d = z XOR g. Nobody has to discard
an entire checkpoint on every job. Seek a lower bound by fixing every
word except one and counting how many codes can skip that word.
Test the one-word recovery counterexample separately by making the
debt depend on the first input word. A missing bit need not be hard.

Use C = 63 as primary, with 62 and 64 as adjacent causal controls.
At each registered seed, take eight independent rows of fixtures,
one for each top-three-bit bin of (g,F). In bin j use Random(seed+j),
draw N-1 64-bit words, then 61 uniform low bits and specify the last
word by inverting the final fold to land in bin j. Draw the late update
from the next 63 random bits. Include both d values. Do not expose
seed, bin, aggregate or an expected answer to the guests. Stratifying
buys coverage, not a claim about population timing. Check exceptional
codewords, involutions, both kinds of orientation and capacity padding.

## Decision before measuring

One fixed panel. The primary measure is complete process-entry-to-exit
guest instruction count over both phases including input access, packing,
reconstruction, both answer writes and exact return. Count actual source
accesses. Use QEMU single-instruction translation blocks with chaining
disabled and calibrate the counter. Retain raw evidence. Report three
rotated orders of uninstrumented elapsed time including process launches,
the transfer, checking and rereads. Account separately for guest builds,
fixtures, tracing and independent verification. Compare fixed policies
per stratum. No per-input dispatch selected by the evaluator.

Require at least 5% fewer instructions and 5% lower paired median time
against the best direct implementation on every critical stratum, exact
answers and restoration at all capacities, and the registered causal
control. A saving relative to a delayed loan alone cannot pass.
Count any source reread saved at the threshold even on a negative
verdict. Record the result and stop. No second search on this panel.
