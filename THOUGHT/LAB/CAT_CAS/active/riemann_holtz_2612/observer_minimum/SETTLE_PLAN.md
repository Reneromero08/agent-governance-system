# A last chance to repay before an overwrite

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B settle.py --verify
OFF_MOONSHOT: bounded QCH service timing, without a general Wall claim
Research-Gate: diagnostic preregistration for observer-minimum/031

[Gate](../../../../_research/gates/observer-minimum/031.plan.json) · [Cut theorem](../../../../FORMALGEN/OBLIGATIONS.md)
· [QCH](../../../../QCAT_HOLO/p0/ACCOUNTING.md) · [Prior tree experiment](FUSE.md)
· [Board](../../../../_refactor/handoffs/KBQA-20261226094439.md)

The observer must return two answer bits and the borrowed bit. It
may keep both working rows and use the immutable inputs. Prior dense
history reconstruction remains closed. This experiment moves the
repayment decision inside the destructive transitions themselves.

## Freeze before measurement

Use the public QCH transition format with input bits a and b, controller q,
and two possible 16-bit operation words U and V for a = 0 and a = 1 at
fixed q,b. Start with a single unknown bit d in the low bit of a byte.
Toggle by a and read the resulting z. Use z to select one word. Restore
with a while it is still available. XOR the selected word with U XOR V
under the control of the restored bit. This yields the required operation
for both initial loans. Include the fused version that uses z XOR restored
as the table address. The dirty byte must be genuinely written and read
back. No extra loans. The other seven bits are charged padding.

Compare the same operation with a running XOR debt across the whole
trajectory and with a one-bit clean snapshot returned at the end. Also
compare direct indexing, packed 64-bit tape registers, packed lookup of
four operations, and a branchless movement policy. Let direct match the
best layout and index the clean symbol with no repayment. Compile static
x86-64 guests with GCC at O2 and O3. Use the best early and best direct
counts per job, deliberately optimistic for early settlement. Report
the best fixed policy too. One panel, no post-result tuning.

Even a free restoration leaves the direct lookup available. Any real
advantage must come from cheaper transitions or avoided spills. Compare
against the cheapest deferred schedule as well. A reduction against
deferred alone cannot establish an external benefit.

## Matched jobs

Use the four ordered seed ranges from the gate. For each seed use
Python Random(seed) to draw two binary rows, left then right, via
randrange(2). Use the actual 120-state coupled program for coupled jobs.
For merging jobs generate 120 states in q,b order from the same generator
after the rows. Draw each pair of operations as two independent
(next state in range(120), flags in range(64)) tuples. On even q+b
replace the second with the first so the left distinction really dies.
Pass all 960 table bytes at run time. Start at the two outside cells,
controller zero, directions +1 and -1, and evolve width squared steps.
Match QCH's clock, bounce and overwrite rules. Run each job with both
dirty values. Independently compare against QCH byte_rows and a separate
stepper. The verifier retains all originals. The candidate gets no
answer, route, precomputed repair or history.

The service includes input transfer, scratch initialization, processing,
repayment, output, return of the byte and exit. Charge all in-process
verification. Record external verification and input preparation separately.
Check every answer and full returned byte, with SHA-256 over ordered
loan streams. Check local intervention on every table pair. Re-run with
opposite padding and loan. Retain failures. Charge program, read-only
tables, staged input, output, writable rows, spills, stack, registers and
debt explicitly. No cost-free preprocessing. A bit saved logically need
not remove a single physical byte.

## Meter and decision

Use low-priority QEMU Linux user emulation with a static, libc-free
guest, no VM or devices. Count one instruction per translation block
with execution logging and chaining disabled. Check the meter on a
known path. The primary score is worst per-job early/direct instruction
ratio in each stratum (direct = 1). Both loan values count separately.
No claims beyond the finite panel. Time uninstrumented batches separately
in three rotated orders, comparing the best fixed policies over the
paired jobs. Include process startup, input and output. Report dispersion.
A speed claim also requires at least 5% lower median time on every
stratum and strictly fewer instructions than the best deferred control.
A failed gate ends this mechanism. No iteration on these cases.
