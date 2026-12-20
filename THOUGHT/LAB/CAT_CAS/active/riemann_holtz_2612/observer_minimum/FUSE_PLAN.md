# Can a restoration step contribute to the AND tree?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fuse.py --verify
Research-Gate: diagnostic prospective comparison for trial 010

Use the [eight-pair AND reduction](FORGET.md). Each job emits all
15 internal nodes for every tree, including all four levels, packed
into 16 bits. Inputs are immutable pairs of bytes. Only the original
eight arbitrary tape bits may be disturbed. Use the previous 624 clean
byte ceiling equally, reserving the same 224 bytes of stack and 32 bytes
of registers for each kernel, with no additional arrays needed. Count
every saved copy inside this budget. Test two meanings of fusion.

1. Without a clean snapshot, toggle the borrowed byte by A, take the
   disturbed value masked by B, restore by toggling A again, then XOR
   in the restored byte masked by B. The restore produces an operand
   of the answer. Apply to all four levels, and also to the first
   level with the same direct lookup for the remaining levels.
2. With a charged byte holding d, disturb the tape to
   A minus d minus (A AND NOT B), modulo 256. A register XADD
   simultaneously obtains A AND B by summing with d and returns d
   to the disturbed operand register. Include a real tape disturbance,
   reload and final writeback. Test all levels and the same first-level
   hybrid. Include separate addition and writeback as an ablation.
   This version explicitly retains the original byte.

Compare to direct word-parallel arithmetic, AND plus a 256-entry
read-only tree table and an unrolled lookup loop. Include a direct
result with an independent dirty toggle and undo for comparison.
Use the grouping at every level in all arithmetic arms. No answer
fixtures or preloaded test-specific data. The public 512-byte table
is static code data inside the common 61,568-byte read-only ceiling.

Test fresh boots 10541 through 10546, uniform and one-heavy random
inputs, independent trees and dependent chains where the next input is
mixed with the previous complete result. Short and long jobs of 64
and 4096 trees, 128 and 16 jobs respectively per boot and cell. Cycle
method order, reverse on alternating boots and complement the initial
tape on matched control runs. Use only the existing headless launcher
at reduced CPU and I/O priority. Time initialization, stack switch,
all reads, computation, masks, corrections, restoration, output and
chain control. No per-job calibration. Exclude common fixture generation,
independent checking, serial output and boot. Verify all outputs,
source integrity, stack guards, tape and neighboring bytes. Check
compiled shared operations and exercise all 256 cubed single-gate
triples outside timing. Disable restoration and check missing-result
and missing-return witnesses. Confirm that the restore is necessary in
the snapshot-free construction. A separate add must remain correct.

The first question is functional. No timing advantage follows from
sharing one step. The direct gate already takes one AND, so this is a
bounded falsification at Raúl's request. For the timing question compare
the fastest of the four shared arms to the fastest non-borrowing arm
per boot. Also report each fixed implementation. Require at least 5%
lower elapsed time after maximum deviation from the median on all eight
strata. Signal is the fraction of nonzero AND results lost on removing
the shared XOR restoration. Noise is complemented-run errors. Six boots,
four declared variants, no iterative optimization or retuning.
