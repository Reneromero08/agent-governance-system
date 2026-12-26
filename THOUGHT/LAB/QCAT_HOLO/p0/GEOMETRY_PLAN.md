# P0.1 · Can the compiler discover the wiring?

Research-Gate: diagnostic infrastructure conformance and one bounded falsification pass, no optimization or performance promotion

Frozen before implementation on 2026-12-26. [Goal](GOAL.md) ·
[prior signed check](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_HARMONICS.md) ·
[interval argument](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_CONES.md).

**Prediction.** A block can ask for a symbol only on its first visit to a
cell. Its other reads must follow from its own writes. Generate the address
of each request from earlier responses, even when those responses change the
route. It should be possible to compile an open block before choosing any
prefix, then bind it to the actual preceding writes without a supplied trace.

Use one table-driven program format. No path, routing map, final answer or
callable oracle in the compiler inputs. Expose both a conditional block entry
and cold access to an interval from the initial input. On the closed path
charge every step and every retained symbol and writer label. A replayed
prefix costs time even when no edge from it is returned. Include setup and
the memory needed for final output. Stream the edges to a separate evaluator
and report its costs separately. No borrowed memory or approximation.

## Single pass and failure rules

- Pin the [reference](../../CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
  at SHA-256 `beb11727f7d5f6674272faa135d26280ff731e54c849a555df1661c288b07dcb`.
  Replay the 19-case broken-link regression. Run the immutable coupled evaluator
  at widths 8, 16, 32, 64 with its own inputs. Separately check every event,
  last writer, final controller, both tapes and reversal total.
- Use four-step blocks, including shorter tails. Exhaust every input at widths
  1 through 3 for horizons 0, 1, 4, 5 and 9. Check cold late requests against
  the corresponding interval and check independently generated open entries
  against the closed run. Count a write even when the bit stays the same.
- Freeze previously unseen programs by generating all four input rows per
  state in order with Python Random seeds 26122061 and 26122062, respectively
  7 and 23 states. Draw next state, a two-bit write, a two-bit move mask and
  a two-bit conditional turn mask in that order with randrange. Apply the
  same turn clock and reflecting endpoints as the coupled machine. Use fresh
  inputs from seed 26122063 in program order, widths 5, 11, 29 and 61, three
  pairs per width in order, drawing each bit with randrange(2). Run w²+3
  steps. Compare with an independent interpreter of the unencoded rows.
- Force a read across a cut in a five-step width-three program. Toggle its
  source write and require the final control bit to flip. Toggle a write
  never read again and require that bit to stay fixed. Sever the former
  link and require the mismatch to be detected. Reject unexpected trace
  arguments. Any wrong link, output or failed control fails conformance.

## Costs and stopping rule

Compare with direct execution retaining only the current two bit rows and
control, for both full output and the low controller bit. A direct evaluator
may discard all provenance. Report logical payloads, read-only program and
input, control, stack, source transitions, requests, local revisits, cold
recomputation, output, and measured host memory and elapsed time. Include
conversion, validation and checking. Keep reproducible counts separate
from machine-dependent observations. State what any measured peak excludes.

The closed reference binding retains two rows even if writer labels become
free. At T = w² this alone costs 2√T bits. That rules out a workspace win
for this binding before testing. No parameter search, no timing or scaling
promotion. Stop after this one implementation and its conformance checks.
Carry only the open block interface into the next mechanism. Any later
optimization must first freeze a separate registered plan, fresh holdouts,
positive minimum useful effect and time cap, then pass the Lab gate.
