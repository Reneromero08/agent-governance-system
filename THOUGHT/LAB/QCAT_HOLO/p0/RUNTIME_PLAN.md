# P0.4 · Can the loan compute the observed distinction and return exactly?

Research-Gate: diagnostic implementation and fault checks. No optimization or performance promotion.

Freeze 2026-12-26 before implementation. [Goal](GOAL.md) ·
[Observer](OBSERVER.md) · [Existing two-bit loan](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_STREAM.md)
· [Reference test](../CHARTER.md) · [Publication after repair](../../_refactor/handoffs/NEO-20261226054054.md).

## Boundary

Use two dirty bits, including every one of their four possible values.
Never copy the initial loan for rollback. Charge a two-bit clean XOR debt
and every padding bit in the same byte. Model a byte replacement as an
atomic operation. A synchronous exception can occur between replacements.
A local inverse using the debt must work even when forwarding failed and
the underlying probes cannot run again. Reject invalid callers before
touching their data. Publish only after restoration and final verification.
No persistent storage, process-death or hardware atomicity claim.

Build the actual table from the program, immutable input, horizon and
question. Compile each certified word into two predicates, matching the
even and odd selected probe positions respectively. Move the loan around
a square by applying the two controlled XORs twice each in alternation.
At each corner XOR the word's tagged answer into a clean output if both
dirty bits are one. Predict that the four contributions sum to the AND
of the two match predicates for every initial loan. No full observed key
or direct answer supplied to the runtime. Recompute every predicate
on its return edge. The end-to-end service pays for the exact prefix,
terminal observation and final join. No retry until a lucky loan.

## One bounded audit

- Verify all four predicate pairs, every initial dirty value and every
  three-bit output accumulator. Check exact coherent action by columns
  and the sign on an entangled reference and a two-bit logical subspace.
  These are evaluator checks on a reversible kernel. Keep them separate
  from the classical Python orchestration.
- Exhaust all paired width 1–3 coupled inputs at T = 0, 4, 5, 8 with
  LOW, CELL and BOTH. Test each initial loan and each cut of the square
  schedule, including between terms. Require exact return on success,
  interruption, probe failure, unresolved observation and failed final
  join. Verify a fresh retry through the public entry point. Compare to
  the immutable oracle and to direct access to the same Compass table.
- Run the eight immutable coupled cases and fresh 17- and 37-state programs
  from seeds 26122301 and 26122302. Input seed 26122303 in program order,
  widths 7, 15, 31 and 47, two pairs per width at T = w²+2. Use BOTH
  across all four loans. Separate reuse of an already compiled table in
  the exhaustive audit from fresh service calls. Check full output on the
  original program outside the observation interface.
- Disable the dirty-controlled contribution, omit a return edge, corrupt
  a relative sign and attempt early publication. Each must fail its
  relevant test. A silent wrong answer, residual state, uncharged initial
  copy or bad reference also fails the construction.
- Count planning, proposal and verifier work, probes and rerouting, table
  size, primitive calls, control, accumulator, debt, rollback and the
  comparator without a loan. Record time and memory. Full accounting
  across services belongs to [P0.5](GOAL.md). Stop after this construction.
  The direct lookup and ordinary simulation remain available to the
  baseline. No tuning to hide the compulsory packed rows.
