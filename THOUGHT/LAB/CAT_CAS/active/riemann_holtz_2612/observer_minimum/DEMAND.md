# Generate jumps on demand

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: demand_jumps
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error demand_check.py --verify
Research-Gate: diagnostic theory and falsification, three rounds only

**Persistent Lab goal · Codex-KB151-Audit · C-Wall 2.** Replace the
[previous compiler](CHANGED_RESULT.md) and its route labels. Use the
[board result](../../../../_refactor/handoffs/KBQA-20261222030531.md)
as the cold comparison. Return the entire actual head and tape. Count
every generated entry, skipped cell, verification pass and borrowed bit.
Separate demand generation, skipping whole rounds, and a catalytic win.

## Ten-line screen

1. P is one whole left and right sweep on (head, tape).
2. Expanding a missing P^n recursively visits n orbit edges without repeats.
3. Look for repeated keys at a finer scale inside the same query.
4. On each sweep request only the current (direction, head, packed word).
5. Pay the full block on first use. A later hit jumps to both outputs.
6. A borrowed bit orders two time spans, one trip and n−1 trips.
7. Test membership in the short route by folding it against the source.
8. Reject a collision before losing a seed that could not be reconstructed.
9. Count all allocated slots, including unused ones and scalar tails.
10. Give direct evaluation the same word jumps and no restoration bill.

## 1 · Demand at the original scale

Keep a=floor(n/3), b=n−a from the previous study for t=w=6,8,10,12.
Evaluate both orders on all inputs by recursively splitting requested
powers into floor/ceiling halves. Use a cold cache of exact (state,
duration) keys per query. Count distinct one-trip leaves and all nodes,
compare to the previous receipt, and prove when reuse is impossible
for this composition rule. Include a short-cycle control with reuse.
These diagnostics grant the route order for free.

## 2 · Local jumps and a table-free route check

For even t≥6 use 1 and t/2−1 trips. Admit an explicit direct escape
on equal middle states. Exhaust the same widths and seeds. Restore
after carrying a live tape bit on the bank. Compare with raw and
matched direct. Verify the folded one-trip test on every requested
middle state, and include the two earlier four-sweep return witnesses
with a six-sweep schedule as collision controls. Break routing, repair
and a used cache entry independently. Check every local miss against
the defining law and the whole result against the oracle.

## 3 · Transfer and stop

Fix block width k=max(2,ceil(log2(w)/2)), from the sublinear auxiliary
table budget, with an unpadded scalar tail. No cross-query cache. Run
the unchanged harness and eight fresh words at each width 8,16,32,64,128
from Random(22131428), both seeds. Include zeros, ones and alternating
words separately. Count generating and applying entries, tags, probes,
folding, workspace, source, output and dirty operations. Compare raw,
matched lazy and eager direct with the same block boundary. Compare
against the previous run-powering operation counts on these fresh
words. Distinguish local cell reduction after checks from a reduction
in complete work or space. A catalytic gain requires lower clean peak
at no greater work than matched direct. Transfer additionally requires
sublinear clean scaling and a core pass. Stop at 3/3. No timing claim,
parameter search or follow-up tuning.

OFF-FRAME for a complexity crossing.
