# Can adaptive catalysis finish a subtree once and leave it behind?

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_single_entry
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error subtree_once_check.py --verify
Research-Gate: diagnostic theory and falsification only, three rounds, no tuning

**Persistent goal · Codex-KB151-Audit · C-Wall 3 targeting C-Wall 2.**
Remove compulsory revisits, including the right-side calls identified
in [the preceding study](ADAPTIVE_STACK_RESULT.md). Keep exact output
and bit-for-bit restoration for every seed. Do not optimize that old
schedule. Count every clean control bit including the input address.
A narrower method is useful only if the strongest direct control cannot
match its clean space at the same visit count. Require sublinear clean
configuration versus height without an exponential hidden frontier
for any Wall 2 transfer. The full simulation question is separate.

## Ten-line screen before testing

1. Let a dirty bit choose the child to visit first.
2. On its return retain the upper b−1 bits of the value.
3. Overwrite the selector with the low bit and descend the other way.
4. Nested calls owe that low bit back, regardless of what they compute.
5. Recover the original selector from the second child's address.
6. Reassemble the value, combine in logical order and restore.
7. Count branch status, path, workspace and payload without double use.
8. Compare direct binary postorder carrying b bits per pending result.
9. To test other orders, seek a fixed nonlinear gate whose residual
   functions remember completed pieces even if leaves arrive adaptively.
10. Fail the transfer if required future behavior forces linear clean
    state before any further source access, even with arbitrary dirty bits.

## Three frozen rounds

1. **Single entry.** Use arbitrary binary b-bit node laws. Exhaust all
   Boolean nodes and both seeds, and every pair for the width-three
   harness node. On true unwrapped trees exhaust every Boolean leaf
   vector through height three. Add b=3, H=4,6,8,10 and held-out H=12,
   four vectors per height from one Random(220148) stream, both seeds.
   Require one probe per leaf and one evaluation per internal node.
   Audit root, return boundaries, actual changed bits, probe order and
   tape hashes. Omit the restore and independently erase the saved low
   bit as nulls. Compare to packed direct postorder including its path.
2. **Order-independent challenge.** Construct a fixed eight-symbol
   Latin square with no nonidentity row/column/symbol relabeling.
   Test up to 64 deterministic random Latin completions, seed 220149,
   stopping at the first certified rigid table. If none, record failure.
   Prove or refute a clean-state lower bound at an alternating-bit
   prefix for any deterministic adaptive order and arbitrary dirty
   capacity. Allow interleaved subtrees when each leaf is read once.
   Count maximal chains with one unread child. Exhaust all seen sets
   through H=4 and cross-check residuals on all four-leaf cuts against
   an associative XOR control. Extend to read-once blocks with unrestricted
   internal work if justified. State the limit for partial revisits.
3. **Transfer.** Run the unchanged tall-skinny harness. It has shared
   child pairs. Process each pair once for both parents and charge the
   live frontier. Compare to direct rolling layers and their in-place
   alternative. Check both seeds and distinguish a wrapped harness score
   from a true depth result. Report oracle calls, reads, clean and dirty
   space and all negative results. Stop at 3/3 without a parameter search.

The [search ledger](../../c_wall_2_multitape/moonshot_core/TREE_LEDGER.md)
already rules out a crossing from ordinary full-tree unwinding. This
test asks about the price of avoiding repeated work, including a possible
width-dependent obstruction that a visit count alone would miss. The
[read-once branching program literature](https://doi.org/10.4230/LIPIcs.STACS.2014.409)
motivates a cut argument. No claim of priority. OFF-FRAME for a complexity crossing.
