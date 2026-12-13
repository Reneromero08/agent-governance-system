# Does it matter which question comes next if either reader can stop?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset

Subsequent analysis after the [two-question](pair.json) and
[three-question](budget.json) results. At q = 1/10 and fee 1/10,000
the best feedback strategy earns 0.0005315521 units per opportunity
and the best plan committed to a length and list earns 0.0002307045.
The difference includes both early stopping and changes of question.
The selected tree for the warm record with hits only at A0 and A1
starts at A6, on the other side of the ring. This example was
noticed after the search.

1. For the primary setting give the reader the best list of up to
   three questions chosen after the initial record, with the option to
   stop and buy or decline after either of the first two replies.
   Exhaust every ordering including repeats, using B rotations. This
   separates selection of the next control from early stopping.
2. Compare the best feedback value with the value restricted to
   starting with a reading or one of the link tests optimal for a
   free two-question plan after the record. Allow unrestricted later
   decisions. Examine all first choices on the neighboring-hit example
   and reprice each branch from the compatible graphs.
3. Derive the exact boundary in link-test error for positive two-query
   gross value. Check the rule for choosing the first instrument when
   both purchases have a fee. Test whether the parent's [26 value
   profiles](../hidden_order/PROFILES.md) suffice for these new tasks.

The comparisons reuse the entire population. They were selected after
inspection. The reader is never given an outcome in advance.

## Next step

carrier: catalytic_tape
geometry: linked eleven-cycles and the family of compatible one-step orders
tape-native loop: borrow, shift by pi, extract paid histories, reverse and verify
repro: python3 -B run_link.py check
hardware dependency: none
