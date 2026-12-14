# A borrowed word that actually steers the next hop

The [original negative control](ISLAND_CHECK.md) showed that the
restored bytes in the Gen-3 candidate do not steer its island search.
This separate positive control uses the existing 32-bit linear
congruential update on a lent word. The word is the evolving state
used to choose edges in the cloud sampler and, in a second application,
the rank of a disagreement question in reader 30. The other graph
walks, scores and admission rules are unchanged.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_borrow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish crossing an observation boundary from restoring a borrowed register
BRANCH_STATUS: OPEN
OFF_MOONSHOT: historical synthetic graph controls and a self-reported register meter and a reversible sampler

For an initial word x add a public offset modulo 2^32. At each step
apply 1664525x + 1013904223 modulo 2^32. After the final draw, for
each completed step apply 4276115653x + 634785765 modulo 2^32.
Subtract the public offset. The inverse works for any starting bits,
any offset and any number of draws. The distinguishing outcome or
chosen edge can leave the procedure. Only the borrowed word returns
to its initial state.

[Lean](Borrow.lean) checked that arithmetic, with a locked statement
and a mutation test through FormalGen. All 100 interrupted stream
tests restored their bytes and matched ordinary streams. See the
[control receipt](borrow_rule.holo). The formal result covers the
recurrence, not the Python adapter or the graph search as a whole.

## Results

[Graph tests](borrow_graph.holo) used the original 70 cases with
no candidate or harness edits. The two nonzero words are fixed
constants. The [question test](borrow_questions.holo) replays
reader 30's 384 actual four-law devices. These are paired controls
on previously observed cases. No weights were trained here.

| State | 6-chain positive / 20 | 20-chain positive / 15 | Graph operations | Device answers / 384 |
| --- | ---: | ---: | ---: | ---: |
| Original policies | 20 | 1 | 39,572,674 | 286 |
| Borrowed zero | 20 | 1 | 39,572,674 | 284 |
| Borrowed 0x243F6A88 | 20 | 2 | 39,485,617 | 283 |
| Borrowed 0x85A308D3 | 20 | 3 | 39,583,975 | 284 |
| Ordinary 0x243F6A88 | 20 | 2 | 39,485,617 | 283 |

All 35 graph negatives stayed negative, no graph exceeded its cap
and no Compass made a false claim. The zero word reproduced each
original graph answer and operation count. Relative to zero, the
first nonzero word changed the graph operation count in 70/70,
and changed the question trajectory on 123/384 devices. Only 138
devices reached the alternative sampler. The ordinary equal-seed
control reproduced the streams, answers and charged observations.
The two nonzero words solved different twenty-block positives, all
at the smallest size. No general crossing was obtained.

**Role and cost.** For the first nonzero word there were 24,886
forward and 24,886 reverse generator steps over 1,244 graph loans,
plus 2,371 of each over 434 Compass loans. These arithmetic steps,
offsets, counters, hashes and diagnostics are outside the graph oracle
operation count. An ordinary register can run the same stream with
no reversals. The loan changes trajectories and restores exactly.
This experiment does not establish a space or speed advantage, a
unique need for borrowed bits or a learned catalytic mechanism.
The new adapter was engineered and remains outside reader 30.
The small observed changes in accuracy are seed sensitivity.

carrier: catalytic_tape
geometry: paths across graph regions and preimages of rival predictions
tape-native loop: advance a borrowed word to select graph edges and question ranks, invert every step, audit byte restoration
repro: python -B run_borrow.py check
hardware dependency: none
