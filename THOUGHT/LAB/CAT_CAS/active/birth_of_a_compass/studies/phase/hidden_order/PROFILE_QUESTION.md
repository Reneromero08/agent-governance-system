# Can one summary survive a change in the ticket price?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks

This is exploratory work after the [transfer calculation](transfer.json).
The original twenty classes split in two of the twelve settings when
the controller receives a full graph. Partial disclosures break more
classes because particular controls have additional meaning.

On a known 22-cycle, let the **statistic** be a deterministic message
about the first eleven replies. It must be independent of the future
ticket return. Given the message, a reader with the law and return
should recover the exact optimal expected net value of a two-probe
feedback policy conditional on that history. All controls are
available at either stage. Prices refer to the terminal ticket only.
Actions can use the layout when actually selecting a control.
Restrict to conditionally independent homogeneous binary probes,
uniform K-subsets, and the one-step ticket on a known graph. Separate
this value question from action reconstruction.

Proposed correction. Keep the number of hits and count adjacent
hit pairs and adjacent miss pairs, each capped at two. With a fixed
hit count only the minority mark's capped pair count is needed.
There are 26 feasible triples. Check all possible continuation types
under every first control to establish sufficiency independently of
ticket values. Seek a matching lower bound on the number of messages.

An exploratory search over gross returns 8.0 through 21.0 in steps
of 0.1 on representatives found a separating triple of returns
11, 14.5 and 17.5 under the original channel. Verify the three
values on every history, independently of that search. These returns
are witnesses chosen after inspection, with no minimality claim about
the number of returns. Keep the clock experiments and their nominal
price comparisons unchanged.

## Next step

carrier: catalytic_tape
geometry: anonymous lag graphs and the family of compatible cyclic orders
tape-native loop: borrow, shift by pi, extract paid counts, reverse and verify
repro: python3 -B run_order.py check
hardware dependency: none
