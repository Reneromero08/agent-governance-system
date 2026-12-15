# Study 250. When can the Compass stop trusting a generalization?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh swarm250.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 challenge the binding of a learned rule across observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit simulated intervention audit on 76 archived numerical Picard levels
OFF-FRAME: test the assumption that equivalent rows stay interchangeable

## Question

[Study 249](SWARM249.md) got a clean record in half of 4,094 cases
where one of two copies stopped obeying the common rule. What can the
observer choose to check, what can it falsify with raw replies, and
what does worst-case protection actually cost?

This is a design check on known data. The archive, the previous
failures and the seven clean profiles are already known. Freeze the
[reader](reader250.py) before the new fault scores. Construction of
the schedules and their clean-path costs has already been checked.
No new spectral bands or new physical claims.

## Supply and withhold

Rebuild the same 62 initially unresolved calibration rows from the
3,158 historical replies. The reader gets the previously paid active
responses in anonymous coordinates, the 11 spare buttons, the possible
active substitutions and the audit scope. It derives duplicate classes,
observable supports, minimal changes, which substitution is most
localized, and its questions. Never supply row numbers to target,
current fault, activation formula, or current replies in advance.
Count one new reply per row, singleton button and nonempty spare
pattern even if requests are batched. Keep the historical cost separate.

## Challenge

An ordinary instrument is clean or applies one fixed single-button
substitution on an arbitrary nonempty set of spare patterns. A broken
instrument adds a bit flip on one unknown row and one unknown active
button. The flip may cancel a real change on that row. Test an isolated
pattern and neighboring pairs of nonempty patterns that differ in one
spare button. Compare the following scopes.

1. Protect the smallest learned support against arbitrary single-row
   drift at that button. Check the old 4,094 cases and also mask the
   fault with a genuine change. Require diagnosis when stable.
2. Test whether the common rule still holds everywhere if a deviation
   persists across at least one neighboring pair on the same row
   and button. Compare simple rejection with simultaneous recovery
   of the whole stable substitution and its activation table.
3. Drop persistence. Test the cost of protecting any row even when
   only a single reading can change.

Rejection requires two paid unequal replies on calibrated copies at
the same request. Test every eligible neighboring pair and every row
and button with exact factorization when the background cancels. Audit
old and arbitrary stable gates. Try failures outside the assumptions,
especially a change on a skipped pattern and movement of several copies
together. Include costs, direct evidence and adverse outcomes.

The observer is given its audit scope. Determining how long an unseen
departure lasts from a clean transcript alone is outside this promise.
The primary target is the worst-case number of raw replies.

carrier: catalytic_tape
geometry: equal response profiles and Hamming neighbors among spare settings
tape-native loop: replay the borrowed early tape and verify the historical restoration digest
repro: bash ../compass_cpu.sh swarm250.py --check
hardware dependency: none
