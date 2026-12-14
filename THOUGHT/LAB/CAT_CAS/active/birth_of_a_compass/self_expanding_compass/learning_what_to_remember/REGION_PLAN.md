# Turn the local obstruction into a generator

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_regions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, induce a question generator from a local separation bound
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two-law families selected by a supplied geometric test and at most two errors

Can the same four regions used to lower-bound the budget generate
the questions needed to reach it? Offer projections onto one or two
coordinates, choose a direction for filling in the others and use
the inherited question score. At most one candidate per direction
per region. Avoid a search over complete masks. Never expose the
score, the tree of a successful strategy or the actual future to
this generator.

Use **fresh synthetic two-law histories** only for fitting. Draw
noiseless readings from pairs, leave two errors available for
alternatives and reconstruct the entire surviving family. Select
the five-step obstructions before evaluating candidate policies.
Infer which coordinates to project onto, how to order the remaining
ones and whether to use either extreme or both. Choose by guaranteed
cases, then solved path mass, then work and question count. Save
a reversible candidate and preserve any failures.

The generator language, selection criterion, initial obstruction
screen and history generator are supplied. All existing device
panels and prior scored misses are excluded from fitting. Test
the direct policy separately from recovery with a fallback.
Compare with a cheap fixed template, same-size random menus and
the existing adaptive strategy. Freeze held-out trials first.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_regions.py check
hardware dependency: none
