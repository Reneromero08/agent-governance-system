# How much of the borrowed word controls a hop?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B hop_bits.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, isolate which bits of a reversible state affect a new observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four fixed synthetic families of directed graphs and a declared register meter

Use the Gen-5 candidate at `6c9451812` on its archived 500- and
800-island chains and depth-36 and depth-64 random matching brooms.
Use all five positive and five negative graphs per family and the
unchanged 2,500,000 graph-call cap per run. No search over seeds.
Count exceptions separately. Check against breadth-first search.

1. Compare default, all high 14 bits toggled, zero and both nonzero
   words from the original [three-word control](BORROW.md). Store
   SHA-256 of the sequence of directed neighbor requests. Compare
   decisions, misses, charges and paths. Include the default test
   even where it fails. Do not pool different seeds as one solver.
2. Every walk uses (word >> 16) modulo the current degree. On the
   chains every degree is four. Predict that flipping the high 14 bits
   will leave all neighbor choices unchanged and that an 18-bit
   recurrence will give the same answers and paths. Do not apply the
   reduced sampler to other graphs. The brooms test whether high bits
   can matter when degrees vary.
3. At the default seed compare to ordinary generation without undo,
   holding the initial word fixed by a public function of n. Record
   inverse work separately. Treat the meter as declared storage.
   This comparison cannot demonstrate a physical storage advantage.

These are paired mechanism tests on known cases. Neither new training
nor a change to the frozen solver is permitted.

carrier: catalytic_tape
geometry: the quotient of generator states preserving every four-way walk choice
tape-native loop: add a salt to a borrowed word, step to sample edges, invert the draws and salt, check byte restoration
repro: python -B hop_bits.py check
hardware dependency: none
