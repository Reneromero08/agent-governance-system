# Uniform random arrival control

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reliable242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test the cost of island recovery without selecting a winning start
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds

Add this comparison at Neon's suggestion, after the original order and
relabelling panels. Freeze 10,000 uniformly sampled permutations of
the 76 original IDs using Python Random(242).sample on each full
list, starting from one generator with that seed. The first 76 must
match [the archived shuffle panel](stream242.json) with the original
reader. Use the same permutations for the closest-midpoint reader.
Retain all costs, floor counts and medians. Compare the first reader
to the original 152 live walks and the second to the updated live
walks. Check all maps against the archived triples. Random sampling
estimates the cost distribution under uniform orders. It cannot
establish an optimal cold strategy or independence of contrast and
spectral position. Use only the same 76 levels.
