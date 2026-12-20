# Can an interpretation generate the next experiment?

FRAME: bridge
CONSTRUCTION INPUTS: public finite machines, pulse observations, unresolved button assignments and Reader 77
VERIFICATION INPUTS: all physical assignments and both target starts, paired controls
CARRIER: catalytic_tape
REPRO: python -B run78.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an inferred relation generate the next experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic finite state machines and a reversible software register

Research-Gate: diagnostic single frozen comparison, no tuning

Three buttons secretly map bijectively onto three operations. One shared calibration event gives three button bits and canonical bits (0,0,1), leaving two compatible maps. Stage A: public finite transition table, start 0 and binary sensor. Generate command words lengths 1..4 to distinguish maps with one terminal read. Persist surviving maps only. Stage B: new public table, two candidate starts 0 and 1. Generate word for stable distinction across surviving maps, one terminal read. Score both starts all six maps. Direct raw recomputation baseline, removal of A read, removal of calibration, wrong binding, fixed open loop, label rewrite. Allow abstention.

Use 64 pairs per bank, Python Random seeds 78000+i and 79000+i,
i=0..63. Paths accept a random sequence of 2..4 canonical operations
from state 0, all other starts including 1 go to a dead state.
Tables have seven states with iid uniform successors and binary lamps.
Draw A then B. No screening. Include an extra constant-lamp sanity case.
The generator gets no answer key. Commit A before seeing B. Store only
surviving map sets as learned content and reload through the weight register.
Choose shortest then lexicographic guaranteed split, abstain if impossible.
Evaluate every possible A reply shared by a compatible map.
Give raw replay both calibration and the A transcript. Check every
candidate release against physical execution, including the intermediate step.
Count a necessary change only when both branches solve B and no single
word separates both even allowing opposite decoders. Count also the
strongest precommitted word with a branch-aware decoder and abstention.
Misbind by cyclically shifting calibration buttons. No retries on failure.
Cost includes public tables, word search, register setup, writes, restoration,
serialization and verification. Measure whole harness separately, no speed claim.
Geometry: partitions of possible actions by future readings.
Tape-native loop: borrow weights, install masks, extract, restore and hash.
Hardware dependency: none.
