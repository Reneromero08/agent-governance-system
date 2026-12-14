# Can the learned sensor itself generate the remaining worlds?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate possible worlds by inverting learned sensor invariants
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions

Reader 27 can propose follow-ups without visiting every mask. Its
input family still has to come from somewhere. Constructing the
four-law table for n names as in reader 26 costs (2^n - 2)(2^n - 1)
entries per law. Extrapolate the allocation from the prior interface
before constructing anything large. Challenge the learner to invert
its own sensor rules to avoid this cost. No test observations or
scores train this stage. Parent effector and search weights stay fixed.

Supply the grammar of uniform experiments indexed by a name. Other
names are interchangeable. Each query includes or excludes the marked
name and includes all or none of the others. Remove invalid queries.
Let a Boolean decoder of the resulting readings predict the presence
of the marked name. For each inherited law use finite state closure
to check that the prediction is right for arbitrary numbers of other
active names. Keep failure witnesses, choose a least-cost common
measurement plan and write its decoders into the next reader. Decline
the write if no such plan exists.

Each raw bit belongs to only one coordinate for n at least three.
Therefore at most two decoded coordinates can be wrong. Supply the
generic operation of generating nearby binary strings and filtering
them against every observation. The procedure must produce the
entire uncertainty set for the four laws, including large supports.
Check the completeness argument and exhaust small instances independently.
Test a deliberately unobservable rule. Freeze weights, controls and
measurement protocol before testing transfer or scaling.

The new language and correction algorithm are supplied engineering.
The learned law-specific inverse and the choice of which readings
suffice are the candidate discoveries. Report the opening cost,
family construction cost and follow-up work individually. A bound on
the number of generated strings does not bound total machine time.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_inverse.py check
hardware dependency: none
