# Do the codes survive the removal of the first observation?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_five.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer the joint memory test to an independent two-stage evaluation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 and D16 games with shared tables and one message

Neon's public v5 suite at `65e9738a0` and the published baselines
were visible before this adaptation. This is an independent case
author and a public replication. Code for generating the cases is
visible, including its seed and method. Keep the task generator and
score functions out of codebook construction. No fit on these cases.
Seal the policy and all static tables before grading.

Compare the [cold ranking](FOUR.md) and [joint codes](JOINT.md)
unchanged on B4. The sender never gets a menu. The receiver gets
the public family, group, one message and the two probes, followed
by the purchased reply if it buys. Give neither a task ID. The
ranking only encodes the first action. It should often route well
but cannot certify a vote unless the last reply alone suffices.
Use its original choice even on an impossible menu. Record paid
refusals separately. For the full codes expect every solvable menu
and a refusal before spending on every impossible menu.

Apply the same mathematical construction to the D16 task with
32 group elements. Use the public function in the generator,
the parity of bit two of the rotation XOR the reflection bit.
Its behavior under adding eight differs from using a raw rotation
index as the answer. For routing send the exact set of globally
useful actions. For the joint task merge histories only if their
sets of useful actions agree and every such action still recovers
a unique vote over the union. Exploratory enumeration on the
public group gave a packing of 36 and a code with 49 messages.
Check every pairwise obstruction and every decoding condition
with the owner's separate group implementation.

These are mathematical controls. The learner supplied only the
B4 ranking. The family label lets the receiver select shared
tables. Count the certified fixed width by the complete alphabet
even if a given sample happens not to use its last message.
The width proof concerns every pair of distinct probes in the
full game. It does not concern the smallest code on 40 known
tasks. Keep this evaluation independent of the switch tests.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with the committed message and purchased reply, read, undo and verify SHA-256 restoration
repro: python -B run_five.py check
hardware dependency: none
