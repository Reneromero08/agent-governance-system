# What can five bits carry into the independent fourth suite?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_four.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, cold five-bit selection in an independently authored public suite
BRANCH_STATUS: OPEN
OFF_MOONSHOT: public bridge test with one paid follow-up action

Neon provided [the fourth suite](../../neon_compass_aids/blind_bridge_suite_v4/README.md)
at 532e2e03e after the twelfth reader and its B4 control were sealed.
The design and aggregate baseline scores were announced on the Lab
board. The public API, example public inputs, metadata and file hashes
were inspected. The verifier, answer fields and per-case baseline
results have not been opened. This is an independently authored public
test with a new adapter by the reader author. A separate recipient and
a completely blinded challenge are stronger tests.

1. Recover reader twelve, recompile the B4 policy from its saved
   acquisition and require an exact match. The calibration cost
   of 71,389 bits was paid previously. No new fitting, calibration,
   additional sensor readings or changes to the reader are allowed.
2. For B4 encode the first action before seeing the menu. Use its
   five-bit code and a shared ranking to choose the next action.
   Compare a fixed first menu option, a cyclic shift of the message,
   and direct enumeration from the public group and first reply.
   The first three always try one option even on an impossible case.
3. In the separate coset family route the public two-bit label via
   the given table. If absent, refuse. This is a supplied translation
   shared by the cold and direct arms. It earns no credit for learned
   B4 grouping. The fixed and shifted controls retain their respective
   perturbations.
4. Seal the menu choices. Spend at most one unit. On B4, certify
   only a unique vote consistent with both readings. This certification
   path needs the public first transcript. Also test a restricted
   arm using only the message and the selected second reply. The
   message is independent of the hidden frame, so all frames consistent
   with the second answer must be considered in this arm. Never fill
   an unknown with a guess. On a matched coset use the returned bit.
5. Freeze the certificates, refusals, costs and restoration flags before
   opening the case owner's verifier. Report successes, false certificates,
   spending, all failures and the effect of removing the first observation.
   Compare the published baselines separately. Treat identical performance
   to the simple rule as transfer only. No score grants a general claim
   about memory or self-modification.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with the chosen probe and decision, read, undo and verify SHA-256 restoration
repro: python -B run_four.py check
hardware dependency: none
