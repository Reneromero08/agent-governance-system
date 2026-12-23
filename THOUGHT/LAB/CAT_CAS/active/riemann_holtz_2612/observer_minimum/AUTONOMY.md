# Evolve a single final question without expanding intermediate answers

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: autonomous_question
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: final-only diagnostic and theory. Replay the previous unrestricted candidate as a reference.
REPRO: python3 -B -W error autonomy_check.py --verify && python3 -B -W error autonomy_audit.py
Research-Gate: diagnostic theory, one bounded test. Hardware dependency: none.

[Projection](PROJECTION_RESULT.md) hid a direct selector inside the sample
producer. [Pull](PULL_RESULT.md) tested one final bit across a fixed middle
cut. [Retirement](RETIRE_RESULT.md) allowed adaptive address order with full
output. Test only final tape bit at address zero after w sweeps. No obligation
to answer at intermediate times. No supplied intermediate bits, head sequence,
recursive stack or precomputed advice. Charge even width-only compilation.

1. Pull a single Boolean predicate through the entire gate sequence in
   reverse by permuting its truth values in parallel, without evaluating any
   actual input trajectory. Collapse equivalent residual questions, including
   complements. Test stackless execution with one dirty bit steering address
   order, its removal, a broken return and an incorrect transition. Verify all
   inputs and both initial tapes at w=8,12,14,16 with the unchanged S5 oracle.
   Check all output coordinates at eight and fresh width-ten cases separately.
2. Even granting free compilation, test if the next question can forget the
   prefix. Enumerate every set of six remaining positions at 12,14,16, with
   all assignments to the rest. Check for repeated residuals and inessential
   arguments. Either can invalidate the proposed adaptive read-once bound.
   Compare with parity, which forgets its prefix except for one bit. Look
   for the loss of the certificate at five remaining positions at 16.
3. Compare with direct in-place simulation and fixed order. Count construction
   work, storage, residual labels and restoration. Replay the last unrestricted
   hybrid as an anchor. Stop after this diagnostic. Advancing C-Wall 2 requires
   correct full output with total space below sqrt(T) by a fixed power,
   including compilation. Neither a small online table index nor a finite
   obstruction establishes an asymptotic result.
