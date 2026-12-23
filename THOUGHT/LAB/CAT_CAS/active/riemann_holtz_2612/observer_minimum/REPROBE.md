# Select a past address after the final question becomes concrete

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_reprobe
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-bit cut is a diagnostic. Transfer returns the unrestricted output.
REPRO: python3 -B -W error reprobe_check.py --verify && python3 -B -W error reprobe_audit.py
Research-Gate: diagnostic theory, one candidate, no tuning. Hardware dependency: none.

[Autonomy](AUTONOMY_RESULT.md) disallows rereads. The graph returned
[ordered replay](REREAD_RESULT.md). Here there is no trace obligation.
A program sees addresses 0..6, crosses a cut with the suffix still
unseen, then sees the rest of the word and may selectively reread the
prefix. Charge every bit of input-dependent state, including dirty bits.
Target final tape bit zero after 16 sweeps at width 16. Seven addresses
are the seven nonconstant binary splits of four hypotheses up to complement.

1. Test whether one adaptive reread can replace two saved bits. Tile
   prefixes into groups of four. Compute each possible answer online,
   select the matching address, restore any dirty start. Compare no probe,
   one predetermined address per cut state, one adaptive address, and
   direct in-place evaluation. Count all hypotheses and address generation.
   Test exact optimality by checking if every four prefixes realize every
   answer pattern up to complement. If this fails report the actual bound.
   Test zero retained information by a suffix with odd column weight.
2. Exhaust all words and both tape starts at width 16. Break the probe
   and undo independently. Include a positive control where the suffix
   names one prefix bit. Charge compilation separately from verification.
   Derive the multiple-probe rank limit, including exact restoration.
3. Use the actual selector for all output bits in the unrestricted harness,
   widths 8 through 128. Test new words and both starts, compare a clean
   selector and fixed recovery. Stop after this one diagnostic. Credit
   a space win only if the complete uniform solver including temporary
   work beats the direct row and uses less than sqrt(T) by a fixed power.
   A smaller cut alone does not justify another round.
