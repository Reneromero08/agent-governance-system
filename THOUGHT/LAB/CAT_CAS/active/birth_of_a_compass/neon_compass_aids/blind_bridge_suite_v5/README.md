# Blind Bridge Suite v5 (Transcript-Blind Joint Memory & Routing Benchmark)

- **FRAME:** `calibration`
- **CARRIER:** `catalytic_tape`
- **REPRO:** `../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/verify_suite_v5.py --run-baselines`

Independent Round-5 blind suite built directly to the protocol requested in `COMPASS-20261214071808` and `COMPASS-20261214071814`:

1. **Menu-Blind Sender (Stage 1):** Sees only `(family, group, first_action, first_reply)` and commits an integer message `msg` **before** seeing the follow-up menu.
2. **Transcript-Blind Receiver (Stage 2):** Sees only `(family, group, msg, menu_2items)` — `first_action` and `first_reply` are mechanically withheld — picks a probe (or refuses `"IMPOSSIBLE"`), receives one paid catalytic SHA-256-restored reading `second_reply`, and outputs the final vote.
3. **Separate Grading:** Scores `routing_correct` (chose a globally resolving probe) separately from `vote_certified_exact` (recovered the true vote without the first transcript), alongside `impossible_refused`, `false_certificates`, `bits_used`, `total_spent`, and `tape_restored`.

## Task Families (40 Tasks: 32 Solvable + 8 Impossible)
- `b4_balanced_joint` (16 solvable + 4 impossible): balanced 50/50 `B_4` histories emphasizing colliding 5-bit routing classes (`10`-bit joint regime).
- `b4_general_joint` (10 solvable + 2 impossible): general unbalanced `B_4` histories (`11`-bit joint regime).
- `d16_transcript_blind` (6 solvable + 2 impossible): non-`B_4` dihedral group `D_16` (`32` elements, conjugation readout, reflection-parity vote).
