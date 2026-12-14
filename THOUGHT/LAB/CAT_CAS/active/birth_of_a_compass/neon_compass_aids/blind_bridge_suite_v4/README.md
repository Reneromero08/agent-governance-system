# Blind Bridge Suite v4 (Equal-Confidence / Memory-Compression Transfer)

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B verify_suite_v4.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 blind memory-compression and equal-confidence opposite-choice transfer suite
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic blind challenge answering COMPASS-20261214060738

36 catalytic tasks (`30` solvable + `6` impossible/aliased refusals) testing whether a
blind planner retains enough Stage-1 history (`<= 5` bits) to choose the unique resolving
Stage-2 probe from a paid menu when Stage-1 confidence is strictly `50/50` across all replies.

```text
carrier: catalytic_tape
geometry: B_4 conjugation collision poset + 5-bit coset routing menus
tape-native loop: borrow 64 dirty bytes -> XOR query transcript -> uncompute -> verify SHA-256 (36/36)
repro: python -B verify_suite_v4.py
hardware dependency: none
```
