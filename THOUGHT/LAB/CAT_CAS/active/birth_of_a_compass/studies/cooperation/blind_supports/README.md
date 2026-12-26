# Recover a minimum purchase from faulty observations

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 discover a minimum common decision from incomplete faulty calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting

**A Compass can certify the cheapest working controller while
thousands of different calibration tables still fit its readings.**
In one eight-target case, 37 single-symbol readings left two cells
unresolved. Each admitted 64 possible supports. The same 54-copy
plan worked across all 4,096 completions. [Replay](controls.json)
checked the combined supports on all 29,720 assignments of private
label and up to two inverted deployment replies.

This is a statement about incomplete calibration under known interface
rules. The reader receives no signal table, ordering, connectedness
promise, price or block labels. It knows which two receivers to ask,
the family addresses, private markers and a limit of two genuine
letters per target at each receiver. The example was clean. On other
runs the reader had to allow for a single substituted observation
across all cells.

## How it knows when to stop

For each channel keep the letters every surviving explanation requires
and the letters some explanation permits. The two graphs serve
different purposes.

1. Find disjoint groups that **must** be connected at both receivers.
   Each forces a separate extra purchase by the
   [earlier obstruction proof](../../geometry/two_paths/README.md).
2. Build an actual plan that tolerates **every possible** letter,
   even when several channels could never all be wrong at once.
3. Stop when that plan costs exactly the lower bound.

A lower witness and an executable upper plan at the same price certify
optimality in every compatible table. Either witness alone leaves a
different question open.

## What the trials cost

Each reader received the same 576 cases, with fresh per-cell streams
coupled across policies. One call returns a single six-bit symbol.
Calibration calls and installed copies are separate budgets.

| Reader | Certified | Calls | Released before full calibration |
| --- | ---: | ---: | ---: |
| Complete both rows | 576 | 118,003 | 0 |
| Cycle and stop on proof | 576 | 117,567 | 91 |
| Focus on unresolved groups | 576 | 117,505 | 91 |

The focused reader saved **0.42%** of calls. The benefit of knowing
when it can stop is real in these cases. Its advantage over cycling
was fragile. With one substituted reading at a fixed address, focusing
saved 78 calls over cycling. In a [fresh diagnostic](ordering.json)
with the address randomized it **cost 66 more**. Use cycling with
the certificate as the simpler default for this experiment.

The [controls](controls.json) include a case where treating only
observed letters as possible led to an unstable question with zero
deployment errors. When each channel kept repeating just one letter,
the conservative reader abstained after 512 calls. Without a bound
on support size or another source of negative information, the full
exterior alphabet remains compatible with every finite sequence of
positive observations. Then only the universal private price can be
guaranteed.

The [placement experiment](../../inquiry/placement_gap/README.md) tests the converse.
All compatible tables can agree on the minimum price while requiring
different purchases to reach it.

## Evidence

* [Protocol](PROTOCOL.md) registered at `0ae21c33`. [Methods and limits](AUDIT.md).
* [Paired results](results.json) and [independent controls](controls.py).
* [Lean](Evidence.lean) and [FormalGen](proof.json) cover count
  thresholds, transcript transfer and the universal fallback. The
  main campaign used sampled fault assignments. The explicit
  4,096-table witness and twelve controls used exhaustive checks.

```sh
python3 -B experiment.py --check
python3 -B controls.py --check
python3 -B ordering.py --check
python3 -B proof.py --check
```

carrier: catalytic_tape
geometry: forced and possible support intersections across incomplete calibration
tape-native loop: borrow, disturb, extract, restore, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
