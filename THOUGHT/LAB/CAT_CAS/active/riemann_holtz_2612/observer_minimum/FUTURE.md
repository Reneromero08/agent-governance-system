# What costs more, comparing states or proving equal futures?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B future.py --verify && python3 -B future_view.py
Research-Gate: diagnostic trial 029 · one conditional gain · stop local tuning

[Try the same commands on two states](future.html) · [Frozen protocol](FUTURE_PLAN.md) · [Standing question](GOAL.md) · [Previous experiment](SILENCE.md)

**The future can be the same even when the physical states differ.**
Of 360 pairs, 87 were physically identical and another 149 agreed forever.
Of the remaining 124, 93 agreed right now and diverged later. A physical
match is sufficient to stop. A physical mismatch leaves the question open.

The lamp-only test used 64.88 million QEMU ticks against 38.59 million
for the fastest tested direct method selected per seed and family. Even
using one fixed direct method, transitive closure, cost only 40.21 million.
Raw physical identity cost 0.82 million but would reject all 149 distinct
pairs with identical futures. Treating the current lamp as the answer would
accept all 93 delayed differences, including the 72 deliberate controls.

## A finite proof of an infinite statement

Give both paths the same continuation. Include doing nothing. Ask if
the binary lamp agrees for **every** finite continuation. Both paths start
at the same source of one stationary deterministic device with four
commands. All reachable states together have at most seven different
future behaviors. That promise is supplied, with no state labels or
prepared list of paths. The observer need not reconstruct a hidden state.

Let P(d) group states by agreement on all words up to length d.
P(0) groups by current lamp. P(d+1) groups by lamp and the four P(d)
successor groups. Once a round changes nothing, every later round is
identical. Otherwise each round adds at least one group. If the lamp
is constant everywhere there is one behavior. Otherwise we start with
two groups. Five more rounds exhaust the possible splits. A seven-state
chain where only the last state lights attains five for positions 0 and 1.

**The useful shortcut comes from observing variety.** Record a five-bit
profile for a visited state from its lamp now and after each command.
Finding r different profiles anywhere proves that P(1) already has at
least r groups. At most 7 − r more splits are possible. So agreement
through depth min(5, 8 − r) settles the pair. For example, seeing five
profiles and agreeing through depth three suffices. The [solver](future.c)
builds profiles from comparisons it had to make anyway. It pays for the
bookkeeping and retains a bit mask and the lamps needed for the next layer.
For a general bound M ≥ 2, replace five by M − 2 and 8 − r by 1 + M − r.
This works with any finite command alphabet.

The bound matters. On each of six separate eight-behavior chains, the
first difference took six commands. Every method using the five-step
cutoff falsely merged the pair. Unbounded indexed closure correctly
separated it. These cases test the assumption and stay outside scoring.

## Paired costs

Mean guest ticks per pair, rounded. Each row covers 72 pairs. **Direct**
selects the fastest valid method by total time for each group of twelve
at each seed. That retrospective choice favors the baseline. Physical
identity alone and the present lamp alone are incomplete controls.
Indexed closure has extra access to state numbers and transitions.

| Pair family | Physical identity | Direct | Lamp profiles | Indexed closure | Profile calls |
|---|---:|---:|---:|---:|---:|
| Same physical state | 8,984 | 6,095 | 124,103 | 19,631 | 404.7 |
| Distinct copies, seven behaviors | 666 | 346,515 | 86,146 | 20,326 | 404.7 |
| Distinct copies, one to three behaviors | 641 | 154,512 | 562,735 | 7,311 | 2,730 |
| First difference after 1–5 commands | 498 | 15,089 | 90,765 | 4,807 | 548.9 |
| Mixed paths | 623 | 13,788 | 37,380 | 1,892 | 180.4 |

The rich copies are the one positive result. **4.02×** by pooled ticks,
with direct/profile ratios from 3.44 to 4.53 across the six seeds.
43 pairs finished after three steps, 28 after four, one after five.
The median profile/direct ratio was 0.244 with maximum deviation 0.047.
No other family passed the frozen 5% margin. Cold-start translation
particularly affects the first family. Comparing two short timings there
does not establish a difference in primitive cost.

**Check for a table artifact.** Direct closure ran out of room on 34
of 72 rich pairs, all with 21 physical states. It then paid for both
attempts. Splitting the recorded results after the fact gives 8.14×
on those 34 and only 1.24× on the 38 that fit. One seed reversed on the
latter subset. The 16-entry limit is an implementation choice. A more
compact direct table could change the outcome. With state IDs, direct
closure already costs 4.24 times less than profiles on rich copies.
Against only exhaustive terminal orders, profiles saved 47.5% across
all pairs, but that excludes the stronger physical comparison methods.

## What the direct tests can do

A terminal request replays the entire word from source and returns
one bit. Holding a word replays it, returns its lamp and stores its
endpoint inside the instrument. Comparing replays the second word
and returns one identity bit. No endpoint index is given to the five
direct methods or the profile test. The indexed control alone sees IDs.

- Enumerate all continuations through five, short or long first. A third
  method tests physical identity once before short search.
- Traverse the paired tree depth first. Prune an entire branch when its
  endpoints become physically identical. Otherwise compare their lamps.
- Process pairs breadth first. Store access paths for up to 16 physical
  states, with at most 15 links joining different groups. Expand only
  those links. If a pair is already connected at depth d, every link
  connecting it was found at depth at most d. A separating suffix of
  length at most 5 − d would separate at least one such link. Its
  children therefore cover the obligation. At depth five only lamps
  matter. On table overflow pay for a fresh exhaustive short search.
- Indexed closure uses the same transitivity with up to 21 explicit
  states and no depth cutoff. It pays to initialize and clear its table.

## How hard can observation alone be?

For the empty path versus one fixed command A on an all-dark device,
the exact worst requirement along that transcript is **2,389 terminal
queries and 12,516 replayed actions**. This is a separate query bound,
not a timing result. It allows arbitrary probe words and no identity port.

1. Every word w of length zero through five could be the only word that
   lights. A prefix chain followed by a sink needs at most seven states.
   Then w and Aw differ. An exact algorithm must ask each such w on the
   dark transcript. That forces 1,365 readings and 6,372 actions.
2. For every length-five w, a seven-state machine can light precisely
   when the last six commands equal Aw. It remembers the longest prefix
   of Aw that is still a suffix. The two paths disagree after w. Every
   such ending needs a separate probe of at least six commands, adding
   1,024 readings and 6,144 actions even with arbitrarily long probes.
3. Querying exactly those two sets covers both paths through depth five.
   If all readings are dark, stop. On a light one may fall back to a
   complete pair test. The measured sweeps repeat overlapping words
   and cost 2,730 calls on agreement. The [audit](future_audit.py)
   checks both sets, their transition rules and coverage.

## What we charged and checked

[Raw boots](future_boots.json) · [Cost ledger](future_costs.json) · [Paired ratios](future_pairs.json) · [Gate](../../../../_research/gates/observer-minimum/029.result.json)

Six seeds, twelve headless reduced-priority boots under QEMU 10.2.1.
One ordinary and one metered build per seed with identical solver object
code. Two opposite method orders per case. A third order renumbers the
device and complements unused guards. All 19,764 guest decisions including
controls matched their expected verdicts. All exact methods were correct
within the promise. Product search, independent full-table refinement
and backward distinction agreed. The host reconstructed all metered call
counts, action counts, lamp samples, comparisons and rolling trace checks
from explicit paths. The rolling checks are diagnostics. The proofs above
supply the exactness argument.

Ordinary elapsed guest ticks cover input paths, initialization, replay,
sensing, bookkeeping, fallback, clearing, reference retirement, answer
publication and grading. The profile test used 307,344 calls and 2,152,794
actions versus 190,790 calls and 1,332,326 actions for paired direct.
The latter sampled 138,513 lamps and compared endpoints 52,277 times.
The guest timer measures elapsed work under emulation, not retired
instructions. No model construction or calibration is prepaid. The
seven-behavior promise and the instrument itself are assumptions.

Zero dirty bits. Maximum charged clean storage per method was 240 bytes
ordinary and 248 metered, including registers, stack, sensor and output.
The whole read-only load rounded to 20,480 bytes against 61,568 allowed.
The separate grader, inactive method storage, trace counters, serial
output and 4 KiB guard region are harness resources. Guard checks and
serial output occur outside decision timing. Fixture preparation took
0.028 s and builds 1.764 s. Total boot-to-exit times including harness
and decisions were 1.471 s ordinary and 1.668 s metered.

Verify with the commands above from this directory. The [launcher](future_run.py)
records one frozen batch and refuses to overwrite it. The [replay](future.py)
reconstructs the ledger without another boot. Stop local tuning. The
remaining question is when the computation itself already produces a
reusable proof of future agreement, with its maintenance charged.
