# Nonlinear motion changes the answer and admits a different shortcut

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bend_constants.py && python3 -B bend.py --verify && python3 -B bend_audit.py
Research-Gate: diagnostic nonlinear mechanism and stopped timing trial 014

[Linear wave](WAVE.md) · [Frozen protocol](BEND_PLAN.md) · [Guest](bend.c) · [Timing ledger](BEND_TABLES.md) · [Decision](../../../../_research/gates/observer-minimum/014.result.json)

**The old nearest-pattern rule can fail. The new direct shortcut won all
36 paired QEMU timings.** Saturation makes the order of interactions
matter while narrowing the information needed by later interactions.
To predict the rest of the motion, direct needs the cheaper of two costs
and one of three possible differences at each block. The choice of
noise model also made the sender ambiguous in a way no decoder can fix.

## What changed

The old question was nearest signed parity pattern by Hamming distance.
Keeping that exact objective would keep every valid direct solution.
Here the patterns and packed input are unchanged. A single flip costs one.
Flipping an aligned dyadic interval of length 2, 4, ... up to N costs two.
Intervals can nest. This models a shared disturbance across a group. We
chose these costs as a testable model, not a fitted channel likelihood.
Minimize total cost, then pattern index k, then sign b. Emit the cost
and the chosen message. The uncapped control solves the original task.

Carry two heights at each site, the cost of matching a pattern with normal
and inverted phase. At input bit x these are (x,1−x). Mix two neighboring
sites (u,v), (w,z) into (u+w,v+z) and (u+z,v+w). The second site considers
the pattern that changes sign across the two halves. Apply this map to
**each** new site before routing to the next layer.

    P(a,b) = (min(a,b+2), min(b,a+2))

Inductively a cheapest explanation either uses no inversion of the
current interval or pays two to invert it and takes the opposite
explanation. Two inversions of the same interval cancel. This proves
the recurrence for the external edit cost. No final decision steers
a later tick. The physical version cycles the axes, as in the previous
wave. The second version changes the stride to follow the same pairs
without moving them. Both use a nonlinear, dissipative discrete map.
It is not a continuous oscillator or evidence of an analog speed gain.

### Two ways to detect the nonlinearity

- P(0,2) = (0,2) and P(0,4) = (0,2). Doubling the input need not
  double the result. The shape depends on which side of the band a
  site reaches. With the cap removed, every final height reverted to
  the corresponding ordinary Hamming distance.
- Order matters. On the 32-site word `ed6e52de` reverse the five bits
  of every site address to reverse the axes. Map output indices back
  before comparing. Hamming costs agree everywhere. Messages 10 and
  40 have block costs 10 and 14 in the original order and 12 and 10
  in the reverse order. The selected winner changes and each selected
  message is strictly suboptimal in the other order. Here and below
  message numbers are 2k+b and input bit zero comes first.

On `dabe1c12850cd940` the 64-site Hamming winner is 61, with distance
23 versus 25 for message 97. The block winner is 97, at cost 21 versus
23 for message 61. Both winners are unique. This rules out using the
old winner unmodified. The full Walsh transform remains invertible.

## What a direct decoder can forget

At two sites both heights have the same parity. Adding heights preserves
that property and the cap changes a value only to its mate plus two.
After each interaction the difference is therefore −2, 0 or +2. Subtract
the smaller height from both. Only (0,2), (0,0) or (2,0) remains.
Adding the same constant to both heights shifts both outputs by that
amount, including through P. All removed minima can be summed once.

Split the pattern index into its low three bits and the rest. For each
of eight low indices, every input byte yields a base and one ternary
digit. A high-index choice can only exchange a byte's phase costs.
The upper problem now has 3^4 = 81 or 3^8 = 6,561 possible keys. One
lookup returns the best upper index, sign and extra cost. Compare the
eight final candidates with the original tie rule. No upper trajectory
is required at runtime. The two versions use a loop or fixed-size code.
A third direct arm only tabulates the first three stages and continues
in place. Even this partial shortcut had lower median task time than
either motion arm in all six families.

The complete upper table grows exponentially with the number of blocks.
The three-state reduction itself holds recursively at all lengths.
A larger table failing to fit would not demonstrate irreducibility.

## Exact answers versus recovering a sender

Six boots provided 3,072 jobs per row. All five implementations agreed
on the message and cost in 18,432 original and 18,432 complemented jobs.
The two full trajectories matched the independently computed phase
costs. No input or guard failures occurred. “Changed” counts different
messages from ordinary nearest decoding. “Strict” counts the old choice
having higher block cost. The final two columns count original senders
recovered with identical tie handling.

| Sites | Input | Changed | Strict | Block ties | Block recovered | Hamming recovered |
|---:|---|---:|---:|---:|---:|---:|
| 32 | Uniform | 632 | 138 | 1,758 | — | — |
| 32 | Single flips | 0 | 0 | 0 | 3,072 | 3,072 |
| 32 | Burst | 1,772 | 0 | 3,072 | 802 | 787 |
| 64 | Uniform | 1,337 | 569 | 1,658 | — | — |
| 64 | Single flips | 0 | 0 | 0 | 3,072 | 3,072 |
| 64 | Burst | 1,939 | 0 | 3,054 | 751 | 789 |

The 707 strict losses on uniform words establish a change in the
objective. There were **zero strict losses of the Hamming winner on
the planted samples**. The 3,711 changed burst decisions selected
different tied minima. The new rule recovered 1,553 of 6,144 burst
senders versus 1,576 under Hamming. No practical recovery gain here.

### Four senders can produce the same word

This was a limitation of the chosen burst generator, discovered after
measurement. It picks one of four eight-site blocks at length 32 or
two distinct blocks out of eight at length 64. Before the additional
point flips, enumeration gives the following counts.

| Sites | Message and burst choices | Distinct received words | Possible senders per word |
|---:|---:|---:|---:|
| 32 | 64 × 4 = 256 | 64 | 4 |
| 64 | 128 × 28 = 3,584 | 896 | 4 |

For 32 sites, represent a constant block by one digit. Receiving 1000
can mean 0000 with the first block flipped, 1100 with the second,
1010 with the third, or 1001 with the fourth. All four are legal.
At 64 sites the flipped pair of block addresses lies in three different
four-point affine planes among the eight addresses. Exchange the pair
for the other two points in any one plane and flip the sender by that
plane's indicator. Each indicator is a permitted affine pattern. The
observed word stays fixed. The exhaustive counts verify both cases.

Under independent uniform sender and burst choices the four
explanations are equally likely. Even revealing the later point-flip
mask would only let a decoder return to that four-way ambiguity.
Expected sender recovery from the word alone is at most 25 percent
under that model. Finite sample rates can differ. This is a property
of this generator, not a limitation of general burst correction.

## Time and resource ledger

Ratios divide the faster motion by the fastest direct aggregate within
each boot. Spread is maximum absolute deviation from median across six
boots. The last column reselects both winners after adding the common
answer and integrity check. Smaller is better.

| Sites | Input | Task ratio ± spread | With checks |
|---:|---|---:|---:|
| 32 | Uniform | 4.338 ± 1.361 | 1.340 |
| 32 | Single flips | 4.708 ± 0.269 | 1.323 |
| 32 | Burst | 4.699 ± 0.111 | 1.326 |
| 64 | Uniform | 7.307 ± 1.112 | 1.709 |
| 64 | Single flips | 8.308 ± 0.408 | 1.746 |
| 64 | Burst | 8.219 ± 0.233 | 1.742 |

- Frozen at bca6656d2. Six fresh headless QEMU 10.2.1 boots with
  reduced CPU and I/O priority, GCC 15.2.0, seeds 14251–14256.
  Total host boot-through-exit time was 2.716 seconds excluding builds.
  Each boot had 512 jobs per family and size. Method order rotated
  per job and reversed on alternating boots. Single-flip samples
  had N/8 distinct flips. Burst samples added N/16 distinct single
  flips after the block inversions.
- Equal 256 clean bytes each, including 224 stack bytes and 32 register
  bytes. Largest stack including dispatch was 188 for motion and 180
  for direct. Two byte fields per site suffice since no partial cost
  exceeds 64. The independent oracle uses separate harness storage.
  Zero dirty bits used. All 4,096 guarded bytes checked after each job.
- Common page-rounded read-only image 36,864 bytes under 61,568. Writable
  guest segment 17,804 bytes including harness, verifier and stack.
  Universal constants total 19,576 bytes including 4,096 for local
  pairs, 2,048 for base and digit, 13,284 for upper answers and 148
  for swaps. [Build work](bend_constants.py) covers 256 octets × 8
  low patterns and 81 × 4 plus 6,561 × 8 upper patterns with both
  phases. No fixture preparation or training is hidden in these tables.
- Guest TSC timings include stack clearing, dispatch, input access,
  encoding, all evolution or table work, selection, output and return.
  The separate check compares the message, cost, input, stack guards
  and full tape. Fixture generation, reference construction, diagnostic
  field replays, complementary trials, serial logging, offline constant
  generation and boot are outside both task metrics. No runtime calibration.

[Replay](bend.py) checks the [raw serial evidence](bend_boots.json),
constants, source hashes, stack and [scores](bend_costs.json).
[Independent audit](bend_audit.py) enumerates all 128 subsets of aligned
internal intervals at eight sites, verifies all 4,096 small phase scores
and 6,642 upper keys, and reconstructs every timing ratio and fixture
signature with that separate solver. It also checks the order witness,
the unique-winner example and sender ambiguity. [Gate input](bend_pairs.json).

Stop local tuning. The old shortcut failed for some inputs and the new
geometry created a smaller state for the direct method. This trial gives
no evidence for an unrestricted barrier to shortcutting.
