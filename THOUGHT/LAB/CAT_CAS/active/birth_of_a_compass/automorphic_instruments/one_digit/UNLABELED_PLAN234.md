# Can a shuffled collection supply its own orientation?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bound234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes

### Claim fixed before revealing the new labels

Use the [free Gaussian model](PAIRS233.md) with independent real weights
in $[-2,2]$, exact angles and heights, 10 ppm individual errors and a
positive common gain within each row of each reader. Readers receive
independently shuffled copies of the same multiset. There is no shared
row index, gain, arrival time or oriented reference. Bob's one unknown
reflection is constant. Alice sends one message before Bob answers in
his own frame. A zero decision is a refusal and does not consume a
feedback message.

Let $x$ be the list of true differences at $2\pm i$. Sort it and form
$J_i(x)=(x_{(i)}+x_{(N+1-i)})/2$ from outside in, through the middle.
Write $\rho=\max|J_i|$, $k=\lceil N/2\rceil$, $T=E_A+E_B$. A global
reflection negates these $k$ entries. Alice sends the index of the
largest entry if it exceeds $T$, otherwise zero. On nonzero messages
Bob uses the sign at that rank in his list. On zero he reverses the
sign of his largest absolute entry if it exceeds $2T$, else withholds.

Predict no errors under the stated model. Predict no refusals when
$\rho>\max(2T+E_B,T+E_A)$. Conjectured exact minimum one-way
alphabet on the promised class is $k+1$ when $N$ is at most the bound
below. The proposed lower proof uses the antipodal cover theorem on
a cube of reflected Gaussian pairs, even with access to more angles.
No such necessity is claimed for a particular catalogue.

### Measurement budget

[Two instruments](bound234.json) use one signed pair each, $n=\pm4m$.
Their indices and heights were selected on the model using the
[odd projection bound](ANCHOR233.md). They were chosen before the fresh
samples. Search over $m=1,\ldots,158$ in thousandth height increments
using fundamentals through real coordinate 12, the first target overtone,
and the noise allowance suggested these rows. Only the integer filters
and their full tail checks enter the result.

| Setting | Alice $(m,t)$ | Bob $(m,t)$ | $E_A$ | $E_B$ | Promise on $\rho$ | Max $N$ for lower proof |
|---|---|---|---:|---:|---:|---:|
| Low | 128, 2.449 | 16, 1.866 | .02632 | .02310 | at least .125 | 32 |
| High | 128, 48.993 | 4, 48.789 | .01555 | .01415 | at least .08 | 50 |

### Paired controls and transfer

1. Reuse [the earlier 48 products](panel233.json) without a designated
   anchor. Alice uses the four-pair difference, Bob the norm-five
   filter at height 1. Independently permute both and mask the gain.
   Repeat with every reflected twin included, making 96. Compare the
   collective code to selecting the largest absolute difference with a
   single sign bit, asking for an isolated rank and a diagnostic using
   both lists. Bob accepts an absolute rank only if his value exceeds
   $T$ and differs in magnitude from both neighbors, when present,
   by more than $2T$. He chooses the first qualifying rank. A rank
   request requires another message. Score the actual row identities.
   Test the unsafe rule that selects the highest signed value locally.
   Apply the correction to the same 305 issued signs under reversal.
   A separate near-twin witness will perturb one split weight inward
   by .001 while retaining the same reports. Test all votes for both
   possible frames. These are retrospective comparisons.
2. Seed the [lattice producer](panel234.py) from the commit adding this
   document. At each of 3, 4, 8, 16, 32, 48 and 50 rows draw 12 catalogues.
   Use new angular powers starting at 772 by fours. Frequencies are one
   plus the first two hash bytes modulo 4096, in units of 1/32. Apply
   separate shuffles and log gain offsets to each reader. Require the
   same lattice error enclosure as before. Grade clean and one pressure
   test driving every measured difference toward zero by the full
   9.5 ppm error in opposite directions on its two log readings.
   This single trial does not claim worst-case coverage. Charge two
   trillionth ticks of rounding inside the stated error ceilings.
3. [Replay](PICARD230.md) the six known Picard levels on those new
   sites, taking one lift per level in all 64 combinations, plus the
   full 12-row mirror control. Retain original spectral and local
   assumptions. Check using the [existing independent even
   enclosures](correlate233.json). These are numerical replays, not
   64 independent physical samples.
4. [Freeze](blind234.py) the arrays, decisions, and two raw sign tables
   before extracting fresh local coefficients. With the same fixed
   relative orientation, apply each nonzero decision as a multiplier
   to separate predictions at $3+2i,4+i,5+2i$ using the previous
   height-one filters. Use 48 additional new products and the previous
   twelve Picard views. Count predictions once, with no multiplication
   of evidence by the number of calibrations. Refusing orientation
   suppresses all ordered predictions. Score sign errors, unresolved
   reference intervals and abstentions separately. Scores for the two
   frames and perturbations are paired.
5. Public seeds allow reproducibility. Blinding is procedural. The sign
   protocol sees only two independent unordered scalar lists. Alice's
   encoder receives just her list and the public tolerance. Bob receives
   his own list, that tolerance, and the symbol. The diagnostic with
   both lists compares the two sorted arrays under each possible sign,
   at maximum discrepancy $T$. None of its results enter the protocol.

carrier: catalytic_tape
geometry: outer rank pairs of unlabelled angular differences under a shared reflection
tape-native loop: read two disjoint pairs, exchange a rank symbol, recover orientation or abstain and test other primes
repro: bash ../compass_cpu.sh bound234.py --check
hardware dependency: none
