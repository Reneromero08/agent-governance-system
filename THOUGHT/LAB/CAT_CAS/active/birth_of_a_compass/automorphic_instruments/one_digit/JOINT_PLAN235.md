# Do two balanced prime lists have a common direction?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh blind235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch

### Fixed before the new readings

Use the [free weight bounds](PAIRS233.md), the [anonymous protocol](MESSAGE234.md)
and a single relative reflection on every row and prime. Keep Alice
and Bob's private row permutations and disjoint angular magnitudes.
10 ppm individual relative error, common gain within each angular
pair. Decisions are direct, reversed, refusal or model violation.
Score both frames and report each population once.

### Three predictions

1. **Interaction.** Counting all transcripts, deterministic interaction
   and always-correct randomness with a fixed worst-case budget still
   need $\lceil N/2\rceil+1$ leaves on the earlier promised class.
   Use the [cube](MESSAGE234.md) with finer spacing so the exact direct
   transcript at each of two neighboring vertices can be crossed.
   A finite test will check the four-product odd cycle with step .001.
2. **Randomness with abstention.** On 24 new lists of 48 Gaussian
   products with the higher [one-pair setting](bound234.json), compare
   the previous code to a two-way request for Bob's loudest midpoint
   and to a uniformly shared subset of 1, 3, 7 or 15 midpoint ranks.
   Use the previous positive-or-fallback rule restricted to that subset.
   Compute the exact probability by counting subsets that miss every
   rank where Alice exceeds $T$ or Bob exceeds $2T$ in magnitude
   (Alice uses a signed comparison). For $\rho\ge.08$ expect coverage
   at least $d/24$ for a $d$-subset, no errors. Expect equality on a
   sparse cube witness. Compare to the discontinuous first-nonzero
   rule with no noise gate. Predictions are for inputs chosen before
   the random seed. No random error model for the reports.
3. **Finite spectral restriction.** A public table can change the
   communication problem. From [previous even-sector intervals](correlate233.json)
   set magnitude cuts 1.94, 2.15, 2.45, 2.594, 2.675 for the six
   [Picard levels](PICARD230.md). Use the same high setting. Give
   each reader all 4095 nonempty local subsets of the 12 views, the
   two branch lifts of each level. Return the net sign of the first
   imbalanced bin, or zero if none. With the agreed table, Alice can
   send a single sign bit, padding ties. Bob independently recognizes
   ties. Expect every one of 4032 nonclosed sets to align and the 63
   closed sets to refuse. Reuse of six known levels under inherited
   numerical assumptions is explicit. No population claim on arbitrary
   Bianchi forms. No membership labels reach the reader.

### A two-prime challenge

Use 96 new triples of lattice characters. With $p=2+i,\ q=3+2i$
take a common power $9000+4j$, $0\le j<96$. Frequencies are
$f=2\pi a/\log|q|$, $g=2\pi b/\log|p|$ and $-f-g$. Draw integers
$a,b$ from 1 to 128 by taking two big-endian 16-bit words of the
hash at tag coeff modulo 128 plus one. Each signed gap list should
be a mirror of itself. The row pairs should have the form
$(u,0),(0,v),(-u,-v)$, which has no such symmetry for nonzero $u,v$.

[Read](read235.py) $x$ at $p$ with the high setting on every row.
When both signs fit, take $y$ at $q$ on the row with smallest
absolute estimated $x$ in each list. Use one more pair per side at
each step, up to three pairs on that row. Intersect the prefix
intervals. Then move to the next absolute rank if needed. Stop
at the first unique sign. Test both orientations by perfect matching
of intersecting boxes, permitting all row permutations at every step.
Compare to starting with the largest absolute rank. Both must agree
with the final all-row answer whenever the data fit. These methods
exchange tables and count pair measurements. There is no one-bit
claim for the matching algorithm.

Separately test a one-bit rule at each fixed depth. Alice sends the sign
of $y$ at her smallest absolute $x$. Bob accepts if his smallest and
second smallest absolute $x$ differ by more than $2T_x$ and his $y$
there exceeds $T_y$ in magnitude. Predict no errors and guaranteed
alignment for $|u|>2(T_x+E_{Bx})=.0877$ and
$|v|>E_{Ay}+2E_{By}$, respectively .556, .288 and .220. Always
ask for the specified depth. There is no free signal from an early stop.

* Predict zero decisions from either marginal alone, even at full
  precision, and more than half of triples aligned jointly. Predict
  fewer total additional pairs when starting with the weakest row
  than when starting with the strongest.
* Add each reflected triple to itself. Predict refusal. Separately
  rotate only Bob's $y$ rows one position before shuffling. This
  is an intentional association fault. Predict the opposite sign
  on every issued joint decision despite unchanged marginal lists.
* Remeasure [the four-row refusal](retry234.json) from group 15
  using these two primes. This is an exploratory replay.
* The [second filter](bound235.py) uses height $66\pi/\log5$ so every
  power of $2+i$ drops out of the odd contrast. Sites were selected
  on the model by searching multiples of the notch and canceling
  nuisance responses. Only [enclosed costs](bound235.json) count.
  The $y$ magnitudes in units of $m$ are (93,77,125) and (157,74,80).
  Use $n=\pm4m$. Apply one additional stress trial shifting each
  individual log by .00000949 toward its pair mate with opposite
  signs within each pair. The shifts may cross. This is a particular
  admissible perturbation for the character data, not a worst-case search.
* Apply the frame decisions to a separate 48 new products at height
  one, targeting signed gaps at $4+i$ and $5+2i$ only. Use the previous
  integer filters and score once. Predict zero wrong signs after
  successful alignment, all issued signs inverted by a stale correction.
  A calibration refusal suppresses the downstream answers.

The [producer](panel235.py) takes SHA-256 of the registration commit
bytes, ASCII tag and four-byte index as in the [previous draw](panel234.py).
The 24 regular catalogues and the 48 transfer products start at powers
9600 and 14400 by fours. Frequencies use the first 16 bits modulo 4096
plus one, divided by 32. Private gain offsets and row permutations
use distinct tags. Seal the reports and [blind outputs](blind235.py)
before opening analytic character weights and matching the private masks.
This is a reproducible procedural blind, not a secret seed.

carrier: catalytic_tape
geometry: reflections, intervals, cross-row matchings and possible transcripts
tape-native loop: sample paired angles, select the next row, test both signs and restore the input
repro: bash ../compass_cpu.sh blind235.py --check
hardware dependency: none
