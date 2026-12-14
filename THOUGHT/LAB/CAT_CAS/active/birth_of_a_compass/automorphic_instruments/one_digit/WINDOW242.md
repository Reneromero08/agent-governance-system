# Teach the Compass when it can skip a triple

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay_window.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 safe acquisition and collision detection for a limited observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibration of the Compass on measured Picard data
OFF-FRAME: screen possible parity conflicts on probe 7 under declared scalar bounds

**Ask for x first. If three readings are too far apart, there is
no need to buy the rest to check this particular warning.** The
[probe-7 reader](compass_window.py) does this as a rule derived from
measurement tolerances. It has no table of special waves, band numbers
or dangerous triples.

![A kept group of three and the number of checks](WINDOW242.png)

For instance, the 33,415th all-new group (zero-based index 33414)
gave x readings 1.8661, 1.8777, 1.8917. They fit inside one window.
The full test kept two possibilities for one message. The message
actually sent was unique. These are different questions.

## Two ways the Compass can use geometry

* **Prioritize.** [Study 242](SPATIAL242.md) tested whether four signed
  samples of a wave could predict the warning before gas measurement.
  Calibrated high samples caught all 30, with 450 false alarms. The
  normalized shape failed. The high reading nearly measures a single
  prime. If those samples already exist, the reader can put the closest
  groups first. This changes order only. On these mixed triples the
  last alert still came on full check 38 of 38. There is no early stop
  guarantee from the wave scores.
* **Exclude.** The measured interval rule below has a proof. It
  allows the reader to discard a group without running the matching
  problem. The guarantee concerns a possible conflict of parity
  messages under the specified error bounds, conditional on valid
  readings. A discard by itself identifies no state. It neither finds
  spectral levels nor rules out a whole unseen band.

![What was left after removing the dominant mode](SPATIAL242.png)

## Replay against the completed experiments

| Study | Panel | Triples | Inside window | Full checks | Warnings | Actual ties |
|---|---|---:|---:|---:|---:|---:|
| 240 | New | 4,960 | 0 | 0 | 0 | 0 |
| 240 | Mixed | 31,744 | 6 | 2 | 2 | 0 |
| 241 | New | 1,540 | 0 | 0 | 0 | 0 |
| 241 | Mixed | 59,136 | 12 | 4 | 4 | 2 |
| 242 | New | 45,760 | 2 | 2 | 2 | 0 |
| 242 | Mixed | 425,700 | 64 | 38 | 28 | 14 |

[Replay](window242.json) matched every archived warning **and**
the alternatives for each ambiguous message. The original 242
screen already limited full decoding to 66 but visited all 471,460
triples. The new reader generates those 66 directly, then removes 26
by a packet test and calls the full decoder 40 times. This is a
retrospective replay after grading, using the same data. Stress
repeated every available comparison. There was no mixed stress
reference in 240.

The new reader can also ask the x recorder for the pilot rank
associated with its smallest reading. In the 14 actual ties the
[241 follow-up](feedback241.py) separated two with yes/no replies
and twelve with a choice of three. This assumes the recorder
retained the association. Costs below exclude storage and messages.

### What did the policy have to read?

The acquisition service gets a row address to retrieve readings
before erasure. The decoder receives independently sorted x, y and
pilot lists. It only sees the paired observer after both filters.
Within the stated model each scalar is a single log magnitude.

| Stage | Scalars per row | Distinct rows across both 242 panels | Requested |
|---|---:|---:|---:|
| x | 2 | 152 | 304 |
| y and probe 7 | 8 | 74 | 592 |
| Paired observer | 8 | 64 | 512 |
| Total | | | 1,408 |

Full acquisition cost 2,736. [A shared-cache test](test_window.py)
checked the exact row identities and one access per channel per row.
This saves 1,328 scalar requests (48.5%) if the service supports
conditional reads. In separate runs the reader used 228/1,188 on
the new panel and 1,344/2,736 on mixed triples. Original signals
were generated in full. These savings describe replay access, with
no conversion to processor time. Spatial samples, if supplied, are a
separate resource.

## The proof behind the two filters

Bob's x ordering is represented by its parity and his y ordering
is transmitted in full, both relative to the same sorted pilot.
For any fixed y-to-pilot assignment, two distinct links with equal
parity differ by a three-cycle. Their union is a six-cycle. Every
two x boxes therefore have to share at least one possible packet.

Let an x interval be $[l_i,u_i]$. A packet has a y interval of
width at most $2Y$, and a pilot interval of width $2E$ for
$z=y+cx$, with $c>0$. Its implied x interval has width at most
$2r=2(Y+E)/c$. If both x boxes touch that packet then
$l_i-r \le u_j+r$. This holds for all ordered pairs, so all three
expanded intervals have a point in common. For equal untrimmed x
radii $h$, the necessary center spread is at most

$$2\left(h+\frac{Y+E}{c}\right)=0.04800049531368765\ldots$$

The implementation computes closed endpoints with integer
cross-products from [the instrument](bound235.json) and
[pilot calibration](bound236.json). The printed decimal is for
display. Sorting by left endpoint and expiring only strictly past
right endpoints preserves equality. Every triple with common
intersection is produced exactly when its last interval arrives.
The reader keeps separate active sets on the two sides of a mixed
panel, so it does not generate pure triples just to discard them.
With $n$ rows and $K$ emitted triples the sweep takes
$O(n\log n+K)$ time using a heap and indexed active sets.
Optional wave ordering adds $O(K\log K)$ time and $O(K)$ space.
Dense intervals can produce all triples.

For each of six possible y-to-pilot permutations, make a three by
three graph joining compatible x boxes and packets. A parity tie
requires at least two choices in every row and column. Conversely,
when all degrees are at least two, the missing edges form a partial
matching. Complete the missing matching and take its complement.
That six-cycle gives two matchings of equal parity in the relaxed
graph. The paired observer can still exclude some possibilities,
so a surviving graph goes through the original [full reader](read239.py).
All 512 Boolean graphs were checked. [Lean](CompassWindow.lean)
and [FormalGen](verify_window.json) verified seven lemmas and
122 arithmetic comparisons. The implementation and its link to
the data are covered by replay and separate tests.

Do not use the ideal 0.024 neighboring-gap rule on noisy reports.
A [counterexample](test_window.py) with x radius 1 and inferred
radius 1 has centers 0, 3, 4. The largest gap exceeds 2, yet
inferred centers 1, 2, 4 still support a parity tie.

## Use the reader

From this folder, in the [study environment](SPATIAL242.md), run

~~~bash
bash ../compass_cpu.sh compass_window.py gas242.json
bash ../compass_cpu.sh replay_window.py --check
bash ../compass_cpu.sh verify_window.py --check
bash ../compass_cpu.sh -m unittest -q test_window test_242
bash ../compass_cpu.sh figure242.py --check
~~~

For an existing probe-7 JSON file use `menu: [7]` and a `lifts`
array of rows with 18 integer ticks in the 242 order. Use
`--split N` for mixed triples straddling N. Optional `signed_samples`
contains four integer values per lift at r/14, with the same
spatial convention as 242. For an on-demand source use
`scan(n, read, split=0, samples=None, on_alarm=None)`. The callback
`read(i, kind)` returns integer log readings at scale 10^14 with
`kind` equal to `x`, `packet`, or `paired`. Cache it across panels
by global row ID. An alert lists the zero-based triple, message
(parity, y permutation index), reply alphabet size and pairs of
(link index, reply value). Permutations use lexicographic order.
The supported reader requires distinct ranks. Invalid readings on
a queried channel cause an error. Unqueried channels are assumed
to satisfy the same calibration and rank conventions.

carrier: catalytic_tape
geometry: interval intersection and signed three-packet matchings
tape-native loop: regenerate the warning list from existing measurements and verify the ledger
repro: bash ../compass_cpu.sh replay_window.py --check
hardware dependency: none
