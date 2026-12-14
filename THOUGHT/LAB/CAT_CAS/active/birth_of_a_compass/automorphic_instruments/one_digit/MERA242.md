# MERA and the location of a Compass warning

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh mera242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 multiscale representation of possible probe 7 conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard candidates and a constructed finite tensor state
OFF-FRAME: classify possible warnings on saved data under a chosen instrument model

**Changing the order of the 76 levels did most of the work.** After
ordering by a prime contrast estimated from four wave samples, all
30 observed probe 7 warnings fit within four consecutive positions.
That maximum is specific to this archive. A safe skip needs an error
bound. The default Compass and the [registered study](SPATIAL242.md)
were left unchanged.

![The same 15 conjugate pairs in two orders](MERA242.png)

### What went into the test

This was a retrospective replay initiated by Raúl's MERA suggestion
and [Neon's Wave 16 feasibility analysis](../../neon_compass_aids/knowability_bridge/primon_band_skipping_feasibility.py)
at `359fa6580`. The 43 earlier levels and the 33 in Study 242 are the
whole input. No new bands or positions. A warning means that at
least one possible message admits two links. Fourteen of the 30
warnings had an actual tied reply. The 30 form 15 conjugate pairs,
and the groups reuse levels.

Neon's code at lines 98 and 308 onward uses the independent cosine
midpoints as stand-ins for the coarse wave estimate. I tested that
idea with [the saved wave samples](sample242.json). For each seed r
I evaluated the pure odd (2,1) mode b at the four Study 242 sites
at height r/14 in the normalization of [sample242.py](sample242.py).
The measured vector q should be approximately $xb/2$. Estimate
$x$ by $2b^Tq/(b^Tb)$. The [replay](mera242.py) uses the seed and
the four signed amplitudes only for this step. Those amplitudes
already include the Hecke scale. Producing them requires a fitted wave.

As a conditional error calculation, let the higher modes have norm
at most 0.0016 times the unrounded vector norm. Each component has
quantization radius 0.000005. Projection and the triangle inequality
bound the error in x by

$$2\big(0.0016\|q\|+1.0016\cdot10^{-5}\big)/\|b\|.$$

Including rounding the estimate to nine places, the maximum was below
0.005841. This uses an observed residual ceiling from [the modal
audit](SPATIAL242.md), with numerical evaluation of the template.
On grading, the furthest endpoint of an independent cosine x box
was within 0.001266. An allowance of 0.006 was plausible here.
There is no established uniform bound for other levels.

### What did the MERA represent?

The finite state is an equal-amplitude superposition of binary strings,
one per candidate triple. A one at a site means that level is in the
triple. We construct the candidate set from the estimated wave intervals
**before** reading any observed warning labels. Every candidate has a
same-sign mirror. We check the round trip from 312 signed triples to
156 unsigned triples and one global sign choice. This tests the geometry
of possible confusion. The tensor state is constructed for that task
and makes no claim about physical entanglement in a black hole.

The [binary network](conflict_tensor242.py) uses the local gates and
isometries of a restricted [MERA](https://arxiv.org/abs/quant-ph/0610099).
The idea of checking shifts and shuffled controls comes from the lab's
[Q57](../../../../../FORMULA/active/v2_3/q57_mera_holography/VERDICT.md).
Q57 measured a different network using graph cuts. Here we count the
number of distinct labels a bond has to carry in this construction.

* The plain binary tree merges adjacent pairs. Child labels with
  proportional amplitudes across all configurations of the other
  sites share a parent label. Each parent expands into a normalized
  superposition of its children. Different columns have disjoint
  support, making the map an isometry.
* The MERA arm first tries reversible gates across each pair boundary.
  They are identity, controlled modular addition or subtraction in
  either direction, and swap on equal dimensions. Retain a gate only
  if it improves the larger of the two adjacent parent dimensions,
  breaking ties by their sum. Local improvements can hurt a later layer.
* Squared amplitudes are integer weights divided by the total mass.
  Every circuit reconstructed its original distribution exactly.
  In the original alignments we also read each of the 76 sites
  separately, descending only the part of the circuit it depends on.
  Every count matched. No site needed more than three parent sites
  at any one scale. A plain tree required one.

### The comparison

Peak means the largest number of labels on a single coarse bond.
Values are median (range) over all 76 cyclic starting positions for
each order. The shuffle uses 76 seeded permutations of the same state.

| Order | Plain tree | MERA | MERA lower / same / higher |
|---|---:|---:|---:|
| Spectrum r | 31 (27–33) | 30 (25–33) | 24 / 41 / 11 |
| Estimated contrast x | 9 (8–11) | 9 (7–13) | 17 / 38 / 21 |
| Shuffled | 31 (24–37) | 30 (24–41) | 18 / 36 / 22 |

With x ordering the median number of nonzero isometry entries fell
from 408 to 373.5 with a median 19 additional gates. We did not
measure an end-to-end speedup. No optimal tensor rank is claimed.
The tree and MERA both receive the same candidate list from a
sorted interval sweep. Neither avoids constructing the initial list.
This test measures exact representation after the candidate screen.

### Which levels can the Compass ignore?

[Study 242's rule](WINDOW242.md) limits the spread of **reported**
x centers to $W=0.0480004953\ldots$. Estimating the underlying
contrast from the wave adds uncertainty $e=0.006$ per row. A future
gas center can also move by $h=0.01415$ from its underlying value.

| Screen | Window | Signed triples | New levels retained | Set aside |
|---|---:|---:|---:|---:|
| Wave replay of Neon's idea | $W+2e$ | 122 | 20 | 13 |
| Allow all declared x errors | $W+2e+2h$ | 312 | 27 | 6 |

The narrower rule reproduced Neon's candidate set on this archive.
It contained all 66 measured candidates, 30 warnings and 14 actual
ties in both recorded conditions. But the [241 adversary](adversary241.py)
constructed **28 signed triples outside that narrower rule** that
can produce ambiguous messages under the independent scalar
allowances. Two of the 13 omitted levels participate. Each construction
covers the corners of the source rectangles. A separate rational
polygon test checked the alternatives. Twelve extra cases outside the
narrow rule remained undecided in that test.

One example uses r = 31.314832281, 43.067165649 and 45.643588035.
Their estimated contrasts are 1.237031315, 1.221793242 and 1.283196048.
The spread 0.06140 exceeds the narrow 0.06000 threshold. Valid scalar
reports allow two assignments of equal parity. This touches [43,44),
which the [earlier replay](BAND_AUDIT242.md) left unread for the
particular observations it received. The counterfactual allows the
other records to change too. It does not contradict that replay or
demonstrate that these errors occur in the physical model.

The six are exclusions for this warning under the wider assumed
bounds. Independent validation still needs every reference when the
task is certifying all candidates. The data were already collected.

### Limits of the other dashboard claims

* The reported 874-fold reduction compares proposed questions against
  the full mask count on sparse synthetic families. At 16 coordinates
  the [record](../../neon_compass_aids/knowability_bridge/compass_invariant_to_generator_results.json)
  reports 27 of 48 trials solved and zero wrong claims. That ratio
  does not measure runtime.
* The global clean-band probability is computed as an exponential
  using fitted density and window coverage. Weak correlations do not
  imply independence. The code computes kernel averages and does not
  evaluate an actual spectral trace for the band. Neither an
  impossibility theorem nor a minimum necessary degree follows.

### Reproduce

Use the [242 environment](SPATIAL242.md). The [ledger](mera242.json)
includes the input hashes, all tested peak pairs, retained triples
and integer witnesses. The [tests](test_mera242.py) deny reference
input to the forecast, enumerate the positive branch independently
and test weighted round trips and partial reads.

~~~bash
bash ../compass_cpu.sh mera242.py --check
bash ../compass_cpu.sh -m unittest -q test_mera242 test_band_audit242 test_window test_242
bash ../compass_cpu.sh figure_mera242.py --check
~~~

carrier: catalytic_tape
geometry: signed intervals and reversible two-site gates on a binary tree
tape-native loop: reconstruct the exact conflict family and verify every single-site query
repro: bash ../compass_cpu.sh mera242.py --check
hardware dependency: none
