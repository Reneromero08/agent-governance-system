# Why did two searches exchange neighboring states?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh phase218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Two states near $r=218.89$ were only **0.0016239141** apart.
The scalar search's original refinement radius was 0.0025.
On a grid four times as dense, it proposed a start near each
of the two states, yet the second refinement went to the
other state both times. The original cross-check correctly
rejected both. Reducing the radius to 0.000625 on the
**same** dense samples recovered both and preserved the
other 33.

The [registration](PHASE218.md) was made after seeing the
original counts and before inspecting the missed locations.
The [replay record](t218_phase.json) preserves all samples,
starts, fits, rejection reasons and links. There were no
transfers of spectral parameters from the two matrix searches.
The [original test](TRANSFER218.md) retains its 32 scalar
admissions. The following diagnostic uses the same two
physical grids and operator as that test.

### Every phase can lose a state

The sample phases are in units of the original spacing
$s=1/400$. Indices refer to the zero-based ordered list of
paired matrix states. These are not the shuffled packet IDs.

| Samples | Radius | Minima | Accepted | Gained | Lost |
|---|---:|---:|---:|---|---|
| Original | $s$ | 33 | 32 | — | — |
| Offset by $s/4$ | $s$ | 33 | 32 | 21 | 20 |
| Offset by $s/2$ | $s$ | 32 | 31 | 21 | 3, 20 |
| Offset by $3s/4$ | $s$ | 33 | 32 | 21 | 20 |
| Interleaved | $s$ | 35 | 33 | 21 | — |
| Interleaved | $s/4$ | 35 | 35 | 13, 14, 21 | — |

The union of the four coarse phases recovered 33. No new
arm added a scalar state outside the matrix set or produced
a pairing flag. All four [predictions](PHASE218.md) held.
State 21 at $219.2807040257$ illustrates a different failure.
Its nearest original minimum was 0.003204026 away, beyond
the original radius. Any of the other three phases recovered
it. Its nearest **sample** was just 0.000704026 away.
Being close to a sample does not ensure a proposal.

### The swap

| First refined location | Second refined location | Largest coefficient gap |
|---:|---:|---:|
| 218.889103212561 | 218.890727126666 | 3.22095427 |
| 218.890727126665 | 218.889103212566 | 3.22095428 |

Both wide-window attempts failed the location tolerance
$10^{-6}$ and coefficient tolerance $10^{-5}$. With the
narrow window each met both tolerances. The two dense
starts have nearest sampled minima about 0.000272 and
0.000102 from their paired states. Both distances fit
inside the narrower radius. Neither window contains the
other paired state. The broad windows each contained both.

A future reader can try to distinguish these failures
without knowing the answers. An observed disagreement of
two refined grids can trigger a narrower retry. An absent
minimum leaves no such signal. Testing a phase shift
addresses the latter risk. A successful retry cannot prove
that the proposal set is complete.

### Cost

| Samples | New scalar samples when run alone | Subsequent first-grid fits | Second-grid fits | Full calls on each grid |
|---|---:|---:|---:|---:|
| Original | 809 | 856 | 965 | 99 |
| Quarter | 809 | 844 | 978 | 99 |
| Half | 809 | 831 | 942 | 96 |
| Three quarters | 809 | 884 | 970 | 99 |
| Interleaved, wide | 3,236 | 920 | 1,023 | 105 |
| Interleaved, narrow | 3,236 | 871 | 949 | 105 |

The diagnostic shared the 3,236 scalar samples across all
six arms. The two fit columns count subsequent calls to
`fit`. The last column counts calls to `exact` separately.
The full computation also pays for preparing both physical
grids. The narrow and wide arms started from identical
samples and spent the same number of full refinements.
A higher hit count here gives evidence about this search
procedure on the fixed panel only.

carrier: catalytic_tape
geometry: two independent refinement windows can exchange the identities of a close pair
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh phase218.py --check
hardware dependency: none
