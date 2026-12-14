# Which ideas transfer to the Compass?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes

### The closest match in Neon's reading list

[Jah, The Geometry of Knowing, §§7.1 and 9.2](https://arxiv.org/html/2604.09614v1)
combines prior possibility with compatibility by taking a minimum.
For zero or one compatibility that is ordinary intersection. In
[our experiment](SUPPORT236.md) the object to keep is an explanation
including the frame, matching and continuous prime values. Projecting
this object to just a sign, or even to a pairing, can admit a false
alternative that no single state supports. This is an application of
the compatibility idea. We did not implement the orbital filter.

Theorem 9.1 states a conditional asymptotic correspondence. Its
hypotheses include a Gaussian limit, a shape-matrix limit, a linear
measurement model and additive Gaussian noise. It does not establish
that bounded-error pruning produces calibrated probabilities in our
gas model. In particular, an indicator for passing a residual gate
and a continuously varying Gaussian likelihood assign different
weights even on an arbitrarily fine grid. Our result uses only the
binary compatibility rule. Jah's [follow-up on reception and
inference](https://www.preprints.org/manuscript/202610.1706)
also suggests tracking how a support set was obtained. One useful
record here would distinguish an imposed association from one that
survived an independent measurement.

### Three earlier tools for the same experiment

* [Schweppe's set estimation with bounded errors](https://ieeexplore.ieee.org/abstract/document/1098790/)
  asks what set of states is still possible. Our interval boxes
  overestimate the states consistent with the complete analytic model.
  Exclusion in the larger set is useful. Membership alone does not
  establish existence of a Maass form.
* [Reid's multiple-hypothesis tracking](https://graphics.stanford.edu/courses/cs428-03-spring/Papers/readings/CollaborativeProcessing/Reid_MHT_ieee_trans_ac_1979.pdf)
  keeps competing data associations with their own state estimates.
  The analogous object here is a permutation and its feasible
  continuous region. We test feasibility with bounded errors and
  assign no probability to a surviving branch.
* [Fraiman, Moreno and Ransford on Heppes' theorem](https://arxiv.org/abs/2201.07628)
  explain why a known discrete support can admit one separating
  projection. The two unknown lists define a candidate grid.
  With interval noise and a fixed instrument menu, can a reader
  certify which projection separates all assignments before using it?
  [The first study](LINK_PLAN236.md) registers exactly this test.

### Where the other connections stop

| Source | What transfers | What remains open |
|---|---|---|
| [Goubault, Ledent and Rajsbaum](https://arxiv.org/abs/2602.06945) | Compatible local views describe a possible joint world. The two prime probes may fit different worlds. | A common world for the two readers is distinct from proving a particular confidence polytope is an epistemic complex. |
| [Gonda, Fankhauser and De les Coves](https://arxiv.org/abs/2608.25800) and the [earlier toy theory](https://arxiv.org/abs/2406.17581) | Available records, interaction constraints and initial knowledge all affect recoverability. | Their fractional bound depends on a particular physical observer model. It gives no fraction of recoverable primes here. |
| [Skotiniotis and Gour](https://arxiv.org/abs/1202.3163v2) and [imperfect reference frames](https://arxiv.org/abs/1404.6421v1) | Treat orientation information as a resource. Specify which reference, if any, the reader has. | Our sign is a classical reflection. [The Wigner's Frame comment](https://arxiv.org/abs/2607.18383) concerns a different quantum foundations question. |
| [Spherical dimension](https://arxiv.org/abs/2503.10240) and [Dranishnikov's distributional topological complexity](https://arxiv.org/abs/2404.03041v2) | These supply related topological constructions. | A distribution on motion plans is not automatically a randomized communication protocol. We would need a reduction preserving the noise, failure criterion and transcript cost. |
| [Lukas on compression](https://arxiv.org/abs/2603.25033) | Ask which details a reader can discard safely. | Shared hidden values are a concrete example where premature compression loses decisions. This experiment does not test changing regimes. |
| [Demey and Smessaert on logical geometry](https://www.universitairestichting.be/sites/default/files/art_demey.pdf) | Logical relations can be depicted by polyhedra. | I could verify related work on diagrams, but could not confirm the exact Demey title in the supplied note. There is no derived identification with a tesseract. |

### The open communication question

[The earlier proof](FEEDBACK235.md) uses a finite conflict witness.
If a randomized protocol must terminate within budget and be correct
with probability one for each input, fix its coins on the finite
intersection of those probability-one events. The deterministic
bound follows, including interactive protocols under the stated
positive-noise and margin assumptions. This argument permits a
smaller *mean* length and leaves nonzero failure or abstention open.

A sharper next problem is to maximize worst-case **coverage** for
a fixed number of bits, allowing refusals but prohibiting wrong
answers. Public rank sampling has a sharp worst input for that rule.
A minimax theorem across all randomized rules would require another
argument. No priority claim follows from the bibliography.

carrier: catalytic_tape
geometry: two unordered coordinates and a third projection of the same three Gaussian products
tape-native loop: shuffle each list independently, keep all compatible assignments, check by new angular readings, restore and grade
repro: bash ../compass_cpu.sh verify236.py --check
hardware dependency: none
