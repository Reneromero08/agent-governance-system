# Geodesic inertia, neuron communities and shared J-space

**Lab evidence review · 16 December 2026** · [FORMULA](../../FORMULA/FORMULA_MAP.md) · [Platonic Idealism](../../PLATONIC_IDEALISM/README.md)

**[Seven-question NEO review and two new offline tests](NEO_REVIEW.md)** · MPNet scalar limits and a host arithmetic control for J32.

| Research question | Start here | Original evidence |
|---|---|---|
| Does a concept resist being pushed off its path? | [Q38 derivation, intervention results and GR correction](Q38.md) | [January report](../../FORMULA/baselines/v1/questions/high_q38_1520/reports/Q38_NOETHER_CONSERVATION_REPORT.md) · [replication output](REPLAY.txt) |
| Which neurons implement a reusable operation? | [Goodfire full Markdown paper](GOODFIRE_PAPER.md) | [Original 24-page PDF](sources/Goodfire.pdf) · [publisher overview](https://www.goodfire.com/research/neuron-communities) |
| Can different tasks actually use a shared representation? | [Anthropic study guide and NEO comparison](WORKSPACE.md) | [Original article](https://transformer-circuits.pub/2026/workspace/index.html) · [Full Markdown text](WORKSPACE_PAPER.md) · [archived HTML](sources/workspace.html.gz) · [read any chapter in Markdown](workspace.py) |
| Can a recipient use another model’s hidden state? | [Plato’s Key and NEO](PLATOS_KEY.md) | [Full Markdown article and chart data](PLATOS_KEY_PAPER.md) · [original HTML](sources/platos-key.html.gz) · [Stanford](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) |
| What did the receiver recover? | [Direction and magnitude](#receiver-source) | [Original blind transfer](../../PLATONIC_IDEALISM/NEO_GUARDED.md#12-transfer-results-and-limits) |

**The strongest result is directional retention.** Qwen retained about
51% of an initial transverse displacement and 32% of a parallel one
after four observations. It failed the hypothesized onset resistance
test. A learned reader can improve predictions without showing how
the recipient uses the message. Keep retention, decodability, causal
use and reversible transport as separate claims.

## Causal tests

[Shilov et al.](GOODFIRE_PAPER.md#S3) identify groups of MLP neurons
that recur together in attribution across many inputs. For a candidate
group and layer set, remove the group, keep the group alone with the
specified always-active exceptions, and separately remove the layer
set's eligible neurons. The third test prevents a near-inactive layer
from passing sufficiency trivially. The paper uses output distribution
changes in nats. Its necessity threshold is 0.7 and sufficiency ceiling
0.2. Those cutoffs cannot be transferred to normalized state errors.

The [coverage results](GOODFIRE_PAPER.md#S5) count prompts with at
least one passing group, under a 128-neuron cap, pooled over six graph
resolutions. The share falls from 10.3% for at least one layer to 8.7%
for four and 3.3% for twelve. The [subset analysis](GOODFIRE_PAPER.md#S6)
is a reason to test redundancy rather than assigning each function to
an individual neuron.

Two related studies motivate different controls.

* [Manifold Steering](https://arxiv.org/abs/2605.05115) compares paths
  through activations with paths through output distributions. For NEO,
  record both spaces on the same pairs. A curved activation trajectory
  alone does not establish a behavioral advantage.
* [Arithmetic in the Wild](https://arxiv.org/abs/2605.01148) locates 28
  layer-18 MLP units in Llama-3.1-8B associated with addition reused
  across cyclic tasks. Decimal periodicities can support computation
  even when the represented concepts have different periods. Similar
  geometry is weak evidence for identical algorithms.

### What made it into NEO?

| Proposed work | Evidence checked through Neo3000 2b7ec24 | What remains |
|---|---|---|
| Dissect four receiver branches | Linear and combined residual predictions on identical inputs, replayed below | Exhaustive 16-subset attribution remains unverified. Fix the scale of each branch when removing others. |
| Find cooperating units | [Q38](Q38.md) tested 192 co-responsive Q/K/V channels with removal and isolated replacement | No attribution graph over MLP neurons. Failed sufficiency and imperfect energy matching. |
| Geometry-aware alignment | Aligned and unaligned MPNet comparisons, rowwise scaling audit | No evidence yet that curved transport beats a frozen affine map on new pairs. |
| Transplant a causal mechanism | In-model activation swaps worked. Cross-167 changed receiver state and failed its utility gate. | Selective cross-model operation transfer remains open. |
| Tokenizer-free computation | Two-view decoding improved in study 174. Compact raw arithmetic still won. | Demonstrate use under held-out operation compositions and changed order. |
| Return a circuit through dirty tape | OP162 restored the selected update. V16 study 179 carried four compact assets and J. | Host callbacks did the readout. No advantage over ordinary storage established. |
| Build an operation atlas | [Transfer report](../../PLATONIC_IDEALISM/NEO_GUARDED.md) and this crosswalk locate the evidence | Require a successful operation-level swap, falsifiers and costs before admitting an entry. |

## Receiver source

The implementation in Neo3000 is
`tools/qwen35-small-probe/qtape/holo/receiver/decoder.py`. Four members
each have two 80-wide SiLU stages. Their scaled corrections are averaged
and added to the linear estimate. The 640 hidden coordinates belong
to the readout, distinct from Qwen's internal channel group.

We replayed 1,024 sealed MPNet predictions in their original order using
the published opening. The first eight coordinates define signal.
Each object has 24 primary sign questions, so positive rescaling of the
whole reconstruction cannot rescue an incorrect sign. The fourth
question family includes additional coordinates and is excluded here.

| Pooled measurement | Linear | Residual |
|---|---:|---:|
| Signal MSE | 0.064150 | 0.042228 |
| Mean signal angle | 33.759° | 34.592° |
| Mean signal cosine | 0.814982 | 0.806683 |
| Primary accuracy | 81.70% | 81.41% |

The angular error increased by 0.767° [0.209°, 1.332°] on shift and
0.899° [0.293°, 1.495°] on replica. These are exploratory paired 95%
percentile intervals from 30,000 draws of 64 eight-object groups per
panel. The [registered accuracy comparisons](../../PLATONIC_IDEALISM/NEO_GUARDED.md#12-transfer-results-and-limits)
remain inconclusive. The separate supervised probe's 98.89% is a
different estimator.

### Which component improved?

Use each prediction's signal norm with each available unit direction.
These are offline substitutions on spent data. No retraining.

| MSE | Linear direction | Residual direction |
|---|---:|---:|
| Linear norm | 0.064150 | 0.066450 |
| Residual norm | 0.040677 | 0.042228 |

Changing direction alone increases MSE at either fixed norm. Averaging
the two possible swap orders assigns −0.023848 to the norm change
and +0.001926 to direction, summing to −0.021922. That is the precise
sense in which magnitude accounts for more than the net gain.

The decomposition matters. The identity
$8\,\mathrm{MSE}=(r-s)^2+2rs(1-\cos\theta)$ for signal norms $r,s$
has a norm-dependent angle term. Its mean contribution **also falls**
from 0.043549 to 0.036124, even as the angle worsens. A claim about a
fixed-norm direction swap must specify that intervention.

## Replay

[Local checks](replay.py) · [Observed output](REPLAY.txt) · [Edition checks](verify.py)

From this directory, use the AGS Python environment with NumPy and
SciPy. The optional NEO argument points to the existing sibling checkout.
The script imports the original offline generators, scorer and v1 math
only. No network, fitting, VM or inference is required.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=../../../../.venv-linux/bin/python
NEO=../../../../../Neo3000
"$PY" -B verify.py
"$PY" -B replay.py "$NEO"
"$PY" -B workspace.py --chapter methods
~~~

Source revisions inspected were AGS `4d18d24290bdd93fc5d5619aa8258b2dc6941629`
and Neo3000 `2b7ec243bd13283ea6c3c2dfb99c48fd6ea276d9`.
For the historical CatCAS data use these paths under Neo3000's `lab/`.

| Record | Use |
|---|---|
| `INERTIA.md`, `neo-q38-20261215-results.json` | Onset, recovery, channel, transfer and OP162 experiments |
| `neo-q38-cross-20261215-results.json`, `neo-q38-cross-20261215-controls.json` | Preregistered delayed persistence and post-opening memory controls |
| `neo-jdonor-20261215-{opening,receiver}.json` | MPNet ordering and frozen predictions |
| `RETRIEVAL.md`, `ADDRESS.md`, `UNTAGGED.md` | Direct recall, explicit operations and bounded writes |
| `CROSS167.md`, `ANGLES169.md`, `FRAMES174.md`, `COMPACT179.md` | Downstream use, directional content, paired views and supervised reduction |

The Q38 replay used Neo3000's original NumPy 2.3.5 environment. From
its root run the following read-only checks. The stored native states
are hashes and Gram summaries. Replay checks the evidence chain, without
independently recreating the original model state.

~~~sh
Q=tools/qwen35-small-probe/qtape/holo/inertia
for check in review cross_score diagnostic controls test_inertia
do
    python3 -IB "$Q/$check.py" || exit 1
done
~~~

## Edition provenance

The [publisher PDF](sources/Goodfire.pdf) is unchanged. Its extracted
word sequence agreed with the [arXiv PDF](https://arxiv.org/pdf/2611.23112v1)
after accounting for the arXiv stamp. The [Markdown](GOODFIRE_PAPER.md)
uses the [structured edition](https://arxiv.org/html/2611.23112v1) and
[authors' source](https://arxiv.org/src/2611.23112) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All 15 panels
are local. Each Appendix E example came from a separate source text
file, including the one with an HTML character conversion error.
The [workspace guide](WORKSPACE.md) records the differences between the
live site and the offline Markdown reader. BibTeX trailing whitespace
was normalized. File digests are in [SHA256SUMS](SHA256SUMS).
