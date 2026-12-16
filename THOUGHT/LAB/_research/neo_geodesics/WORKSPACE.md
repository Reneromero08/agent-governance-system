# Anthropic's Jacobian lens and NEO's shared J32

[Collection](README.md) · [Q38](Q38.md) · [Full Markdown text](WORKSPACE_PAPER.md) · [Original article](https://transformer-circuits.pub/2026/workspace/index.html) · [HTML snapshot](sources/workspace.html.gz) · [Bibliography](sources/workspace.bib) · [Offline Markdown reader](workspace.py)

Wes Gurnee, Nicholas Sofroniew and colleagues, Anthropic, 6 July 2026.
*Verbalizable Representations Form a Global Workspace in Language Models.*

**A shared name is not evidence of a shared mechanism.** NEO sends
32 numbers between models. Anthropic identifies internal directions by
how perturbing them would affect what the model might say. A useful
connection would require a causal test of how downstream functions use
a message.

## How to read the original offline

The compressed file preserves the original HTML bytes. For safe text
access, [workspace.py](workspace.py) verifies the hash and emits Markdown
from the local document without running its scripts. Use the Lab Python
environment with Beautiful Soup. Run from this directory.

~~~sh
python3 -B workspace.py --list
python3 -B workspace.py --chapter methods
python3 -B workspace.py --chapter workspace
python3 -B workspace.py --chapter appendix
python3 -B workspace.py
~~~

The last command emits all ten chapters, including the appendix, equations,
citation keys, code, and 94 numbered figure captions. Open the figure links
for graphics and interactive trials. Dynamic assets, browser behavior and
linked repositories are outside the snapshot. Prompts inside the article
are experimental examples. Treat them as data.

## What J denotes

The [method](https://transformer-circuits.pub/2026/workspace/index.html#methods-jlens)
starts with a local derivative from a source residual at layer $\ell$ and
position $t$ to a late residual at $t'\geq t$. Average that derivative
over positions and roughly a thousand contexts to obtain one operator
per layer. Composing it with the output vocabulary map gives candidate
directions for words. Normalization matters when turning scores into
probabilities. The result estimates an average disposition. A specific
prompt may recruit a very different route.

The [representation](https://transformer-circuits.pub/2026/workspace/index.html#methods-jspace)
uses sparse, nonnegative mixtures of those directions. The dictionary
is overcomplete. Its ordinary span may cover the entire ambient space.
The sparsity budget and recovery algorithm therefore matter. The paper
uses gradient pursuit. A residual after sparse approximation need not
be a unique orthogonal complement.

| Property | Anthropic | NEO |
|---|---|---|
| Coordinate construction | Sensitivity to present and later vocabulary outputs | Frozen projection and donor alignment from calibration anchors |
| What crosses a boundary | Candidate content across positions and layers of one model | J32 packet across an explicit interface |
| Can information be read? | Lens rankings, reportability tests | Frozen reconstruction and separate probes |
| Does the recipient use it? | Replace, remove and contrast candidate directions across tasks | Requires a target-specific change in a recipient operation under controlled substitution |
| Evidence still needed here | Causal interpretation depends on intervention quality | Selective reuse across independent models and tasks |

## Evidence by section

1. [Introduction](https://transformer-circuits.pub/2026/workspace/index.html#intro).
   Distinguish a feature that can be expressed, one that can be controlled
   and one that multiple tasks can use. Readability alone addresses only
   the first issue.
2. [Methods and alternatives](https://transformer-circuits.pub/2026/workspace/index.html#methods).
   Compare a raw output projection, a fitted approximation and the
   averaged derivative. For NEO, include raw camera inversion and a
   direct supervised readout. They answer how much information survives.
3. [Causal tests](https://transformer-circuits.pub/2026/workspace/index.html#ws-reasoning).
   On 50 two-hop prompts, the intended alternative became the highest
   ranked answer in 54% of trials for Haiku 4.5 and 70% for both Sonnet
   4.5 and Opus 4.5. These are intervention success rates. The
   [selectivity controls](https://transformer-circuits.pub/2026/workspace/index.html#ws-selectivity)
   give examples of information that is accessible yet dispensable.
4. [Structure](https://transformer-circuits.pub/2026/workspace/index.html#structure).
   The authors compare geometry across depth, simultaneous demands and
   attention-mediated distribution. Reported depths use a 0–100 scale
   for 25 sampled layers. Copying a number directly to a four-block
   Qwen probe would compare different locations.
5. [Auditing](https://transformer-circuits.pub/2026/workspace/index.html#apps-auditing).
   A readout can flag an unspoken consideration for follow-up. Establish
   behavioral relevance with independent interventions and negative
   cases before interpreting a flag as an intention.
6. [Post-training](https://transformer-circuits.pub/2026/workspace/index.html#apps-diffing).
   The authors compare assistant-related representations across training
   stages. Donor identity, layer depth, calibration and task relevance
   must be separated in any NEO analogue.
7. [Counterfactual reflection](https://transformer-circuits.pub/2026/workspace/index.html#reflection).
   Training on how a model would reflect was followed by evaluations
   without requests for explicit reflection. A later ablation tested
   whether the changed directions contributed. This is a training
   intervention and would violate a frozen-receiver comparison.
8. [Related work](https://transformer-circuits.pub/2026/workspace/index.html#related-work).
   Distinguish probes that maximize decodability from a direction selected
   for predicted downstream influence. Compare both at equal rank.
9. [Discussion](https://transformer-circuits.pub/2026/workspace/index.html#discussion).
   The functional tests neither certify consciousness nor guarantee
   complete access to a model's reasoning. Failure to read a feature
   can arise from the readout itself.
10. [Appendix](https://transformer-circuits.pub/2026/workspace/index.html#appendix).
    Consult the [formal definition](https://transformer-circuits.pub/2026/workspace/index.html#app-sparse-frame),
    [method variants](https://transformer-circuits.pub/2026/workspace/index.html#app-method-details),
    [task-level swaps](https://transformer-circuits.pub/2026/workspace/index.html#app-flex-gen),
    [competing loads](https://transformer-circuits.pub/2026/workspace/index.html#app-competition)
    and [published implementation](https://github.com/anthropics/jacobian-lens)
    before matching baselines.

## A tokenizer-free test for NEO · proposed

Select continuous endpoints such as signed margins on future queries.
Let $h$ be a donor state, $j=P(h)$ its frozen packet and $g_q(j,c)$
a differentiable receiver margin under context $c$. Fit a direction
on discovery data from $\mathbb E[\nabla_j g_q]$. Report cancellation
across contexts. Also test a low-rank sensitivity matrix from the
second moments of gradients. Check both against centered finite
differences across decreasing step sizes. This is a task-specific
sensitivity analysis. It cannot establish verbalizability.

On fresh pairs differing in a single generative factor, patch only the
chosen coordinates. Ask later questions that require the same factor
in multiple operations, plus matched questions that should be
unaffected. Seal predictions before opening the factors. Compare
against a full donor swap, the frozen decoder, a direct probe, matched
random directions, the residual after removal and a camera-only solver.
Match displacement, discovery energy, rank, precision and bytes. Use
paired scene intervals for target improvement and preregister a maximum
off-target change. Check pre-intervention prefix hashes and tape return
separately. A readable patch with no selective benefit fails the
mechanism claim even if every borrowed byte returns.

**Current boundary.** NEO's Cross-167 already changed recipient states
without passing the use test. Study 179 improved a host reader with old
labels. Neither demonstrated cross-model broadcasting. No model, reader
or training policy was changed for this review.
