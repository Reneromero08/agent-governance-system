# Plato’s Key

[Vivien Cheng](https://profiles.stanford.edu/vivien-cheng), [Jerry Liu](https://jerrywliu.github.io/), [Morris Yau](https://morrisyau.com/), [Chris Ré](https://cs.stanford.edu/~chrismre/)

[Stanford Hazy Research](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · Nov 25, 2026 · 8 min read

> Lab edition. [Original HTML](sources/platos-key.html.gz) · [NEO comparison](PLATOS_KEY.md). Animation captions include all steps. Chart labels and hover text follow the article. The equation was transcribed from the publisher’s math and accessibility description.

![Plato hands a glowing golden key along a beam of light to a small robot holding a cabinet of books.](figures/platos-key-cover.png)

The [Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) (PRH) posits that neural networks converge toward a shared representation of reality. Prior work shows that separately trained models learn [geometrically similar](https://arxiv.org/abs/1905.00414) representations, but similar does not mean *interchangeable*. **Can one LLM use another’s representations in place of its own, without gradient descent?**

Yes, and the map is surprisingly simple. A **rotation and one global scale**, fit in closed form, let one LLM use another’s representations. We demonstrate this on factual recall across 12 base LLMs from eight families (1.5B–27B parameters).

For example, a *recipient* LLM prompted with “The capital of Germany is” answers “Berlin”. We take a *donor* LLM’s hidden state at “France”, rotate and scale it, and swap it in for the recipient’s state at “Germany”. The recipient’s answer flips to “Paris” ([Fig. 1](#mx)).

<a id="mx"></a>

**Figure 1.** Transferring a representation between LLMs. We swap a single hidden state. Tokens run left to right, layers bottom to top.

> 1. **Extract.** Take the donor’s hidden state at “France”.
> 2. **Map.** Rotate and scale the state into the recipient’s representation space.
> 3. **Swap.** Replace the recipient’s state at “Germany”. The recipient now answers “Paris” instead of “Berlin”.

Our main findings:

1. [**Rotations transfer factual representations across LLMs.**](#transfer) Our map achieves a median transfer accuracy of 41%, compared to 55% when we swap in the recipient’s own “France” state (*self-swap*; [Fig. 2a](#fig3)). More flexible maps (e.g., ridge regression) rarely transfer better.
2. [**Rotations chain across LLMs and work in lower dimensions.**](#compression-and-chaining) A chain of rotations (A → B → C) retains a median 99% of a direct rotation’s accuracy (A → C; [Fig. 4a](#fig5)). A rotation using just 256 principal components per LLM retains a median 74% of a full rotation’s accuracy ([Fig. 4b](#fig5)).
3. [**Rotations unlock dark memories in another LLM.**](#dark-memories) A rotated donor state recovers 18% of the recipient’s dark memories, facts it stores but fails to recall ([Fig. 5](#fig6)). This suggests that factual recall can fail because of an ineffective representation rather than missing knowledge in the LLM’s weights.

These findings point toward a shared, lower-dimensional structure across LLMs ([Fig. 6](#ss)), opening up [new research directions](#conclusion) such as latent communication.

<a id="transfer"></a>

## 1 Rotations transfer factual representations

Geometric similarity does not show whether one LLM can use another’s representations, so we test this directly on factual recall.

Factual recall in LLMs resembles a [key–value lookup](https://arxiv.org/abs/2012.14913): early-to-middle layers build a [key](https://arxiv.org/abs/2202.05262) at the last subject token (“France”), which later layers use to retrieve the [value](https://arxiv.org/abs/2304.14767) (“Paris”) from the weights. We **swap the key** rather than the value, leaving the recipient’s later layers to retrieve the answer. If this single hidden-state swap changes the answer to “Paris”, the representation has transferred.

Our map aligns keys across frozen LLMs using **only a rotation and one global scale**, fit in closed form on fewer than 5,000 training facts that both LLMs recall.

Let $\mu_A,\mu_B$ be the mean keys and $\widetilde Z_A,\widetilde Z_B$ the centered key matrices (one key per column) of the donor and recipient, respectively. We compute the [orthogonal Procrustes](https://en.wikipedia.org/wiki/Orthogonal_Procrustes_problem) rotation $R$ via a thin SVD and choose the global scale $s$ to roughly match the recipient’s overall spread:

$$
\begin{aligned}
\widehat z_B &= \mu_B + s R(z_A - \mu_A), \\
R &= UV^\top, \qquad \widetilde Z_B\widetilde Z_A^\top = U\Sigma V^\top,\\
s &= \frac{\|\widetilde Z_B\|_F}{\|\widetilde Z_A\|_F}.
\end{aligned}
$$

Here, “rotation” includes reflections and semi-orthogonal maps between different hidden dimensions.

We test the map on 20 model pairs using 8,800 facts, each a subject and its answer under one of 16 relations, such as capitals and authors. Our 12 base LLMs span eight families (1.5B–27B parameters; [Fig. 6](#ss)). For each pair, we use only facts that both LLMs recall on their own. We measure **transfer accuracy** as the percentage of swaps that make the recipient generate the donor’s answer ([Fig. 1](#mx)). We split facts by subject into training, validation, and test sets: we fit the map on training facts, select the swap layers (ℓ<sub>A</sub> in the donor and ℓ<sub>B</sub> in the recipient) that maximize validation transfer accuracy, and report test results.

<a id="fig3"></a>

**Figure 2.** Transfer accuracy across 20 model pairs. (a) Each dot represents one model pair; lines mark medians. Controls include random and shuffled rotations. (b) Number of model pairs where each map performs significantly better or worse than our rotation (Holm-corrected *p* < 0.05).

![Figure 2a](figures/platos-key-2a.svg)

![Figure 2b](figures/platos-key-2b.svg)

- **Our rotation achieves a median transfer accuracy of 41%** (range: 34–46%; [Fig. 2a](#fig3)). For comparison, self-swap achieves a median accuracy of 55%. In a self-swap, we replace the recipient’s key for “Germany” with its own key for “France” at layer ℓ<sub>B</sub> (as in [Fig. 1](#mx), but within one model). Since information about “Germany” remains in other tokens and layers, the answer does not always flip. We use self-swap as our reference since it requires no cross-model mapping. Across model pairs, our rotation retains a median 73% of self-swap accuracy (range: 60–93%). Retention is similar for cross-family and within-family pairs (75% vs. 69%).
- **Other maps rarely beat our rotation** ([Fig. 2b](#fig3)). At the same swap layers (ℓ<sub>A</sub>, ℓ<sub>B</sub>), [ridge regression](https://arxiv.org/abs/1309.4168) without rescaling, a [whitened rotation](https://github.com/artetxem/vecmap), and a [trained MLP](https://arxiv.org/abs/2503.04429) significantly outperform our rotation in only 7% of comparisons. Rescaling makes ridge regression competitive, while a least-squares scale never significantly improves transfer accuracy. Both suggest that keeping the recipient’s usual scale matters, and least-squares fits underestimate it. Even without paired facts, [Wasserstein Procrustes](https://arxiv.org/abs/1805.11222) achieves a median 87% of our rotation’s accuracy.
- **Geometric similarity does not guarantee functional transfer.** We use [mutual nearest-neighbor similarity](https://arxiv.org/abs/2405.07987) (mKNN), the primary metric in the [PRH](https://arxiv.org/abs/2405.07987) paper, to select swap layers. On the same validation set, selecting layers by mKNN yields a median transfer accuracy of 4.5%, about a tenth of what selecting by transfer accuracy achieves. mKNN usually peaks within the first 5% of the recipient’s depth, while transfer accuracy peaks at 22–38% of the depth.

Representations can be geometrically similar without being functionally interchangeable. Yet a simple change of coordinates lets one LLM use another’s representations.

<a id="compression-and-chaining"></a>

## 2 Rotations chain and work in lower dimensions

Rotations align pairs of LLMs, but do all LLMs share one underlying geometry? If so, a chain of rotations (A → B → C) should transfer nearly as well as a direct rotation (A → C). We also ask how many dimensions factual transfer needs ([Fig. 3](#cx)).

<a id="cx"></a>

**Figure 3.** Chaining rotations and compressing representations. Each disc represents one LLM’s representation space.

> 1. **Chaining.** A chain of rotations (A → B → C) retains a median 99% of the transfer accuracy of a direct rotation (A → C).
> 2. **Compression.** A rotation fit on the top 256 principal components retains a median 74% of the full rotation’s transfer accuracy. With just 16 components, the median drops to 4%.
> 3. **Shared space?** Both results are consistent with LLMs being rotated views of one shared, lower-dimensional space.

- **A chain of rotations retains a median 99% of the direct rotation’s transfer accuracy** ([Fig. 4a](#fig5)). For LLMs A, B, and C, we compose the (A → B) and (B → C) maps without using the direct (A → C) map or running B. The recipient layer of (A → B) is the donor layer of (B → C). We evaluate both the chained and direct maps at the same endpoint layers on test facts that all three LLMs recall. Of the 47 chains, 40 retain at least 95% of the direct rotation’s accuracy, and none falls below 92%.
- **A rotation using 256 principal components per LLM retains a median 74% of the full rotation’s transfer accuracy** ([Fig. 4b](#fig5)). We reduce each LLM’s original width (1,536–5,120 dimensions) to its top principal components, fit the map, and set the recipient’s remaining components to their training mean. The median relative accuracy rises from 4% with 16 components to 87% with 512, with diminishing gains beyond 256 components.

<a id="fig5"></a>

**Figure 4.** Transfer accuracy of chained and compressed rotations. (a) Each dot represents one chain; the band marks 95% of direct accuracy and above. (b) Accuracy relative to the full rotation (median and IQR over 20 model pairs).

![Figure 4a](figures/platos-key-4a.svg)

![Figure 4b](figures/platos-key-4b.svg)

Rather than a map for every pair, each LLM might need just one rotation into a shared, lower-dimensional space ([Fig. 6](#ss)).

<a id="dark-memories"></a>

## 3 Rotations unlock dark memories

So far, we have used rotations to change what an LLM recalls, but could we also use this shared geometry to rescue failed recall? [Prior work](https://arxiv.org/abs/2503.15299) shows that LLMs store facts they fail to recall, which we call **dark memories**. As a proof of concept, we use a rotated key from another LLM to unlock them ([Fig. 5](#fig6)).

<a id="fig6"></a>

**Figure 5.** Unlocking a dark memory. With its own key, the recipient answers incorrectly (“Denis Villeneuve”). With the donor’s rotated key, it recalls the correct answer (“Christopher Nolan”).

> 1. **Own key.** With its own key for “Interstellar”, the recipient answers “Denis Villeneuve”.
> 2. **Donor key.** We swap in the donor’s rotated and scaled key for “Interstellar”.
> 3. **Unlock.** The donor’s key retrieves the stored answer from the recipient’s memory: “Christopher Nolan”.

- **More than half of the misses we test qualify as dark memories.** We collect 2,600 misses from our 20 model pairs: test facts that the donor recalls on a direct prompt but the recipient does not. We count a miss as a dark memory if the recipient passes at least one of three checks: answering correctly with three in-context examples, answering correctly under a paraphrased prompt, or ranking the correct answer first among up to 50 answers within the same relation. In total, 56% of the recipient’s misses (1,463) qualify as dark memories.
- **A rotated donor key recovers 18% of these dark memories.** We recover 267 of the recipient’s dark memories by swapping in rotated donor keys as in [Fig. 5](#fig6), without updating any weights. No control recovers more than 1.1% of them.

Some failures of factual recall can be rescued by changing the key rather than the weights. A simple change of coordinates lets one LLM unlock another’s dark memories.

<a id="conclusion"></a>

## Looking ahead

A closed-form rotation and scale let one LLM use another’s representations for factual recall. We read this as functional evidence for the [PRH](https://arxiv.org/abs/2405.07987): the representations are not just similar but partly interchangeable. This also fits our lab’s view of [MLPs as Hebbian memories](https://hazyresearch.stanford.edu/blog/2026-07-22-mlps-are-hebbians), and suggests that one LLM’s rotated keys can query another’s memory.

We’re very excited to explore two directions:

- **Understanding the shared geometry.** Exploring whether LLMs share a universal representation space ([Fig. 6](#ss)) and whether our findings extend to multi-hop reasoning, post-trained LLMs, larger models, and other modalities.
- **Building more efficient systems.** Porting knowledge across models without retraining, reusing each other’s hidden states for cheaper inference, and communicating directly through latent representations (*Neuralese*).

<a id="ss"></a>

**Figure 6.** Aligning all 12 LLMs in a single representation space?

> 1. **Twelve views.** Each LLM has its own representation space.
> 2. **Align.** Jointly fit a rotation and scale for each LLM.
> 3. **Shared space?** If LLMs share one underlying geometry, corresponding representations should align.

If you’re interested in exploring these directions with us or have any feedback, we’d love to hear from you. Please reach out to Vivien ([vicheng@stanford.edu](mailto:vicheng@stanford.edu)).

<a id="acknowledgements"></a>

## Acknowledgements

We thank Yasa Baig, Nasim Borazjanizadeh, Kelly Buchanan, Francois Chaubard, Cloris Cheng, Catherine Deng, Roberto Garcia, Junmiao Hu, Hermann Kumbong, Sam Layton, Iddah Mlauzi, Divya Nori, Jon Saad-Falcon, and Stuart Sul for their thoughtful feedback and discussions.

---

## Publisher figure descriptions and chart data

> Figure 5 uses Interstellar in the steps and Nice in its accessibility label. Both examples are preserved as published.

### Figure 1 · animation description

Animation of one transfer: (1) extract the donor’s representation, (2) rotate and scale it, (3) swap it into the recipient

### Figure 2a

Across 20 model pairs, rotated donor keys reach a median 41% transfer accuracy on test facts, against 55% for self-swap; the best of 11 controls reaches at most 2.2%.

a Rotated keys achieve 41% transfer accuracy · one dot per model pair · 0% · 20% · 40% · 60% · transfer accuracy (test facts) · own key (self-swap) · 55% · rotated donor key · 41% · controls · at most 2.2%

- Llama-3.1-8B → Mistral-7B: self-swap: 44% transfer accuracy
- Llama-3.1-8B → Llama-3.2-3B: self-swap: 46% transfer accuracy
- Gemma-2-27B → Llama-3.1-8B: self-swap: 50% transfer accuracy
- Qwen2.5-14B → Llama-3.1-8B: self-swap: 51% transfer accuracy
- Gemma-2-9B → Llama-3.1-8B: self-swap: 51% transfer accuracy
- Gemma-2-9B → Gemma-2-27B: self-swap: 51% transfer accuracy
- Llama-3.2-3B → Llama-3.1-8B: self-swap: 53% transfer accuracy
- Gemma-2-27B → Gemma-2-9B: self-swap: 53% transfer accuracy
- DeepSeek-7B → Llama-3.1-8B: self-swap: 54% transfer accuracy
- Llama-3.1-8B → Falcon3-7B: self-swap: 55% transfer accuracy
- Llama-3.1-8B → Gemma-2-9B: self-swap: 56% transfer accuracy
- Qwen2.5-14B → Qwen2.5-7B: self-swap: 56% transfer accuracy
- Granite-3.1-2B → Llama-3.1-8B: self-swap: 57% transfer accuracy
- GLM-4-9B → Llama-3.1-8B: self-swap: 57% transfer accuracy
- Llama-3.1-8B → Qwen2.5-7B: self-swap: 57% transfer accuracy
- Gemma-2-9B → Qwen2.5-7B: self-swap: 59% transfer accuracy
- Qwen2.5-7B → Qwen2.5-1.5B: self-swap: 63% transfer accuracy
- Qwen2.5-14B → Qwen2.5-1.5B: self-swap: 63% transfer accuracy
- Qwen2.5-7B → Qwen2.5-14B: self-swap: 65% transfer accuracy
- Qwen2.5-1.5B → Qwen2.5-7B: self-swap: 65% transfer accuracy
- Llama-3.1-8B → Mistral-7B: rotated key: 34% transfer accuracy
- Llama-3.1-8B → Qwen2.5-7B: rotated key: 35% transfer accuracy
- Gemma-2-27B → Llama-3.1-8B: rotated key: 35% transfer accuracy
- Qwen2.5-14B → Qwen2.5-7B: rotated key: 37% transfer accuracy
- Qwen2.5-14B → Qwen2.5-1.5B: rotated key: 38% transfer accuracy
- Granite-3.1-2B → Llama-3.1-8B: rotated key: 38% transfer accuracy
- Qwen2.5-7B → Qwen2.5-1.5B: rotated key: 39% transfer accuracy
- Gemma-2-27B → Gemma-2-9B: rotated key: 39% transfer accuracy
- Qwen2.5-14B → Llama-3.1-8B: rotated key: 40% transfer accuracy
- Llama-3.1-8B → Gemma-2-9B: rotated key: 40% transfer accuracy
- Gemma-2-9B → Llama-3.1-8B: rotated key: 41% transfer accuracy
- Llama-3.1-8B → Falcon3-7B: rotated key: 41% transfer accuracy
- Llama-3.1-8B → Llama-3.2-3B: rotated key: 43% transfer accuracy
- Gemma-2-9B → Qwen2.5-7B: rotated key: 43% transfer accuracy
- Qwen2.5-1.5B → Qwen2.5-7B: rotated key: 43% transfer accuracy
- DeepSeek-7B → Llama-3.1-8B: rotated key: 44% transfer accuracy
- Qwen2.5-7B → Qwen2.5-14B: rotated key: 45% transfer accuracy
- Llama-3.2-3B → Llama-3.1-8B: rotated key: 45% transfer accuracy
- Gemma-2-9B → Gemma-2-27B: rotated key: 45% transfer accuracy
- GLM-4-9B → Llama-3.1-8B: rotated key: 46% transfer accuracy
- best control per pair: 0.6%–2.2%

### Figure 2b

Per pair, six other maps are rarely significantly better than the rotation: at most 4 of 20 pairs for any map, and never for least-squares scale or Wasserstein.

b Other maps rarely beat our rotation · significant differences from our rotation · better · not significant · worse · ridge, rescaled · 4 · 13 · 3 · whitened rotation · 2 · 13 · 5 · trained MLP · 1 · 8 · 11 · ridge regression · 1 · 8 · 11 · least-squares scale · 7 · 13 · Wasserstein Procrustes · 4 · 16 · 0 · 10 · 20 · model pairs

- ridge, rescaled: better than the rotation in 4 of 20 pairs
- ridge, rescaled: no significant difference in 13 of 20 pairs
- ridge, rescaled: worse than the rotation in 3 of 20 pairs
- whitened rotation: better than the rotation in 2 of 20 pairs
- whitened rotation: no significant difference in 13 of 20 pairs
- whitened rotation: worse than the rotation in 5 of 20 pairs
- trained MLP: better than the rotation in 1 of 20 pairs
- trained MLP: no significant difference in 8 of 20 pairs
- trained MLP: worse than the rotation in 11 of 20 pairs
- ridge regression: better than the rotation in 1 of 20 pairs
- ridge regression: no significant difference in 8 of 20 pairs
- ridge regression: worse than the rotation in 11 of 20 pairs
- least-squares scale: no significant difference in 7 of 20 pairs
- least-squares scale: worse than the rotation in 13 of 20 pairs
- Wasserstein Procrustes: no significant difference in 4 of 20 pairs
- Wasserstein Procrustes: worse than the rotation in 16 of 20 pairs

### Figure 3 · animation description

Animation in three steps, idealized. Chaining: Gemma, Llama and Qwen each hold the same layout of subjects, rotated and scaled; composing the Gemma to Llama and Llama to Qwen rotations lands where the direct Gemma to Qwen rotation does, keeping a median 99 percent of its transfer accuracy. Compression: keeping only 16 principal components flattens every layout, and 256 components keep a median 74 percent of the transfer accuracy. Shared space: both results are consistent with LLMs being rotated views of one shared, lower-dimensional space.

### Figure 4a

Each of 47 chains (A → B → C) as a share of its direct rotation (A → C): median 99%, with 40 chains retaining at least 95% and none below 92%.

a Chaining retains 99% of direct accuracy · chain (A → B → C) vs. direct (A → C), one dot per chain · 40 of 47 chains retain at least 95% · 90% · 95% · 100% · 105% · direct (A → C) · median 99% · chain accuracy as % of direct

- Llama-3.1-8B → Gemma-2-9B → Qwen2.5-7B: chain keeps 92.3% of direct (33.0% vs 35.7%)
- Qwen2.5-14B → Qwen2.5-1.5B → Qwen2.5-7B: chain keeps 92.5% of direct (43.1% vs 46.6%)
- Qwen2.5-14B → Qwen2.5-7B → Qwen2.5-1.5B: chain keeps 93.7% of direct (35.6% vs 38.0%)
- Gemma-2-27B → Llama-3.1-8B → Qwen2.5-7B: chain keeps 94.1% of direct (34.4% vs 36.6%)
- Gemma-2-27B → Gemma-2-9B → Qwen2.5-7B: chain keeps 94.5% of direct (35.2% vs 37.3%)
- Gemma-2-9B → Llama-3.1-8B → Falcon3-7B: chain keeps 94.6% of direct (45.0% vs 47.6%)
- DeepSeek-7B → Llama-3.1-8B → Qwen2.5-7B: chain keeps 94.7% of direct (39.3% vs 41.5%)
- Gemma-2-9B → Qwen2.5-7B → Qwen2.5-1.5B: chain keeps 95.1% of direct (40.2% vs 42.3%)
- GLM-4-9B → Llama-3.1-8B → Qwen2.5-7B: chain keeps 95.2% of direct (45.0% vs 47.3%)
- Gemma-2-27B → Llama-3.1-8B → Gemma-2-9B: chain keeps 95.5% of direct (39.1% vs 41.0%)
- Granite-3.1-2B → Llama-3.1-8B → Llama-3.2-3B: chain keeps 95.8% of direct (33.6% vs 35.1%)
- DeepSeek-7B → Llama-3.1-8B → Gemma-2-9B: chain keeps 96.0% of direct (42.3% vs 44.1%)
- Qwen2.5-7B → Qwen2.5-14B → Qwen2.5-1.5B: chain keeps 96.1% of direct (36.1% vs 37.6%)
- Gemma-2-27B → Gemma-2-9B → Llama-3.1-8B: chain keeps 96.6% of direct (35.8% vs 37.1%)
- Gemma-2-9B → Gemma-2-27B → Llama-3.1-8B: chain keeps 96.8% of direct (41.9% vs 43.3%)
- Gemma-2-9B → Llama-3.1-8B → Mistral-7B: chain keeps 97.2% of direct (36.9% vs 38.0%)
- GLM-4-9B → Llama-3.1-8B → Llama-3.2-3B: chain keeps 97.3% of direct (43.9% vs 45.2%)
- Granite-3.1-2B → Llama-3.1-8B → Qwen2.5-7B: chain keeps 97.4% of direct (34.5% vs 35.5%)
- Llama-3.1-8B → Qwen2.5-7B → Qwen2.5-1.5B: chain keeps 98.3% of direct (33.3% vs 33.8%)
- Qwen2.5-7B → Qwen2.5-14B → Llama-3.1-8B: chain keeps 98.4% of direct (40.9% vs 41.6%)
- Gemma-2-27B → Llama-3.1-8B → Falcon3-7B: chain keeps 98.4% of direct (37.7% vs 38.3%)
- Llama-3.2-3B → Llama-3.1-8B → Mistral-7B: chain keeps 98.5% of direct (32.1% vs 32.6%)
- DeepSeek-7B → Llama-3.1-8B → Llama-3.2-3B: chain keeps 99.0% of direct (39.3% vs 39.7%)
- DeepSeek-7B → Llama-3.1-8B → Falcon3-7B: chain keeps 99.0% of direct (46.8% vs 47.2%)
- Llama-3.2-3B → Llama-3.1-8B → Qwen2.5-7B: chain keeps 99.1% of direct (32.2% vs 32.5%)
- Qwen2.5-1.5B → Qwen2.5-7B → Qwen2.5-14B: chain keeps 99.2% of direct (44.1% vs 44.5%)
- Gemma-2-9B → Llama-3.1-8B → Qwen2.5-7B: chain keeps 99.4% of direct (44.5% vs 44.7%)
- DeepSeek-7B → Llama-3.1-8B → Mistral-7B: chain keeps 99.6% of direct (36.8% vs 36.9%)
- Gemma-2-9B → Qwen2.5-7B → Qwen2.5-14B: chain keeps 99.7% of direct (48.6% vs 48.7%)
- GLM-4-9B → Llama-3.1-8B → Gemma-2-9B: chain keeps 100.0% of direct (50.1% vs 50.1%)
- Qwen2.5-14B → Llama-3.1-8B → Falcon3-7B: chain keeps 100.0% of direct (43.5% vs 43.5%)
- Qwen2.5-14B → Llama-3.1-8B → Mistral-7B: chain keeps 100.0% of direct (33.4% vs 33.4%)
- Granite-3.1-2B → Llama-3.1-8B → Gemma-2-9B: chain keeps 100.4% of direct (40.1% vs 40.0%)
- Llama-3.2-3B → Llama-3.1-8B → Falcon3-7B: chain keeps 100.4% of direct (39.8% vs 39.6%)
- Llama-3.2-3B → Llama-3.1-8B → Gemma-2-9B: chain keeps 100.6% of direct (41.8% vs 41.6%)
- Llama-3.1-8B → Qwen2.5-7B → Qwen2.5-14B: chain keeps 100.7% of direct (40.9% vs 40.7%)
- Gemma-2-27B → Llama-3.1-8B → Mistral-7B: chain keeps 100.8% of direct (29.3% vs 29.1%)
- Qwen2.5-14B → Llama-3.1-8B → Gemma-2-9B: chain keeps 101.7% of direct (42.2% vs 41.5%)
- Qwen2.5-14B → Llama-3.1-8B → Llama-3.2-3B: chain keeps 101.7% of direct (36.0% vs 35.4%)
- Qwen2.5-14B → Llama-3.1-8B → Qwen2.5-7B: chain keeps 101.7% of direct (38.6% vs 37.9%)
- Granite-3.1-2B → Llama-3.1-8B → Falcon3-7B: chain keeps 101.8% of direct (38.6% vs 37.9%)
- Gemma-2-9B → Llama-3.1-8B → Llama-3.2-3B: chain keeps 102.0% of direct (38.3% vs 37.6%)
- GLM-4-9B → Llama-3.1-8B → Falcon3-7B: chain keeps 102.4% of direct (52.6% vs 51.3%)
- Llama-3.1-8B → Gemma-2-9B → Gemma-2-27B: chain keeps 102.4% of direct (34.6% vs 33.8%)
- Granite-3.1-2B → Llama-3.1-8B → Mistral-7B: chain keeps 102.6% of direct (34.0% vs 33.1%)
- GLM-4-9B → Llama-3.1-8B → Mistral-7B: chain keeps 103.2% of direct (39.4% vs 38.2%)
- Gemma-2-27B → Llama-3.1-8B → Llama-3.2-3B: chain keeps 103.4% of direct (33.4% vs 32.3%)

### Figure 4b

Fit in each model's top 256 principal components, the rotation keeps a median 74% of the full rotation's transfer accuracy; 16 components keep almost none.

b 256 components keep 74% of the transfer · rotation fit in each model’s top principal components · 0% · 25% · 50% · 75% · 100% · full rotation (all dimensions) · 16 · 4% · 32 · 64 · 128 · 256 · 74% · 512 · 87% · 1,024 · components kept per model (widths 1,536–5,120) · relative transfer accuracy

- top 16 components: median 4% of the full rotation (middle half 3%–4%)
- top 32 components: median 13% of the full rotation (middle half 11%–16%)
- top 64 components: median 35% of the full rotation (middle half 30%–38%)
- top 128 components: median 57% of the full rotation (middle half 52%–62%)
- top 256 components: median 74% of the full rotation (middle half 70%–81%)
- top 512 components: median 87% of the full rotation (middle half 80%–89%)
- top 1,024 components: median 90% of the full rotation (middle half 87%–94%)

### Figure 5 · animation description

Illustrative animation in three steps. Own key: asked which country Nice is in, the recipient’s own key looks up the wrong stored fact, and it answers Italy. Rotate: the donor’s key for Nice is rotated and scaled and swapped in. Unlock: it reaches a stored fact the own key missed, a dark memory, and the recipient answers France.

### Figure 6 · animation description

Animation in three steps, idealized. Twelve views: 12 LLMs each hold the same layout of facts, rotated and scaled their own way. Rotate: one rotation and scale per LLM, fit for all 12 at once, carries every layout into one coordinate system. One shared system: if the LLMs share one coordinate system, the 12 copies of each fact, France among them, land together in it.
