# Plato’s Key and NEO’s shared J-space

[Full Markdown edition](PLATOS_KEY_PAPER.md) · [Stanford original](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [Original HTML snapshot](sources/platos-key.html.gz) · [Offline extraction](platos_key.py)

Vivien Cheng, Jerry Liu, Morris Yau and Chris Ré published this interactive
Hazy Research article on 25 November 2026. This guide separates their
reported results from our NEO interpretation. The archived source is the
research post cited in [NEO’s J-space study](../../PLATONIC_IDEALISM/JSPACE.md).
Its publication format is a lab article. We make no peer-review claim.

## What was tested

The donor supplies one hidden state at the end of a subject. After a
change of coordinates, the recipient gets that state in place of its
own and continues computing the answer. Subjects are split before fitting.
Training subjects establish the map. Validation subjects select the layer
pair by actual transfer. Test subjects measure whether the answer changes
to the donor’s answer. The main analysis restricts eligibility to facts
both models can already recall. This substantially limits the population.

| Evidence | Authors’ result | Consequence for NEO |
|---|---|---|
| [Functional replacement](PLATOS_KEY_PAPER.md#transfer) | Median 41% on 20 model pairs, self-swap 55%. Median pairwise retention 73%. Geometric layer selection yielded 4.5%. | First establish that the recipient can use a replacement from itself. Select layers by held-out task performance. Compute retention within pairs before summarizing. |
| [Composition](PLATOS_KEY_PAPER.md#compression-and-chaining) | 47 composed paths retained a median 99% of direct accuracy. The intermediate model supplied the shared layer for fitting and did no inference at test time. | Compare A→C with A→B→C at fixed endpoints. This tests map composition. It cannot establish three sequential neural operations. |
| [PCA sweep](PLATOS_KEY_PAPER.md#fig5) | The 32-component point retained 13% of full transfer, middle half 11–16%. At 256 it retained 74%. | This is a fraction of full-map accuracy on their tasks. It supplies neither an expected J32 score nor a universal width requirement. |
| [Dark memories](PLATOS_KEY_PAPER.md#dark-memories) | Of 2,600 donor successes missed by recipients, 1,463 met an additional availability check. A donor key rescued 267 of those. | A separate access test must establish the recipient already holds the information. A correct answer obtained by supplying missing coordinates alone fails to establish this. |
| [Joint space](PLATOS_KEY_PAPER.md#conclusion) | A single common alignment for all 12 models is a proposed direction. | A useful pairwise map and successful composition leave the universal-space question open. |

## The discriminating experiment

[Study 181](../../_refactor/handoffs/NEO-20261216205304.md) used a
frozen external receiver with two senders. On the two-stroke stress
panel both senders failed the registered criteria. Replacing decoded
coordinates with the originals subsequently rescued every rank and
sign. A fixed formula on decoded inputs reproduced 1,534/1,536 rankings
across both panels. These facts motivate a test of projection loss
before adding any receiver capacity. The intervention differs from a
swap followed by native transformer computation.

1. Use spent scenes for diagnosis. At the camera, hidden layer, alignment
   and J32 stages, measure both signed projections against the same late
   axes. Include a recipient self-swap and the exact coded arithmetic
   control. Keep the final receiver frozen.
2. Fit on training subjects alone. Compare a centered orthogonal map
   with and without one positive global scale, and rescaled ridge.
   Match effective ranks. For column states the scale is recipient
   centered Frobenius norm divided by donor centered Frobenius norm.
   Estimate it once on calibration, never per test object.
3. A cheap falsifier follows from sign invariance. Multiplying a complete
   decoded vector by the same positive constant scales direction by that
   constant and agreement by its square. It cannot change either
   arithmetic sign or within-task rank in exact arithmetic. Check ties
   and thresholds separately. To test a meaningful scale effect, apply
   it to the centered donor state before restoring the recipient mean
   and before the nonlinear decoder.
4. Fix the layer, map and denominator rules on validation data. On fresh
   subjects report absolute joint accuracy, each one-axis failure,
   matched self-swap, shuffled identities, wrong instructions and direct
   versus composed routes. Report zero-baseline cases separately. A gain
   confined to geometric similarity does not qualify as recovered use.

The [Goodfire analysis](README.md#causal-tests) motivates removal and
sufficiency controls. The [workspace review](WORKSPACE.md) asks which
operations actually consume the available information. These are
additional hypotheses. No new models or experiments were run for this guide.

## Edition and verification

The snapshot preserves the HTML response, including the original inline
animation code. It is a source archive, not a self-contained website.
Read the Markdown offline for the complete article prose, equation,
six captions, twelve animation steps and all four data panels. Use the
publisher site for motion. The local cover is the original PNG.
The four chart SVGs add the XML namespace for standalone display.
The extraction reads markup only. It does not run publisher JavaScript.

The chart appendix includes all 111 SVG hover labels. Its rounded dots
yield medians of 40.5% and 55.5% for transfer and self-swap. Retain the
authors’ reported 41% and 55% in the main comparison. Unrounded values
are unavailable from those labels. The 47 displayed chain ratios have
a median of 99.0%, with 40 at or above 95%. Figure 5 describes a film
example in the visible steps but a geography example in the accessibility
label. Both are retained and separately identified.

Run the [collection checks](README.md#replay) to validate the compressed
source, derived edition, local graphics, links and displayed summaries.
The digest of the uncompressed page is pinned in the extractor.
