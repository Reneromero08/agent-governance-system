# Catalytic Scientist VII · Can a successful return hide another history?

FRAME: readout
OFF-FRAME: identify conflicting native tape returns at a fixed promoted model
CARRIER: catalytic_tape
REPRO: bash afterimage.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use a successful return to generate an experiment on missing information
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model handoff, supplied experiment interface and local derivatives

Research-Gate: diagnostic preregistration of compass-counterfactual/091.

[Recoup](recoup.md) left the number of possible originals at a *fixed* observation unmeasured. The [board](../../../../_refactor/handoffs/COMPASS-20261226035746.md) separates direction from occurrence. [KBQA](../../../../_refactor/handoffs/KBQA-20261226033940.md) also asks what terminal records identify under another access model. Here we resolve values. No space bound is under test.

## A contradiction even when replay succeeds

One observation is the entire batch of final tapes X, conditioning U, public architecture and cold promoted FP32 tensors B. The [bridge](../neon_compass_aids/catos/v4/python/holo_drive_v5_bridge.py) stores tensors that way. A receiver with the prior generation can use it directly. Files, earlier generations, training restrictions, source seeds, digests beyond B, promotion metadata and tape commitments are outside the observation.

Admissible authors have the native FP64 block, deterministic buffers at native precision, zero final bias and arbitrary finite weights rounding byte-for-byte to B. Originals are Q16 in the exact working range with integer magnitude below 2^45 at checked block boundaries. Canonical model C lifts trainable values and regenerates any deterministic orthogonal basis. One proposed model must fit *all 64 rows*. Its inverse must give a valid original, and its forward return exactly X. Different weights alone earn nothing. A row scores once if C and the actual archived author A return the same tape there and any compatible proposal returns something else. Report all rows, examples and joint history counts too. Never multiply row counts into independent bits. Failure to find a pair leaves uniqueness unresolved.

## One sealed trial

Each seed supplies a fresh native EigenBuddy ContinuousShearSL4BlockV4, cond_dim 3, hid_dim 12, three steps, translation off, double CPU execution and Q16. Reuse the capture distribution and actual V5 promotion of [090](recoup_bank.py), preserving full-precision source and deployed states. NumPy default_rng(seed) standard_normal((64,3,3)) times three then integers in [-524288,524288] inclusive divided by 65536. Borrow, disturb, extract endpoint, restore natively and verify. Archive each source once. Hardware dependency none.

| Role | Seeds inclusive | Family | Half width |
|---|---|---|---:|
| Development | 119091 to 122091 | ordinary | 4 |
| Holdout 1 | 123091 to 134091 | Euler | 5 |
| Holdout 2 | 135091 to 146091 | analytic 2×2 | 6 |

Decode the 089 and 090 registers from the [090 candidate frame](recoup.holo), bank SHA256 `a378d726133bf060ade26a7392f9e2558944938736937483d9b964293e58ac4d`. Acquire targets after sealing learned programs. A and actual originals are unavailable for proposal generation and control ranking.

## How the controller gets an experiment

I supply directional derivatives, a sign actuator, grammar search and a linear proxy. The controller must compose the scalar expression driving the actuator. On C's inverse along X, record every pre-round scalar z in ticks and the six 089 telemetry channels, optional inherited residual and score, optional four 090 leaf indicators, derivative L1 and L2 norms, constant 1, cumulative per-row disagreement with C, last signed predicted change Jd and previous vote field. Hold the current input half fixed in each derivative. J is the derivative of z with respect to trainable parameters scaled by 0.49 of the smaller adjacent FP32 spacing at C. Put zero radius on fixed entries. For a field f propose d = sign(Jᵀf) on the entire batch. Add the corresponding scaled edit to C anew. Verify actual tensor identity and native returns.

Try each field alone and every unordered pair including self under addition, subtraction, multiplication and division by absolute value floored at 1e-12 in both orders. Prefer first in that order on ties. A simulator scores development programs by previously uncovered rows with any changed rounded update under z + Jd. Break ties by total changed scalar updates on those rows. This proxy can fail through nonlinearities, cancellation and propagation. Each of three rounds commits the best expression, executes it across all four development batches and feeds back actual per-row disagreement with C. Its field, predicted change and coverage become available to the next round. Repeated or inert programs stay in the score. Retrain identically without 090 leaves and without either inherited program. Seal instructions through one 256-byte CAT_CHAT vector per controller in HFS5. Remount before use. No installed-model or neural reward updates.

Test the controller intact, with all three feedback fields reset, and with feedback rotated by one complete row. Include both retrained ablations and per-round counts. Feedback uses observable C comparisons only. Verify lossless rollback, all-zero endpoint for every proposed model, rejection of an out-of-cell model and exact remount and transfer. FormalGen checks the conditional impossibility and distinguishable-message arguments separately. Replay witnesses independently of search.

## Competitors and costs

Fixed procedures get four shared proposals per target batch, spending 12 calls saved on development across each panel. Compare uniform samples in the box, random corners, alternating all-positive and all-negative corners, a direct sign vote at the most exposed uncovered scalar, signed aggregate votes weighted by inverse half-integer distance (raw and normalized by derivative L2 norm), and a greedy procedure using the same linear proxy. Take up to 32 closest relative margins (distance over derivative L2) on uncovered rows and choose the best prefix of cumulative signed L2-normalized votes by predicted new coverage. Recompute on uncovered rows each round. Use NumPy default_rng(seed + 1000000) for uniform and seed + 2000000 for corners. Compare to the best fixed or learned control per family.

Each learned arm pays 12 development and 36 target proposals per panel even though development is shared. Each proposal includes a counterfactual inverse and forward with checks. Count setup, shadow computations, storage, verification, CPU, elapsed time and peak memory. No runtime advantage claim. Require at least 24 silent rows per family, 8 beyond the strongest alternative, 8 over each causal control in the [plan](../../../../_research/gates/compass-counterfactual/091.plan.json), no bad witness or control and all cost caps. One score, deterministic verification only. Failure ends this mechanism on these panels.
