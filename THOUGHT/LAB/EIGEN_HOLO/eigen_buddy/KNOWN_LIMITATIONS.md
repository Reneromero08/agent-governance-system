# KNOWN LIMITATIONS

Research-Gate: diagnostic evidence timeline and recorded limitations; no optimization, no gate promotion, and no crossing claimed.

This record supersedes [the original issues](_archive/roadmaps_v1/IMPLEMENTATION_ISSUES.md).
Use the [roadmap](ROADMAP.md#5-open-targets-each-with-a-falsifier) for success criteria
and the [handoff](HANDOFF.md#7-quick-verification) for CPU checks.

## Evidence timeline

The dates below identify the source records. This review on 2026-12-13 compares
the saved results with the checked-in code. No model runs were repeated for it.

| Date | Recorded observation | Limit on the claim |
| --- | --- | --- |
| 2026-01-08 → 01-10 | [ESAP](docs/ALIGNMENT_README.md) reported a +0.8430 cosine gain in a small example and +0.4280 across [three benchmark pairs](alignment/benchmarks/results/metrics.json). | Sorting both spectra makes Spearman 1.0 automatic without ties. The 218 evaluation words include three anchors. Top-10 neighborhood overlap was 23.5–27.5%. |
| 2026-01-10 | A [separate control](alignment/benchmarks/validation/results/held_out_resistance.json) used 65 anchors and 50 disjoint test words. Both random and trained vectors fit the anchors near 0.96. On the test words the mean aligned cosines were −0.0045 and 0.5185 respectively. | The [script](alignment/benchmarks/validation/held_out_resistance.py) tested one trained pair, MiniLM and MPNet. The gap supports transfer for that pair. It gives no message retrieval rate. |
| 2026-01-16 → 01-17 | [Vector communication](../../PLATONIC_IDEALISM/experiments/vector_communication/README.md) passed six checks. One Nomic → MiniLM configuration retrieved one message from eight choices in 30/30 trials with half the coordinates masked. | The [scaled Nomic → MPNet test](../../PLATONIC_IDEALISM/experiments/vector_communication/results/dark_forest_scaled_results.json) scored zero even without masking. The receiver had candidate text in both experiments. |
| 2026-01-25 | The [cassette integration](alignment/cassette-integration/README.md) returned to the Lab after the January 10 handshake milestone. | The shared handshake checks spectral compatibility. A working cassette exchange and semantic transfer each need separate tests. |
| 2026-05-19 → 05-20 | [Curriculum](FINAL_REPORT.md#3-math-curriculum-15-sections) multiplication reached 100% with separate operand embeddings. The [roadmap](ROADMAP.md) records the calculator's learned readout near 33%. | The [calculator](models/holographic_calc.py) now substitutes a product table. A held-out readout test without the table remains open. |
| 2026-05-24 | The [distillation log](distill/eval/run_output.txt) records 143 matrices in 46.5 seconds. The [18-phase account](distill/HANDOFF.md) describes training, pointer tests and guided Fibonacci output. | The 1.6 MB phase archive omits singular vectors. Training prompts were reused at generation time. The guided output leaves general code generation and whole-state restoration unverified. |
| 2026-12-12 → 12-13 | The [Native Eigen comparison](../../_refactor/test_native_eigen_contract.py) checks CPU parity. The [spectral codec tests](alignment/tests/test_eigen_compress.py) and [model adapter tests](../holo/tests/test_eigen_adapter.py) cover projection and archive behavior. | These checks address implementation contracts. Accuracy after lossy projection, learned arithmetic and energy use require their own measurements. |
| 2026-12-23 | [Architecture & Waves 63–65 comparison](ARCHITECTURE.md) tested unmodified `CatalyticCoreV2` on `0% GPU` CPU: (a) on stateless 1-shot unseen-prime/dihedral probing (Wave 64A, phase-native inputs omitting all multiples of 12 and `2k/N`), `PhaseNativeUniversalRadar` hit `87/96 (90.62%)` vs `Linear Ridge 21.88%` (`p=4.68e-19`) and tied parameter-matched `Real-MLP` (`89/96 = 92.71%`, `p=0.7744`); (b) on a stateful `S_clean=0` dirty-tape catalytic crucible (Wave 65A, 256 unseen random `T^32` tapes, mandatory `< 1e-4` restoration), `CatalyticCoreV2` (`16.9K` params) scored `75.39%` acc & `100.0%` `< 1e-4` restore (`4.00e-6` max err, `75.39%` Joint) vs `Real-Valued Reversible Feistel` (`15.8K` params, `58.98%` Joint, `p=3.22e-5`) and all 6 irreversible `GRU`/`MLP`/`ResMLP` baselines (`0.00%` Joint, `p=1.59e-58`), with `Freeze-Dirty-Tape` (`46.5%`) and `Skip-Uncompute` (`46.5%` / `0%` SHA) kill controls. | Single-seed runs; Wave 64A shows phase-native representation (not complex-vs-real neural superiority) drove the stateless gain; Wave 65A reaches `75.4%` (not `100%`) on 8-bit delayed retrieval and uses `W_0` during forward training equally for both reversible models while running full reverse algebraic uncomputation at test; harder nonlinear multi-step XOR/scaling remains open. |
| 2026-12-23 | [Wave 66A multi-seed scaling & `EigenBuddyV3 (Q16)` integration](ARCHITECTURE.md#43-multi-seed-scaling-law-cross-step-xor--eigenbuddyv3-q16-wave-66a-red-teamed) eliminated the `W_0` training shortcut (true reverse uncomputation every training & test batch), matched `lr = 3.5e-3` across all 4 models (`3` seeds = `768` pooled unseen test episodes, `d=32`), and added [test_core_v3.py](alignment/tests/test_core_v3.py) (`7/7` pass). `EigenBuddyV3(Q16)` achieved literal `0.0` restore error & `100%` `q1000`/`q65536` SHA-256 across all horizons (`T=4, 8, 12`, XOR) and all 4 KB151 fixed tapes, led cross-step nonlinear XOR (`64.58%` vs `Real-Feistel 57.55%`, `p=1.02e-3`), and beat `Real-Feistel` at `T=4` (`79.04%` vs `73.83%`, `p=2.93e-4`) while `Irreversible GRU` scored `0.00%` Joint everywhere. | Under matched `lr = 3.5e-3`, `CatalyticCoreV2` beat `EigenBuddyV3(Q16)` on `T=4` retrieval (`84.25%` vs `79.04%`, `p=1.98e-4`, causing Wave 66A's pre-set `>=0.80` gate to read `False`), and at fixed `d=32` on `T=8..12` `Real-Feistel` matched/edged complex models (`67.1%/61.7%` vs `V3 63.5%/60.2%`) at ~7x lower train time. `skip_uncompute` destroys `sha_q16` (`0.0`) while leaving raw `T=4` eval acc at `75.5%` due to write amplitude exceeding `|W_0|=1`. |
| 2026-12-23 | [Wave 67A linear-vs-nonlinear catalysis boundary & `NonAbelianGroupFeistelV3` unification](ARCHITECTURE.md#44-linear-oblivious-vs-nonlinear-adaptive-catalysis-boundary-nonabeliangroupfeistelv3-wave-67a-red-teamed) unified the 4-shear `SL(2d)` `Q16` core into [nonabelian_v3.py](core/nonabelian_v3.py) + [test_nonabelian_v3.py](alignment/tests/test_nonabelian_v3.py) (`3/3` pass). On Regime 1 (external-token `S_5`), `NonAbelianGroupFeistelV3` hit `100.0%` on unseen `L=4` and zero-shot `L=6, L=12` (`0.0` restore, `0.000107` shadow leak, vs Abelian bag `3.12%`). On Regime 2 (strictly disjoint `768 / 256` `L=5` adaptive state-dependent `S_5`, `eff_gid = gid ^ nlL[q_{t-1}]`), ALL THREE models collapsed (`Linear BCKLS = 5.47%` exact / `52.5%` slot; `Nonlinear Shear 2-Pass = 0.00%` / `28.5%`; `Single-Pass EigenBuddyV3 = 0.00%` / `37.7%`), and nonlinear 2-pass shadow cancellation suffered a `4,000x` `W_0` leakage spike (`1.1599` vs `0.000290`). | Proves that 2-pass shadow cancellation is strictly a linear-oblivious (`BCKLS`) mechanism; strictly unseen state-dependent adaptive `S_5` (`C-Wall 2 / C-Wall 3` boundary) remains unsolved by both linear and current single-pass nonlinear catalytic models. |
| 2026-12-23 | [Wave 68 unified `EigenBuddyV4` RTX 3060 GPU crucible](ARCHITECTURE.md#45-unified-eigenbuddyv4-crucible-on-rtx-3060-cuda-wave-68-red-teamed) added [eigen_buddy_v4.py](core/eigen_buddy_v4.py) + [test_core_v4.py](alignment/tests/test_core_v4.py) (`5/5` pass CPU & CUDA; `all_passed=True` in `123.82s`). Achieved machine-precision `O(1)` tape-activation reversible autograd parity (`grad_param=1.78e-15`, `293.5x` saved-activation reduction at `T=256`, `5.59x` RTX 3060 speedup), `100.0%` on `T=4,8,16,32` cross-time XOR (`0.0` restore even on `8x` OOD `scale=32` dirty tapes via Paeth 3-shear Fourier init), `100.0%` on unseen-prime `SO(2)` phase addition (`q=23..59`), `1.96%` 100-cycle `Df` drift (vs `84.75%` raw) + 1-byte checkpoint tamper rejection, and broke Wave 67A's `0%–5.5%` adaptive `S_5` wall up to `51.56%` exact on disjoint `L=5` (`26.95%` unseen-length `L=6`, `0.0` restore, `0.00209` leak) via `catalytic_lockstep_adaptive()`. | Red-team audited: (1) `O(1)` memory applies to reversible tape activations wrt `T` excluding `O(B*T)` read-only `u_seq`; (2) Pillar 2 tests continuous `SO(2)` phase addition on unseen prime samples, not discrete integer-division extrapolation; (3) Pillar 3 trains with `K=4..24` random XOR queries/rollout (1 unseen pair at test); (4) Pillar 4 lockstep uses twin `SL(10)` tapes + `T*(d_in+c_clean)` reverse trace (NOT `S_clean=0`, NOT a `C-Wall 2` crossing), `Clean-Only` GRU is a same-clean-width parameter-unmatched control, and the exploratory 5-point single-seed sweep was non-monotonic (`c=1: 32.8%`, `c=2: 21.9%`, `c=8: 51.6%`). |
| 2026-12-23 | [Wave 69A/69B `EigenBuddyV4` multi-seed hardening & live `CKR v2` integration](ARCHITECTURE.md#46-multi-seed-hardening-0-byte-trace-feistel-fast-reversible_gradtrue--live-ckr-v2-integration-wave-69a69b-red-teamed) added `catalytic_lockstep_feistel_tracefree` (`0` trace bytes), `catalytic_lockstep_prototype`, `shuffle_gate` causal ablations, and precomputed-shear `reversible_rollout_sl4` ([test_core_v4.py](alignment/tests/test_core_v4.py) `6/6` pass CPU & CUDA). **69A:** On 3 seeds of disjoint `L=5` adaptive `S_5`, `lockstep_adaptive_c8` (`5,321p`) hit `51.95% ± 7.45%` (`0.0` restore, `0.00394` leak, `0.65%` under same-weight `shuffle_gate`) vs larger irreversible GRU (`6,243p`, `53.65%` raw, `0.0%` Joint by construction), `0`-byte-trace Feistel hit `25.39% ± 9.59%` (`0.0` restore, `0.13%` under `shuffle_gate`), and live `reversible_grad=True` hit `100.0%` on `T=4..32` XOR (`41.25s`). **69B (`all_passed=True`, `38.73s`):** Live `CKR v2` drop-in (`9,126p`, `3.07s`) matched `V2` (`68.75%`, `0.0` exact rollback, poison/tamper rejected) on `64` unseen Wave 63 pools, and hit `98.44% (63/64)` / `32/32` live `plugin_ckr_sched.so` resolutions (`0.0` rollback) on controlled 4-op `S_5` anagram chains vs `V2 68.75%`, `StaticMLP 50.0%`, `GRU 95.31%` raw. | **69A Part 1 failed its `<= 1e-2` leak gate (`all_passed=False`)** because unregularized `tracefree_feistel_0bytes` had `w0_leak_max=0.0914` (`9.1x` over gate); `lockstep_adaptive_c8` still uses twin tapes + `T*(d_in+8)` trace (`0.00394` residual leak, not `S_clean=0`); discrete hard-STE prototype lockstep collapsed (`0%–1.6%`) on chaotic `S_5`. **69B:** Track 1 proves drop-in compatibility & exact rollback, not top-1 gain over `V2`/`MLP` (`blind_arithmetic` remains `16.7%` under text hashing); Track 2 is a controlled synthetic `S_5` 4-op oracle (not a real compiler repo), and `V4 (63/64)` vs `GRU (61/64)` raw is not statistically separated (`GRU` `0.0%` Joint is structural). |
| 2026-12-23 | [Wave 70A/70B/70C diagnostic trade-offs](ARCHITECTURE.md#47-diagnostic-trade-offs-orthogonality-regularized-0b-trace-feistel-phase-native-ckr-v2--real-lab-py-triage-wave-70a70b70c-red-teamed) added `feistel_orthogonality_loss()` to [eigen_buddy_v4.py](core/eigen_buddy_v4.py). **70A (`all_passed=False`):** Cut 0-byte-trace Feistel `W_0` leak `18.9x` (`0.0914 -> 0.00484`, `< 1e-2` all 3 seeds; `0.00510` on `4x` OOD `scale=16` tapes) with `0.0` restore and `0.0013` shuffle kill, while `L=5` traded down to `21.22% ± 3.54%` (below preset `>=0.25`). **70B (`passed=False` vs `>=0.85`):** Stripping `_mod4/_mod3` and adding 16 generic bases (omitting multiples of 12) jumped `V4` from `68.75% -> 82.81%` (`blind_arithmetic: 16.67% -> 75.00%`, `0.0` rollback), tying `Ridge` (`82.81%`, `arith=91.67%`) and `MLP` (`82.81%`, `arith=62.5%`, `0.0%` Joint). **70C (`passed=False` vs `>=0.85`):** On 24 injected AST-defect pools from 6 strictly unseen real Lab `.py` files, `V4` hit `70.83%` (`0.0` rollback) vs `Cold/Rand/Ridge 25.0%`, `TorusSim 50.0%`, `MLP 87.50%` raw (`0.0%` Joint). | All three Wave 70 tracks are negative diagnostic runs under their preset gates (`all_passed=False`): 70A shows an accuracy-vs-leak trade-off on twin `SL(10)` tapes (still nonzero `~5e-3` leak, not `S_clean=0`); 70B recovers arithmetic within-harness but only ties baselines overall and trails Ridge on arithmetic; 70C tests 4 synthetic AST-defect injections on 6 real files (24 pools) and trails stateless MLP raw accuracy by `16.7 pp` (`4` pools). |
| 2026-12-24 | [Wave 71A/71B `EigenBuddyV4.2` engine & real Lab `.py` speculative search](ARCHITECTURE.md#48-eigenbuddyv42-multi-layer-phaseattn-o1-feistel-autograd-residual-0b-trace-feistel--real-lab-py-speculative-tree-search-wave-71a71b-red-teamed) added multi-layer `n_layers >= 1`, `PhaseQueryAttentionReadoutV4`, `_ReversibleTraceFreeFeistelFnV4`, residual 3-round 0-byte-trace Feistel, and `SpeculativeTapeSession` (`test_core_v4.py` `7/7` pass CPU & CUDA). **71A (`all_passed=True`, RTX 3060 `118.9s`):** `O(1)` tape-activation Feistel autograd matched reference grads (`grad_param=2.22e-16`), cut reported saved activations `47.8x -> 107.4x` (`T=8..64`, affine `12.51 + 0.75*T` KiB vs `82.70 + 100.25*T` KiB), 3-layer `PhaseAttn` `SpeculativeTapeSession` hit `0.0` restore across 16 branches + commit rollback; 3-round residual 0B-trace Feistel (`26,668p`) jumped `+33.08 pp` over Wave 70A to `54.30% ± 5.53%` (`L6=23.83%`, `shuf=0.26%`, `0` trace bytes, `0.0` restore, `w0_leak_scale4=0.00475`, `ood16=0.00371`). **71B (`all_passed=False` [unsatisfiable gate], CPU `29.3s`):** Across 6 unseen real Lab `.py` scaffolds x 24 closed-set 4-op anagram permutations (`144` real `compile()`+AST programs, `79.17%` FAIL majority), `V4.2` (`22,034p`, `n_layers=2`, `PhaseAttn`, `SpeculativeTapeSession`) hit `85.42%` (`123/144`), `6/6` live `CkrV2Runtime` Top-1, `0.0` exact rollback (`85.42%` Joint) vs `GRU` (`22,105p`, `80.56%`, `6/6` Top-1, `0.0%` Joint), `StaticMLP` (`20,353p`, `79.17%` constant-FAIL, `0/6` Top-1, `0.0%` Joint), and `V2` (`6,147p`, `73.61%`). | Red-team audited (`6b2aae23996447d00dfa`, `8678007b1a76d5aee4fb`, `helper_count=0`): **71A:** `26,668p` is `5.01x` Wave 69A lockstep (`5,321p`) and `4.27x` GRU (`6,243p`) with margins within 1 SE (`3.20 pp`), total retained footprint remains `O(T)` due to `0.75 KiB/step` input `x`, twin `SL(10)` tapes + nonzero `~4.7e-3` leak != `S_clean=0`, and `L6` drops `-30.47 pp` without a matched L6 comparator. **71B:** Preset `+0.25` over `0.7917` majority MLP (`1.0417 > 1.0`) is mathematically unsatisfiable (`all_passed=False` preserved untouched); single-seed run clustered on `N=6` files, prefix-only `src[:400]`, synthetic 4-op validity harness (not runtime tests), unreported minority-class F1/PR-AUC/balanced-acc, and `6/6` Top-1 ties `GRU`. |

The [May deployment proposals](PRACTICAL_REPORT.md) and [undated MERA sketch](distill/sandbox/operad_mera/MANIFESTO.md)
have no verified deployment result. For catalytic claims, record the initial
state, restored state and control alongside the task metric. A byte comparison
alone cannot establish energy use.

## 1. Open and resolved measurements

| ID | Failure | Measured | Status |
|----|---------|----------|--------|
| L1 | Multiplication collapse under Born-rule output | ~33% after 30 epochs; division 91.8%; add/sub ~50% | Open, architectural |
| L2 | Unseen-moduli generalization | 100% in-distribution (mod 2-19), 0% unseen (mod >= 23) | Mitigated by workaround, not solved |
| L3 | Df rank collapse under phase noise | 100% drop without thermo; 33.4% (200 vec) and 37.5% (8,904 vec) with it; target 10% | Partially mitigated |
| L4 | Zero-shot untrained Core | Outputs near zero in the original run. Single-sample coherence is always 1.0. | Expected, training required |
| L5 | Signed phase in arithmetic | The attention layer uses signed phase. Arithmetic gain remains unmeasured. | Open |
| L6 | r computation averaged over N*D | r = 0.201 with perfectly aligned vectors | Fixed (per-dimension averaging) |
| L7 | Single-layer output drift | correct for 2-3 tokens, then drift | Open, known |

## 2. L1 multiplication: the 33% collapse

The original learned readout rose from 12.9% to 32.9% with per-operation scale
and bias (8 parameters). A larger model (d=48, H=6, L=4) reached 23.1%. Loss
plateaued near 0.003. The proposed link to phase readout remains a hypothesis.

Today [`HolographicCalc.born_readout`](models/holographic_calc.py) replaces
multiplication results with `mul_table[a, b]` after applying scale and bias.
To test R1, score the learned output on held-out products with the lookup and
per-operation parameters excluded. Report lookup accuracy separately.

## 3. L2 modulus: 0% on unseen moduli

A discrete modulus embedding leaves unseen entries untrained. The workaround
predicts (a+b)/max_sum, then applies modulo in Python. It reached 100%
on moduli 31, 37, 41, 43, 47, 53 and 59. This tests learned addition with
external reduction. A frozen sinusoidal encoding generalized to modulus
31 and failed by 47. R2 still requires the modulus inside the model.

## 4. L3 directional diversity

A global phase rotation per vector preserves the span. Phase noise can
change the Kuramoto order parameter and phase-based Df while directional
diversity continues to collapse. The reported thermodynamic intervention
reduced the drop from 100% to 33–37%, missing the 10% target. Per-dimension
or additive directional noise would test a different mechanism.

## 5. L4 zero-shot output and coherence

The untrained Core produced near-zero outputs after projection. The
[current engine](core/engine.py) computes one phase per sample, then averages
the cosines and sines across the batch. With one sample the resultant length
is always one, even for random weights. With multiple samples it can vary.
The [old zero-shot criterion](_archive/roadmaps_v1/HANDOFF_V2.md) remains withdrawn.

## 6. L5 signed phase in the arithmetic readout

[Attention](core/attention.py) rotates values by `si = Im(QK†)`. An evaluation
must distinguish preserving a supplied sign from learning an arithmetic rule.

The calculator already combines real and imaginary components before the L1
lookup. R5 still needs matched real-only and complex decoders on arithmetic.

## 7. Closing conditions

| ID | Evidence needed |
| --- | --- |
| L1 | ≥90% held-out multiplication without lookup or per-operation parameters |
| L2 | ≥90% on unseen moduli with the modulus in the compute path |
| L3 | Directional Df within 10% of its starting value after 100 cycles |
| L4 | A trained Core and a coherence metric that varies on the evaluation data |
| L5 | Real-plus-imaginary readout beats a matched real-only readout by ≥10 percentage points |
| L7 | Correct generation beyond three tokens on independent prompts |

For each mitigation, retain the original failure alongside the new metric,
test conditions and a link to the evidence. L6 records a resolved defect.
