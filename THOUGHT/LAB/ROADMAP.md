# THOUGHT/LAB Execution Roadmap

Interactive one-stage-at-a-time checklist for post-refactor **wiring, bug fixes, and cross-lab unifications** inside `THOUGHT/LAB/`.

## How We Use This File
- **One stage at a time:** Only the active stage has `- [ ]` checkboxes; later stages stay parked as 1-line placeholders until the current stage finishes.
- **You drive:** Tick `[x]` on what you want built/fixed (add inline notes like `==skip X==` or `==do Y instead==` right beside any item) and tell the agent **"run checked"**.
- **Lab rules apply:** Pure `THOUGHT/LAB/` payload work follows [LAB_CONTRACT.md](LAB_CONTRACT.md) (normal `.githooks/pre-commit`, zero main ceremony).
- **Never touch:** `THOUGHT/LAB/CAT_CAS/active/` (frontier agent workspace) or the pinned external contracts guarded by `_refactor/check_pinned_contracts.py`.

---

## Stage 1 — High-ROI Lab Wiring & Real Bug Fixes (Complete)

- [x] **1.1 Unified catalytic receipt** — `thought.catalytic_receipt.v1` wired across `CAT_CAS`, `EIGEN_HOLO/holo` (`holo_receipt.py`, `load_holo_v2`, `correction_tape`), `AGENTS/cat_chat`, `AGENTS/feral_resident`, and `AGENTS/turbo_swarm`.
- [x] **1.2 Split the two `EigenProjector` APIs** — `AdapterEigenProjector` separated from the alignment `EigenProjector` (`ace898d4`).
- [x] **1.3 Fix `blend_memories()` unequal superposition** — equal-weight `1/sqrt(N)` unit-sphere superposition with 10 unit tests (`ace898d4`).
- [x] **1.4 Document the `participation_ratio` degenerate boundary** — `_lib/spectral.py` `NaN` vs `0.0` boundary documented and self-tested (`ace898d4`).
- [x] **1.5 Decide the 3 unwired `AGENTS/` bridges** — `cat_chat` <-> `commonsense` CODEBOOK wired (`ace898d4`); `feral_resident` <-> `turbo_swarm` and `market_bot` <-> `cat_chat` receipt wiring explicitly deferred in `PROJECT_CARD.json`.

---

## Stage 2 — Savant's 5 Cross-Lab 1-Day Bridge Tests (Active)

Source: `CAT_CAS/SAVANT_PACK/_generated/SAVANT_THOUGHT_BRAIN_SYNTHESIS.md` §5 (local generated source, outside Git). One-day falsifiable harnesses; tick as each verdict lands.

- [x] **Bridge 3 — one catalytic receipt primitive** — wired across CAT_CAS / HOLO / CAT_CHAT (see 1.1).
- [x] **Bridge 1 — `C(k)` vs `8e` pure-CPU harness** — [`_lib/bridges/bridge1_spectrum_vs_8e.py`](_lib/bridges/bridge1_spectrum_vs_8e.py) passes `--self-test`: spectral profile, pairwise `C(k)` Spearman, `Df*alpha` spread, and `k_95`/`k_8e` Procrustes retrieval.
  - [ ] Run Bridge 1 on real multi-embedder vectors (5 models, 128 shared anchors) and record the verdict.
- [ ] **Bridge 2 — Context selector <-> phase cavity eigenmodes** — retained-mode overlap and phase error with/without relational context.
- [ ] **Bridge 4 — `LIL_Q` rescue floor <-> Kuramoto `K_c`** — sweep context fragments `N=1..16`, look for a sharp `N_c` jump.
- [ ] **Bridge 5 — `c_sem` wave speed <-> SHIFT/STABLE <-> market regime** — historical headline windows; does SHIFT lead realized volatility?

---

## Stage 3 — `FORMULA/active/v2_3` Verdict Re-Adjudication *(Parked — expands after Stage 2)*
- **Parked:** Run the first real `v2_3` verdicts (Q49 `8e` negative control, `v4` QEC `alpha` holdout, top `v2_2` claims Q16/Q25/Q44/Q51/Q54) so `v2_3` holds live evidence, not just schema.
