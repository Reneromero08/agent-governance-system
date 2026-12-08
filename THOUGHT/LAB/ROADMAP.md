# THOUGHT/LAB Execution Roadmap

Interactive one-stage-at-a-time checklist for post-refactor **wiring, bug fixes, and cross-lab unifications** inside `THOUGHT/LAB/`.

## How We Use This File
- **One stage at a time:** Only the active stage has `- [ ]` checkboxes; later stages stay parked as 1-line placeholders until the current stage finishes.
- **You drive:** Tick `[x]` on what you want built/fixed (add inline notes like `==skip X==` or `==do Y instead==` right beside any item) and tell the agent **"run checked"**.
- **Lab rules apply:** Pure `THOUGHT/LAB/` payload work follows [LAB_CONTRACT.md](LAB_CONTRACT.md) (normal `.githooks/pre-commit`, zero main ceremony).
- **Never touch:** `THOUGHT/LAB/CAT_CAS/active/` (frontier agent workspace) or the pinned external contracts guarded by `_refactor/check_pinned_contracts.py`.

---

## Stage 1 — High-ROI Lab Wiring & Real Bug Fixes (Active)

- [ ] **1.1 Wire unified catalytic receipt across `holo` and `cat_chat` (Savant Bridge 3)**
  - **Files:** [`_lib/receipt.py`](_lib/receipt.py) · [`EIGEN_HOLO/holo/pipeline/04_calibrate/correction_tape.py`](EIGEN_HOLO/holo/pipeline/04_calibrate/correction_tape.py) · [`AGENTS/cat_chat/catalytic_chat/receipt.py`](AGENTS/cat_chat/catalytic_chat/receipt.py)
  - **Do:** Add thin adapters so `holo` borrow/return sessions and `cat_chat` conversation bundles can emit and verify the single canonical `thought.catalytic_receipt.v1` JSON receipt alongside `CAT_CAS/_lib/evidence_custody.py`.
  - **Why this helps:** Turns three duplicate hand-rolled receipt formats into one verifiable cross-lab restoration primitive with a single smoke test.

- [ ] **1.2 Unify the two conflicting `EigenProjector` APIs in `EIGEN_HOLO`**
  - **Files:** [`EIGEN_HOLO/eigen_buddy/_lib/alignment/eigen_compress.py`](EIGEN_HOLO/eigen_buddy/_lib/alignment/eigen_compress.py) · [`EIGEN_HOLO/holo/weights/pipeline/03_adapter/flat_llm_adapter.py`](EIGEN_HOLO/holo/weights/pipeline/03_adapter/flat_llm_adapter.py)
  - **Do:** Rename or separate the adapter-specific projector class so the two incompatible APIs (`fit/project/reconstruct` vs `init_from_pca/get_pca_vectors`) never collide under one class name.
  - **Why this helps:** Eliminates silent caller confusion across `EIGEN_HOLO` without breaking either module's math.

- [ ] **1.3 Fix `blend_memories()` unequal-superposition bug in `feral_resident`**
  - **Files:** [`AGENTS/feral_resident/QUANTUM_AUDIT.md`](AGENTS/feral_resident/QUANTUM_AUDIT.md) · [`AGENTS/feral_resident/memory/geometric_memory.py`](AGENTS/feral_resident/memory/geometric_memory.py)
  - **Do:** Fix the documented `blend_memories()` normalization/weighting bug audited in `QUANTUM_AUDIT.md` and add a deterministic unit test verifying unit-norm symmetric superposition.
  - **Why this helps:** Closes the single known math bug in `feral_resident`'s geometric memory layer.

- [ ] **1.4 Reconcile `participation_ratio` degenerate-spectrum behavior in `_lib/`**
  - **Files:** [`_lib/spectral.py`](_lib/spectral.py) · [`_lib/qgt_lib/python/qgt.py`](_lib/qgt_lib/python/qgt.py)
  - **Do:** Align the degenerate-spectrum edge contract (or explicitly document and test the exact `0.0` vs `NaN` boundary in `_lib/spectral.py` instead of claiming false bit-parity).
  - **Why this helps:** Stops silent `NaN` vs `0.0` mismatches when callers swap between `qgt.py` and `_lib/spectral.py`.

- [ ] **1.5 Decide the 3 unwired `AGENTS/` bridges (wire or explicitly retire)**
  - **Files:** [`AGENTS/cat_chat/PROJECT_CARD.json`](AGENTS/cat_chat/PROJECT_CARD.json) · [`AGENTS/commonsense/CODEBOOK.json`](AGENTS/commonsense/CODEBOOK.json) · [`AGENTS/feral_resident/PROJECT_CARD.json`](AGENTS/feral_resident/PROJECT_CARD.json) · [`AGENTS/market_bot/PROJECT_CARD.json`](AGENTS/market_bot/PROJECT_CARD.json)
  - **Do:** Add an inline note next to each deciding **wire** or **drop**:
    - `cat_chat` <-> `commonsense/CODEBOOK.json`
    - `feral_resident` <-> `turbo_swarm`
    - `market_bot` <-> `cat_chat`
  - **Why this helps:** Either turns real intended integrations on or permanently kills zombie roadmap claims.

---

## Stage 2 — Savant's 5 Cross-Lab 1-Day Bridge Tests *(Parked — expands after Stage 1)*
- **Parked:** Bridge 1 (`C(k)` vs `8e` across 5 embedders), Bridge 2 (Context selector <-> Phase cavity eigenmodes), Bridge 3 (3-layer catalytic receipt round-trip), Bridge 4 (`LIL_Q` rescue floor <-> Kuramoto `K_c`), Bridge 5 (`c_sem` wave speed <-> `SHIFT/STABLE` paradigm <-> market regime). Source blueprint: `CAT_CAS/SAVANT_PACK/_generated/SAVANT_THOUGHT_BRAIN_SYNTHESIS.md` §5.

---

## Stage 3 — `FORMULA/active/v2_3` Verdict Re-Adjudication *(Parked — expands after Stage 2)*
- **Parked:** Run first real verdicts under `FORMULA/active/v2_3/` (starting with Q49 `8e` negative control, `v4` QEC `alpha` holdout, and top `v2_2` claims Q16/Q25/Q44/Q51/Q54) so `v2_3` holds live evidence, not just schema.
