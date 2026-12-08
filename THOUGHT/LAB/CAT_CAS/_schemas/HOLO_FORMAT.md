# Canonical `.holo` Executable Geometric-Memory Format (`L1-08`)

**Schema family:** `CAT_CAS_HOLO_GEOMETRY`
**Current version:** `1.4.0` (`HOLO_RUNTIME_INTEGRITY_V1`)
**Strict validator:** `THOUGHT/LAB/CAT_CAS/_lib/holo_schema.py`
**Reference C runtime:** `THOUGHT/LAB/CAT_CAS/primitives/p03_holo_runtime/holo_runtime/`

## 1. Lineage Disambiguation (Unifying `HOLO/` vs `CAT_CAS/` vs `HOLO_WEIGHTS/`)

Do not conflate historical `.holo` generations:
- **Weight-compression `.holo` (`33_mera_compression/`, `HOLO/`, `HOLO_WEIGHTS/`):** MERA/SVD compressed neural weight containers (note: U-level cosine `0.84-0.89` is superseded by W-level measurements `0.34-0.57` at `k=256`; pinned `_analytic_merged.holo` stays in `4_holographic/33_mera_compression/`).
- **Executable geometric-memory `.holo` (`v1.4.0`, `CAT_CAS_HOLO_GEOMETRY`):** Unresolved relational geometry object storing fold-orbit coordinates, carrier status, ordered path history, explicit boundary projection, invariant family, and software-level restoration record.

## 2. Required Top-Level Fields (`v1.4.0`)

| Field | Role | Strict Rules |
| :--- | :--- | :--- |
| `schema_family` | Identity | Must equal `CAT_CAS_HOLO_GEOMETRY` |
| `schema_version` | Version | Must equal `1.4.0` |
| `integrity_profile` | Profile | Must equal `HOLO_RUNTIME_INTEGRITY_V1` |
| `materialization_mode` | Mode | One of `native_holo`, `hybrid`, `materialized_fallback` |
| `lifecycle_state` | Phase | One of `initialized`, `evolved`, `projected`, `restored` |
| `geometry` | `HoloGeometry` | `{neutral, basis, coordinates}` |
| `carrier` | `HoloCarrier` | `{carrier_type, substrate_status}` |
| `evolution` | `HoloEvolution` | `{operator_id, path_history: [{index, operator, pre_digest, post_digest, step_digest}]}` |
| `projection` | `HoloProjection` | `{operator, boundary_crossed}` |
| `invariant_family` | `HoloInvariantFamily` | Predeclared typed relations evaluated only at boundary |
| `restoration` | `CatalyticRestoration` | `{restored, evidence_level, verification_scope, closure_law}` |
| `object_digest` | Integrity | SHA-256 over canonical JSON payload excluding `object_digest` |

## 3. Fail-Closed Semantic Integrity Rules

1. `path_history` indices MUST be strictly monotonic (`0, 1, ..., k-1`) with chained `post_digest[i] == pre_digest[i+1]`.
2. Any post-serialization lifecycle mutation (e.g., flipping `restored: true` or `lifecycle_state` without recomputing valid path/object digests) MUST be rejected by `holo_schema.validate_holo_object()`.
3. Forbidden answer-smuggling keys (`secret_d`, `hidden_factor`, `p_factor`, `q_factor`, `cached_answer`) at any nesting depth MUST fail closed.
