# Cross-Lab Memory Record Schema (`THOUGHT/LAB/_schemas/MEMORY_RECORD.md`)

Shared metadata contract for vector/resident/conversation memory entries across
`AGENTS/cat_chat/`, `AGENTS/feral_resident/`, and `EIGEN_HOLO/eigen_buddy/docs/vector_elo/`:

- `record_id`: content-addressed SHA-256 or deterministic UUID
- `substrate`: `"cat_chat" | "feral_resident" | "commonsense" | "holo"`
- `content_sha256`: exact SHA-256 of stored payload
- `vector_dim`: integer embedding/eigenbasis dimension (if geometric)
- `elo_metadata`: optional numeric annotation (**metadata ONLY -- zero weight on retrieval ranking**, per `VECTOR_ELO` governance law)
- `parent_receipt_hash`: link to `RECEIPT_SCHEMA.md` provenance chain
