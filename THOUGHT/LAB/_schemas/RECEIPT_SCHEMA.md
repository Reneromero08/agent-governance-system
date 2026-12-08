# Unified Cross-Lab Catalytic Restoration Receipt Schema (`THOUGHT/LAB/_schemas/RECEIPT_SCHEMA.md`)

Implements Savant Bridge 3 across all four layers (`tape`, `holo_weights`,
`formula_evidence`, `conversation_bundle`) via `THOUGHT/LAB/_lib/receipt.py`:

```json
{
  "schema": "thought.catalytic_receipt.v1",
  "layer": "tape | holo_weights | formula_evidence | conversation_bundle",
  "operation": "<operator_id>",
  "pre_sha256": "<64-hex>",
  "post_sha256": "<64-hex>",
  "pure_catalytic": true,
  "restored": true,
  "parent_receipt_hash": "<64-hex or empty>",
  "metadata": {},
  "receipt_hash": "<sha256 of canonical JSON without receipt_hash>"
}
```

## Invariants
1. `pure_catalytic == true` REQUIRES `post_sha256 == pre_sha256` (fail-closed).
2. `receipt_hash` seals all fields via canonical sorted-key JSON with `allow_nan=False`.
3. Packet-level file custody delegates directly to `CAT_CAS/_lib/evidence_custody.py`.
