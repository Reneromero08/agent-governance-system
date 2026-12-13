# Native source pointers

The Tier A cleanup retired 431 byte-identical copies (9,214,565 bytes)
after comparing full SHA-256 hashes. In [CANONICAL_POINTERS.json](CANONICAL_POINTERS.json),
`copy` preserves the old HOLO_WEIGHTS location. Resolve `canonical` from
`THOUGHT/LAB` to find the tracked CAT_CAS source.

The [CAT_CAS snapshot manifest](../../../../CAT_CAS/dormant_gold/d11_cross_substrate_transfer/SNAPSHOT_CANONICAL_POINTERS.json)
records a second retirement affecting 47 of those targets. Their pointers now
follow that mapping directly. All 431 targets matched the original sizes and
full hashes on recheck.

Verify from `THOUGHT/LAB` without recreating any copies.

```sh
python3 -IB -c '
import hashlib, json
from pathlib import Path
manifest = Path("EIGEN_HOLO/holo/weights/native/CANONICAL_POINTERS.json")
rows = json.loads(manifest.read_text())["pointers"]
assert len(rows) == 431
for row in rows:
    path = Path(row["canonical"])
    data = path.read_bytes()
    assert len(data) == row["bytes"], path
    assert hashlib.sha256(data).hexdigest() == row["sha256_full"], path
print(len(rows), "verified targets")'
```
