# CAT_CAS Shared Primitives (`THOUGHT/LAB/CAT_CAS/_lib/`)

Canonical reusable Python modules for `CAT_CAS`. Local `catalytic_tape.py` and
`reversible_cpu.py` files inside Tracks 1-6 and `b07_decoder_49/` are thin 8-line
compatibility shims delegating here (`L1-01` verified).

- `paths.py` -- `repo_root()`, `cat_cas_root()`, `find_exp()`, and `resolve_path()` (reads `control/path_aliases.json`)
- `catalytic_tape.py` -- canonical reversible catalytic tape primitive
- `catalytic_engine.py` -- catalytic engine driver
- `reversible_cpu.py` -- canonical reversible CPU primitive
- `tree_eval.py` -- catalytic tree evaluation helper
- `no_smuggle_gate.py` -- pure-stdlib hardened no-smuggle + random-private-fold gate (`--self-test`)
- `holo_schema.py` -- strict `.holo` v1.4.0 validator + tamper/smuggle detector (`--self-test`)
- `evidence_custody.py` -- fail-closed SHA-256 manifest + quorum replay verifier (`--self-test`)
