# CORTEX and Cat Chat compatibility audit

12 December 2026 · AGS `fa0d8af5` · Read-only audit of the existing engines,
callers and local metadata. No chat history, model download or database was
needed.

## What can be shared

All nine class methods in [CORTEX](../../../NAVIGATION/CORTEX/semantic/embeddings.py)
and [Cat Chat](../AGENTS/cat_chat/catalytic_chat/embedding_engine.py) match when
parsed as Python syntax trees. This covers construction, lazy model loading,
single and batch encoding, cosine similarity and three serialization methods.
Method names, default model (`all-MiniLM-L6-v2`) and vector width (384) agree.
The graph's six duplicate-method hits were a starting point.

The [contract tests](test_embedding_contract.py) passed with a deterministic
encoder. They cover empty text, batch ordering, model overrides, zero-vector
similarities, malformed data and both directions of a 1,536-byte float32
round trip. They exercise the wrappers and codecs. They do not measure model
quality or validate an archived database.

Keep both class names, factory imports and lazy instance lifetimes. Share
the numerical and codec implementation behind those entry points if their
deployment environments can import it independently. Keep storage and
validation separate. For example, both engines encode blank text as a zero
vector while [Cat Chat persistence](../AGENTS/cat_chat/catalytic_chat/vector_persistence.py)
rejects an all-zero blob. Moving that rejection into the common encoder would
change the behavior of existing callers.

| Source | Direct Python import sites found in tracked files |
|---|---|
| CORTEX | 10, including the CAPABILITY model registry, cassette memory, indexing, search and five commonsense evidence scripts |
| Cat Chat | 7, including its package exports, migration, a persistence test and four archived legacy scripts |

These are static import sites, not counts of running processes. Preserve
the cassette network and both entry points. A shared module should avoid
importing either application's package initializer. Check a real local
model and the existing vectors before changing the persistence format.

## What needs cleanup

The live AGS graph and the older CORTEX Markdown indexes have different
consumers. The graph cannot directly replace CORTEX section anchors and
the compression corpus allowlist.

| Local artifact | Audit result |
|---|---|
| `meta/FILE_INDEX.json` · SHA-256 prefix `3f06e9cd92b9` | 543 entries. 61 current text hashes, 64 changed, 417 absent at their recorded paths, one protected root entry skipped. |
| `meta/SECTION_INDEX.json` · SHA-256 prefix `834cac1efd13` | 10,611 entries. Excluding protected root entries in both sources, 10,062 anchor/hash pairs match, 69 occur only in the file index and 485 only in the section index. |

File hashes follow the indexer's UTF-8 text read and re-encode convention.
Section comparisons count duplicate occurrences. An absent path can be a
move or archive. These results do not establish data loss.

1. **Protect existing readers.** [Compression](../../../NAVIGATION/PROOFS/COMPRESSION/corpus_spec.py)
   uses the file index as an allowlist. [SCL](../../../NAVIGATION/CORTEX/semantic/scl.py)
   also reads it. The [prompt runner](../../../CAPABILITY/SKILLS/utilities/prompt-runner/run.py)
   and [inbox ledger](../../../CAPABILITY/SKILLS/inbox/inbox-report-writer/generate_inbox_ledger.py)
   look for section indexes. Both local files were outside the tracked set.
2. **Repair the builder before regeneration.** The committed
   [indexer](../../../NAVIGATION/CORTEX/semantic/indexer.py) contains a literal
   NUL on line 86 and a broken newline literal on lines 149–150. Replacing
   both in memory allowed compilation under Python 3.14. Its default
   `CANON` directory is absent at the AGS root. The current walk can reach
   the write step with zero files. Require a deliberate source set, reject
   absent or empty inputs and compare both outputs in isolation before
   publishing. Confirm corpus membership and anchor resolution first.
3. **Retire obsolete code separately.** Commit `751153f3` deprecated
   System1. The [toolkit](../../../CAPABILITY/SKILLS/cortex-toolkit/run.py)
   dispatches only `verify_cas` and `summarize`. Its undispatched
   `op_build` still names undefined defaults, and `op_verify_system1`
   remains in the file. The missing `db/cortex.build.py` is handled by an
   active summary fallback. Extract and test the formatter before retiring
   the obsolete loader. Preserve the cassette and summary paths.

Run the offline checks from the Lab with
`../../.venv-linux/bin/python -IB _refactor/test_embedding_contract.py`.
