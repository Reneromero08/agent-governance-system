<!-- CONTENT_HASH: updated -->

# Cortex

The cortex is a semantic search and navigation layer for the repository. It enables agents and skills to query metadata about files, pages, and sections without scanning the filesystem or loading full documents into context.

## Architecture

The cortex uses a **cassette network** - modular SQLite databases with FTS5 full-text search and vector embeddings:

### Cassettes (`NAVIGATION/CORTEX/cassettes/`)

| Cassette | Description | Mutability |
|----------|-------------|------------|
| `canon.db` | Constitutional documents (LAW/) | immutable |
| `governance.db` | Decisions and preferences (CONTEXT/) | stable |
| `capability.db` | Code, skills, primitives (CAPABILITY/) | mutable |
| `navigation.db` | Maps, cortex metadata (NAVIGATION/) | mutable |
| `direction.db` | Roadmaps, strategy (DIRECTION/) | mutable |
| `thought.db` | Research, lab, demos (THOUGHT/) | mutable |
| `memory.db` | Archive, reports (MEMORY/) | append_only |
| `inbox.db` | Staging, temporary (INBOX/) | ephemeral |
| `resident.db` | Per-agent AI memories | read_write |

### Key Components

- `network/cassettes.json` - Configuration for all cassettes
- `network/generic_cassette.py` - Base cassette class with FTS5 + navigation
- `network/memory_cassette.py` - Write-capable cassette for AI memories
- `network/network_hub.py` - Multi-cassette query coordinator
- `semantic/` - Embedding and semantic search utilities
- `meta/` - Historical local indexes retained for comparison
- `db/provenance.db` - Audit ledger for provenance tracking

### Query Interface

Use the MCP tool `cassette_network_query` for semantic search:

```json
{
  "tool": "cassette_network_query",
  "args": {
    "query": "invariants",
    "limit": 10,
    "cassettes": ["canon", "governance"]
  }
}
```

### Navigation

The cassette network supports hierarchical navigation through markdown structure:

- `get_chunk(id)` - Get a specific chunk
- `get_parent(id)` - Navigate up the hierarchy
- `get_children(id)` - Get direct children
- `get_siblings(id)` - Get prev/next at same depth
- `get_path(id)` - Breadcrumb trail to root

This hierarchical navigation enables "System 2" slow thinking - drilling down into detail through `# ## ### ####` heading levels.

## Current Markdown sources

Use the repo graph to find connections across projects. To inspect one
document or verify the inputs to a compression experiment, run these commands
from the repository root.

```bash
python -B NAVIGATION/CORTEX/semantic/scl.py expand '@CORTEX/README#architecture'
python -B NAVIGATION/CORTEX/semantic/indexer.py --dir NAVIGATION
python -B NAVIGATION/PROOFS/COMPRESSION/corpus_spec.py
```

- **Symbols.** Expansion reads the selected files on demand. A section runs
  from its ATX heading up to the next heading of any level. Fenced examples
  stay in their section. Duplicate headings get numeric suffixes. Use
  `scl.py list` for qualified names when projects share a filename.
  `scl.py generate` checks the registry in memory. Refresh after a file changes.
- **Membership.** Git supplies tracked Markdown paths. The reader uses the
  current checkout, skipping missing files, links, the protected root
  instruction file, hidden directories and the directory names in
  [SKIP](semantic/indexer.py). Omitting `--dir` scans all eligible documents.
- **Proofs.** The [v2 baseline](../PROOFS/COMPRESSION/corpus_spec.py) applies
  its include and exclude patterns first. SHA-256 covers original file bytes
  and a separate list of section names, line ranges and text digests. Text
  decoding uses UTF-8 with a Windows-1252 fallback for older reports. Empty
  selections fail. Historical JSON anchors require their original inputs.
- **Direct readers.** The inbox ledger scans the requested folder, including
  new files. The prompt runner hashes the prompt it reads. Neither operation
  requires a repository scan.

The historical `meta/FILE_INDEX.json` and `meta/SECTION_INDEX.json` remain
local. These commands neither depend on them nor rewrite them. Cassette
search and the live repo graph keep their own data.

## History

The cortex evolved through several phases:

1. **v1.0** - Monolithic `system1.db` (deprecated, removed)
2. **v2.0** - `_generated/cortex.db` with section indexes (deprecated, removed)
3. **v3.0** - Cassette network with bucket-aligned partitions

The current architecture prioritizes:
- Modular, semantic-aligned data partitions
- Structure-aware chunking (markdown headers)
- Hierarchical navigation for deep exploration
- Content-addressed verification (Merkle roots)
