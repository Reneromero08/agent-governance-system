# Raw PDFs Archived

The raw PDF corpus originally stored at:

`THOUGHT/DEPRECATED/FERAL_RESIDENT/perception/research/papers/raw/`

was removed from this repository after confirming it matched the archived copy at:

`/run/media/reneshizzle/Seagate/Reneshizzle SG/CCC/01_AGS_ARCHIVE/04_PROMPTS_AND_DOCS/Documents/Research Papers/Arxiv Menu_2/raw/`

The repo copy contained 99 files, about 195M total. A filename and SHA-256 manifest comparison matched the archive copy exactly.

The raw PDF path is ignored in `.gitignore` so these external paper artifacts do not get reintroduced into the repository.

## December 13, 2026 verification

The [current checksum list](../../../../../_archive/2026-12-13_feral_pdfs.sha256)
covers the 99 archived PDFs (203,766,565 bytes). Paths are relative to
`Arxiv Menu_2/raw/`. All 99 filenames have matching Markdown stems in
the adjacent `markdown/` directory.

The separate [Lab manifest](manifest.json) shares 98 paper IDs with this
corpus. The archive includes `rag/2410.12837.pdf`. The Lab manifest instead
lists `2405.21060`. Preserve the two records separately until the difference
is resolved. The original comparison above describes the former raw folder.
