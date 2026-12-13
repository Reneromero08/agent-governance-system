# Cortex Toolkit

Run `python run.py input.json output.json` from this skill directory. The
dispatcher accepts two local operations. Both use GuardedWriter for JSON
output. Use an approved output location under `LAW/CONTRACTS/_runs`.

## Check CAS integrity

Supply the directory containing SHA-256 named blobs. The response reports the
total checked and the paths of any corrupt blobs.

```json
{
  "operation": "verify_cas",
  "cas_root": "NAVIGATION/CORTEX/CAS"
}
```

## Summarize a section

Supply the section metadata and exact text. The formatter returns a safe
filename, Markdown summary and its SHA-256. No index build is needed.

```json
{
  "operation": "summarize",
  "record": {
    "section_id": "README.md::overview",
    "heading": "## Overview",
    "start_line": 10,
    "end_line": 25,
    "hash": "abc123..."
  },
  "slice_text": "## Overview\n\nThis is the overview section..."
}
```

For live Markdown fingerprints and symbol expansion, see the
[CORTEX guide](../../../NAVIGATION/CORTEX/README.md).
