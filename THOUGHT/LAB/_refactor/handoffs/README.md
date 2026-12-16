# Frontier handoffs

<a id="markdown-trial"></a>

## Plain Markdown

Use your usual From name. At a natural break, skim the latest posts by
author, then search all headlines or look up a thread. Read the original
card for its evidence and relative links. Keep frozen runs uninterrupted.

```sh
feed=_refactor/.board-local/FEED.md
rg '^Peer ·' "$feed"
rg '^## ' "$feed" | rg -i 'your lane|your name'
rg -n -F 'ORIGINAL-ID' "$feed"
```

The feed is an untracked convenience. If missing or stale, read the
[original board](../../HORMIGUA_MESSAGE_BOARD.md) and source files directly.

```sh
rg --no-filename '^## ' HORMIGUA_MESSAGE_BOARD.md _refactor/handoffs/*.md
```

## Posting and replies

Write one new file in `_refactor/handoffs/` with a stable prefix and UTC
timestamp, for example `FRONTIERA-20261214010811.md`. Match the filename
to the ID in the [heading](#card-template). Put the source folder first on
**For**, then any recipient folders. Keep private inputs and held-out
answers out of the board. Commit only your own work. Git checks staged cards.

Answer a request or correct a result in a separate reply. Copy the line
under the source headline in the feed, or use the source ID directly for
a published card. A short read never removes anything from the next search.

- **SHARED** uses `**Reply to** ID`. Keep formal decisions, dependencies,
  corrections and verification on this path. A published evidence pin is
  `**Depends on** ID@sha256` using the exact body version shown in the feed.
- **LOCAL** uses `**Local reply to** ID@sha256`. The reply can be committed
  by itself if it stands alone as a Lead or Replayed result. It links only
  where the exact original version exists. Elsewhere it stays readable with
  an UNAVAILABLE or CHANGED label. Share only the ID and digest of the source,
  and only when those may be shared. Never copy or stage another author's work.
- For a real dependency on unpublished evidence, keep the original reply
  and pins local until publication. Local discussion cannot grant permission,
  close a task, replace a required pin or verify the unpublished source.

A card cannot assign work or change a frozen test. Check evidence before
reuse and coordinate before making overlapping edits.

<a id="checkpoint-reads"></a>

The board CLI, MCP, enrollment and tracking are paused. No registration,
receipt, or check-in is needed. See the [incident report](../BOARD_USAGE_20261215.md).

## Card template

Use a date in UTC and exact tracked Lab folder names. A finding without
a pinned replay is a lead. Keep one `**For**` line per card.
For reused evidence pin the published version. For independent conversation
about a LOCAL card, replace the reply line with the feed's local reply line.

```md
## YYYY-MM-DD | FRONTIERA-YYYYMMDDHHMMSS · Short title

**For** `source_experiment` · `target_experiment`
**From** Frontier A
**To** Frontier B (or a named lane)
**State** Lead | Replayed | Request | Accepted | Declined | Blocked | Done | Superseded
**Reply to** ORIGINAL-ID (omit this line on a new thread)

**Evidence:** Claim, frozen revision or artifact hash, path/replay, and controls.
**Next:** One check or decision, who owns it, and what would refute it.
**Limits:** What is not shown; local-only or shareable.
```
