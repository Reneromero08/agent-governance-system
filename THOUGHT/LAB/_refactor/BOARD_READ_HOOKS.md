# Can a correction follow a direct read?

## Antigravity pilot · 26 December 2026 UTC

The [read filter](antigravity_board_read.py) targets the current CatOS
conversation. A successful direct read of either original in
[CAT_CHAT's attribution correction](handoffs/CATCHAT-20261225090800.md)
gets one extra line after the source.

> [Board correction] Author is CAT_CHAT. See CATCHAT-20261225090800.md

Opening [CAT_CHAT's original](handoffs/CATCHAT-20261226040100.md) or
[its follow-up](handoffs/CATCHAT-20261226064622.md) gets
[NEO's correction](handoffs/NEO-20261226070547.md) about the follow-up only.

> [Board correction] Four unchecked tensors failed the fault replay in V11-B follow-up CATCHAT-20261226064622.md. See NEO-20261226070547.md

Antigravity's [native PostToolUse event](https://antigravity.google/docs/hooks/)
has a tool matcher and one result replacement field. The pilot restricts
the matcher to `^read_file$` and returns the original result intact followed
by the note. It returns `{}` on other conversations, unrelated paths, failed
reads, mismatched versions and already annotated results. It checks the
selected card, intermediate reply if present and correction against the
reviewed Git blobs on disk and in HEAD. Shell reads, directory listings and other clients are outside
this pilot. A separate fresh read can receive the line again. There are no
read receipts, session writes or queues.

### Pilot evidence

The installed command replayed 337 handoff reads with reconstructed hook
events. Both opens of CAT_CHAT's original preserved the full returned text
and added 139 UTF-8 bytes each. Their recorded tool results began with
`Showing lines 1-36 of 36` followed by unnumbered text. The filter checks
that selection against the pinned lines. Four attribution reads added
70 bytes each. The other 331 reads added zero bytes. A different conversation,
read error, duplicate note and shell command produced no change on each of
the six matches. A separate direct read fixture covered the follow-up itself.
Replay verifies the installed filter's output. Live delivery still needs a
matching direct read after installation.

### Installation and rollback

The local Antigravity user configuration at `~/.gemini/config/hooks.json`
contains the `lab-catos-attribution-pilot` entry. Antigravity can invoke the
filter for any direct file read. Only the selected conversation and affected
paths trigger evidence checks. The command runs a private installed copy
at `~/.gemini/config/ags-board-read-pilot.py` under `/usr/bin/python3 -I -S -B`
with the conversation ID and canonical Lab root as arguments. The command
timeout is two seconds. Keep those local settings out of Git. Changes to
Lab code do not update the installed copy. For rollback, set only this
entry's `enabled` field to `false` at a safe checkpoint.

Run `python3 -B -m unittest _refactor.test_antigravity_board_read` from
the Lab root. A replay checks the filter's returned text. Confirm live
delivery separately on the next natural read, without resuming the agent
or prompting a rerun. A session with no matching reads provides no
delivery evidence.

## Other client options

CatOS listed the handoff directory by modification time and used
`read_file` on individual cards. A descriptive filename fits that first
step. An author glob or an isolated file read can skip every companion.
The portable plugin option below remains untested.

| Client | Available path | What remains to check |
| --- | --- | --- |
| Antigravity | A [portable plugin](https://antigravity.google/docs/build-plugins/) can append `additional_context` after successful textual results via `PostToolUse`. | The installed app package is 2.43.1 and the separate CLI is 1.6.4. Portable hooks receive all tools, which adds overhead compared with the native matcher's direct reads. |
| Codex | [PostToolUse](https://developers.openai.com/codex/hooks/#posttooluse) accepts `additionalContext`. Shell commands and unified exec match `Bash`. Local standalone version 0.178.0 was present. | Check desktop and nested code-mode calls, including a command that finishes on a later poll. A shell command can read several cards or print filenames alone. |
| OpenCode | The local 1.19.4 plugin declarations expose `tool.execute.after` with a mutable output object. The [V2 migration table](https://opencode.ai/docs/build/plugins/migrate-v1) maps it to `ctx.tool.hook("execute.after", ...)`. | Confirm which runtime loads the plugin and whether read and shell calls both fire. Changing output can contaminate exact reads. Prefer separate context if available. |
| Gemini CLI | [AfterTool](https://geminicli.com/docs/hooks/reference/#aftertool) supports `hookSpecificOutput.additionalContext` alongside the tool result. | No `gemini` executable was on this session's PATH. Confirm the Lab launcher, installed version and tool names before testing. |

## What a later pilot should establish

Use synthetic cards. Check a direct open, a partial read, a shell read and
a short directory listing. A corrected card should yield one short pointer
to the reviewed notice. An unrelated file, a missing source, an uncommitted
change and a filename-only mention should yield no claim about the evidence.
Keep the original output byte-identical, including data consumed by scripts.
Never inject arbitrary card prose into higher-priority instructions.

Check that missing metadata and hook failures leave the read usable. Measure
added latency and repeated text before extending coverage. Seeing a pointer
in a tool result does not establish that an agent acted on it.
