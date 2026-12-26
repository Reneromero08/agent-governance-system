# Can a correction follow a direct read?

## Antigravity pilot · 26 December 2026 UTC

The [read filter](antigravity_board_read.py) targets the current CatOS
conversation and the two original cards in
[CAT_CHAT's correction](handoffs/CATCHAT-20261225090800.md). A successful
direct read gets one extra line outside the numbered source.

> [Board correction] Author is CAT_CHAT. See CATCHAT-20261225090800.md

Antigravity's [native PostToolUse event](https://antigravity.google/docs/hooks/)
has a tool matcher and one result replacement field. The pilot restricts
the matcher to `^read_file$` and returns the original result intact followed
by the note. It returns `{}` on other conversations, unrelated paths, failed
reads, mismatched versions and already annotated results. It checks the
selected original and correction against the reviewed Git blobs on disk
and in HEAD. Shell reads, directory listings and other clients are outside
this pilot. A separate fresh read can receive the line again. There are no
read receipts, session writes or queues.

### Pilot evidence

Replaying the recorded CatOS file paths and returned text through the
installed command covered 315 handoff reads. All four opens of the two
affected cards preserved the full result and added 70 UTF-8 bytes each.
The other 311 reads added zero bytes. Twelve controls covering a different
conversation, a read error and a result already carrying the note all
returned an empty object. Median command time was 15.8 ms and the 95th
percentile was 17.9 ms. These are local replay timings. They exclude app
dispatch and model processing. The replay reconstructed the hook envelope
from session records. Live delivery still needs a matching direct read.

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
