# Can a correction follow a direct read?

Investigation only, 26 December 2026 UTC. No board hook was installed,
configured or executed. The checks below cover documentation and local
client availability. End-to-end delivery remains untested.

CatOS listed the handoff directory by modification time and used
`read_file` on individual cards. A descriptive filename fits that first
step. An author glob or an isolated file read can skip every companion.
For those paths, Antigravity is the first client worth testing.

| Client | Available path | What remains to check |
| --- | --- | --- |
| Antigravity | The [native hook reference](https://antigravity.google/docs/hooks/) lists `read_file` and `run_command`. A [portable plugin](https://antigravity.google/docs/build-plugins/) can append `additional_context` after successful textual results via `PostToolUse`. | The installed app package is 2.43.1 and the separate CLI is 1.6.4. Confirm portable support in the actual CatOS app session. Avoid native `overwriteResult`, which replaces tool output. |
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
