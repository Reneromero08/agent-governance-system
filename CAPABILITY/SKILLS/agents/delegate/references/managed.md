# Managed requests

Run `python3 -B "$dispatch" managed` with one JSON object on stdin. Start in the assigned AGS directory. Each example represents a separate call. Replace the example values with reviewed inputs.

### Start read-only

```json
{"goal":"Find a shared path-resolution bug and propose a minimal fix.","read":["CAT_CAS/_lib/paths.py"],"commands":["ags-graph overview","ags-graph trace CAT_CAS/_lib/paths.py --limit 3"]}
```

The first call cannot grant edits. The dispatcher pins the lead and checks completed descendants. It uses Linux Bubblewrap with a read-only checkout, writable OpenCode runtime data and explicit per-file mounts. It needs the installed OpenCode Go CLI, its local session database and disk-backed Scratch (Codex-managed inside Codex turns, or a non-RAM disk-backed directory / default `LAW/CONTRACTS/_runs/_tmp/delegate` for Antigravity, Gemini CLI, and other coordinators). Treat allowed tests as code execution and inspect them first.

### Resume, implement or correct

Use only the latest `receipt`. The dispatcher verifies the original working directory, session, model, last input and goal. A receipt is a reference to evidence, never permission to expand scope. Do not resume the session manually.

```json
{"receipt":"LATEST_RECEIPT","instruction":"Add the failing case, reproduce it, fix the resolver and rerun the suite. Preserve live input precedence.","files":{"CAT_CAS/_lib/paths.py":"CURRENT_SHA256","_refactor/test_path_aliases.py":"CURRENT_SHA256"},"commands":["python3 -B -m unittest _refactor.test_path_aliases"],"review":"Confirmed the legacy path issue. Exclude the writer API."}
```

- Read the actual diff and compute the current SHA-256 of each approved file. Use canonical paths relative to the working directory. New edit grants require clean tracked regular files. Hidden paths, links, boundary files, new files and cross-scope edits are excluded. Request additional reads by exact file name. No edit permission carries over automatically.
- Supply literal commands only. Supported queries use `ags-graph` with status, overview, audit, map, trace, brief, discover, find or calls. Supported tests use `python3 -B -m unittest MODULE` or `python3 -B -m pytest -p no:cacheprovider PATH`. No command chaining. Check that the test actually ran the intended cases.
- A follow-up can omit `files` for test-only verification. The dispatcher records the last step's input size, helper IDs, corrections, test excerpts, file hashes and prior receipt. `passed` requires a successful execution of every listed test command after the last edit in this turn. Discovery alone cannot satisfy the commit gate.
- If interrupted, inspect the actual files and session before doing anything else. A failed verification, unexpected file change or missing receipt stops the workflow. Preserve uncertain Scratch and report the blocker. Never silently substitute a fresh lead.

### Commit after review and authorization

Use `python3 -B "$dispatch" commit` with the latest tested receipt, the reviewed final hashes of exactly the changed files and an approved subject. Omit untouched grants. The deterministic dispatcher handles Git locally. Flash can propose the subject. The model has no Git write tool.

```json
{"receipt":"LATEST_TESTED_RECEIPT","approved":{"CAT_CAS/_lib/paths.py":"FINAL_SHA256","_refactor/test_path_aliases.py":"FINAL_SHA256"},"message":"Recover legacy CAT_CAS inputs while preserving current paths"}
```

Follow main or Lab governance as applicable. One task covers one coherent commit. Review the exact changed set and ensure the index is empty. The dispatcher checks staged bytes and normal hooks, then verifies the resulting commit. If staging or a hook fails, inspect the index and report it. Never automatically reset or unstage someone else's work.
