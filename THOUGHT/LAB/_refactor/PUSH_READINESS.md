# Lab push readiness

From the Lab, run `python3 -IBS _refactor/push_readiness.py --live` before
asking to push. This compares the local tracking ref with the remote main
tip using read-only Git access. A stale tracking ref requires a fresh
comparison after fetching. Nothing here fetches, stages, commits or pushes.

The local user timer checks every two minutes after completion. It uses
the last known origin/main, with no network access. Read the latest timestamp
and result with `journalctl --user -u ags-push-readiness.service -n 8`.
If a check failed or its range no longer matches, run the command above.
Staging blocks ordinary pushes. A verified snapshot can proceed while
another agent stages work. Leave their files and index untouched.

## Verified snapshots

Use this only for one existing origin/main fast-forward. Record the full
40-character base and approved tip as literal values in BASE and TIP.
To review the exact range from the Lab without sending anything, run

```sh
python3 -IBS _refactor/push_readiness.py --live --snapshot "$BASE..$TIP"
```

If the range contains main changes and needs a receipt, run the full
gate on the same base and tip. Use an explicitly approved, new
`verify` directory directly inside an allocated disk-backed Scratch
payload. Set PAYLOAD to that allocation. Run from the Lab on Linux
with Bubblewrap, the repository virtual environment and network access
for the remote checks.

```sh
../../.venv-linux/bin/python -B ../../CAPABILITY/TOOLS/utilities/ci_local_gate.py \
    --full --snapshot "$BASE..$TIP" --snapshot-dir "$PAYLOAD/verify"
```

The verification directory has private Git metadata and reads the source
object store. It is never registered as a worktree. The inner gate runs
the target revision's own tests with a private home and read-only access
to the live checkout. The wrapper checks all tracked files before and
after the run, compares the suite plan and verifies the remote base again.
An incompatible older gate, a changed base or a failed check blocks publication.

The hook and checker look for the exact pair in
`LAW/CONTRACTS/_runs/snapshots/BASE..TIP.json` before falling back to the
ordinary receipt. The snapshot gate leaves the ordinary receipt intact.
The private copy remains disposable under the managed Scratch rules.
Use a new approved location for each independent run.

After explicit push approval for that exact tip, the one-invocation form is

```sh
AGS_VERIFIED_SNAPSHOT="$BASE..$TIP" git -c push.followTags=false push --no-recurse-submodules origin "$TIP:refs/heads/main"
```

Never export the variable for later commands. The hook compares both IDs
to Git's actual update, requires consistent origin URLs and a commit on
local main, and reruns the normal scope router. A newer descendant on
local main stays local. If origin advances, review the new range first.

Pure Lab ranges get fresh Python and JSON checks against the pinned tree.
Ranges containing main changes need an existing valid receipt for the
same base and tip. The hook never runs the main gate on a busy checkout
in snapshot mode. Boundary maintenance, tags, deletions, new branches and
multi-ref updates use the ordinary route. No snapshot command stages,
unstages or stashes files.

The advisory checks the outgoing ancestry, linear history, scope of each
commit, Lab blobs over 100 MiB and the Lab Python and JSON checks. An
intermediate commit can raise a warning even if later repaired. Main or
boundary work still needs its full governance route. The normal hooks
remain authoritative and independently check the actual push. A passing
report is neither a receipt nor permission to publish.

To install or renew after reviewing committed changes, run
`python3 -IBS _refactor/install_push_readiness.py --install`. The service
checks local SHA-256 pins before loading the worker. Renew only after
reviewing changes to its inputs. Stop automatic checks with
`systemctl --user disable --now ags-push-readiness.timer`.

## Reusing verification

The advisory stores successful Lab commit IDs and fingerprints in
`~/.local/state/ags-push-readiness/verified.sqlite`. New commits and rewritten
IDs get fresh checks. Worker, installer, hook, classifier, Lab checker,
Python or Git version changes invalidate prior entries. Main, boundary,
empty and rejected commits get no cache entries. The outgoing range, branch,
hooks, current index and optional live remote are checked every run.

Use `python3 -IBS _refactor/push_readiness.py --live --fresh` for an independent
pass without reading or writing this cache. The push hook never uses the
advisory cache. A cached pass cannot override its staging check.
