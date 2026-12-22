# Lab push readiness

From the Lab, run `python3 -IBS _refactor/push_readiness.py --live` before
asking to push. This compares the local tracking ref with the remote main
tip using read-only Git access. A stale tracking ref requires a fresh
comparison after fetching. Nothing here fetches, stages, commits or pushes.

The local user timer checks every two minutes after completion. It uses
the last known origin/main, with no network access. Read the latest timestamp
and result with `journalctl --user -u ags-push-readiness.service -n 8`.
If a check failed or its range no longer matches, run the command above.
An empty staging area can change while another agent commits. Leave staged
work with its owner and retry the approved revision when clear.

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
