# Running the AGS graph

[Graph guide](GRAPH.md) · Check `ags-graph status` first. The [query guide](GRAPH_USAGE.md) covers vault searches and the Lab Results page.

## Local live installation

The user service `ags-graph.service` polls for changes about every 20 seconds
while the user manager runs and the drive is mounted. It resumes after login.
The graph covers tracked files and Git-visible drafts across the checkout.
It skips ignored output, symlinks, submodule contents and the protected root
instruction file. Gitlinks are recorded separately. It fingerprints regular
files, updates changed files and dependents, and reconciles the whole graph
every six hours if needed. Newly added Python modules also trigger checks of
unchanged files with matching qualified imports. The usual resolver verifies
those candidates. Other new cross-folder references can wait for full
reconciliation. A failed scan keeps the last published
snapshot. A changed file may be temporarily unavailable for queries.

After the first successful poll and each subsequent publication, the watcher
computes the workers' own input keys from the committed SQLite snapshot.
A changed key wakes the corresponding idle systemd service without waiting
for the next timer. This is a publication event, so detection still takes
one inventory scan. A busy worker leaves at most one pending key. At the
next successful poll after completion, the watcher checks the publication
again. The worker always reads its own snapshot under its usual lock.
Head-only changes and calls overlay updates with identical keys do not
trigger more builds. Idle polls with no pending keys skip dispatch entirely.

Worker retries, memory deferrals and failed services remain on their own
timers. Stopping a worker timer also disables its event starts. Dispatch
errors do not roll back the file graph. Check `journalctl --user -u
ags-graph.service` for `Graph event` and `Index timers taking over`.
One-shot scans never launch workers.

As a fallback, the `ags-graph-index@semantic.timer` and `@docs.timer` units check every two
minutes after completion. `@calls.timer` checks every ten minutes. Unchanged
generations skip the expensive step. Semble searches supported code and
text types. XERJ searches Markdown titles and the first 3,000 bytes per
document, embedding up to 512 characters. Restricted callers fall back to
SQLite text search. Codebase Memory contributes symbol calls and verified
file links. Its freshness key follows source hashes,
ignore rules and mounted Gitlink paths. A commit alone, a Markdown edit or a
new JSON result does not trigger a calls rebuild. The full graph, Semble and
XERJ keep their own inputs.

Semble rechecks its supported paths and hashes after publication or a
deferral. Its temporary timer wakes the guarded worker after 20 seconds,
then 40 and 80 seconds if changes continue. A matching key ends the burst
without loading the model. The regular two-minute timer remains active.
Semble and Codebase Memory use separate locks, timers and retry counts.

XERJ status and refresh use the same sorted Markdown paths and full file
hashes, excluding the protected root AGENTS.md. A move, deletion or change
beyond the indexed excerpt still invalidates the key. Code-only edits skip
manifest reconciliation and the native worker.

Before writing to XERJ, the worker checks each pending Markdown hash.
If a file changes or disappears, it discards the entire prepared batch
and rereads the graph. It retries immediately if the snapshot caught up,
otherwise it checks the affected path every five seconds for up to 100 seconds. A second
conflict leaves both indexes intact and reports a delay until the next
timer. Permission errors and unsafe paths still fail the scan.

XERJ sync removes obsolete path IDs, including the old side of a rename.
It verifies bulk acknowledgments, the native document count and the local
manifest before publishing a generation. Interrupted writes leave pending
IDs for reconciliation on retry. Search still checks each result against
the current file hash because the checkout can change between refreshes.

XERJ probes readiness immediately and then every 100 ms. After 15 seconds
the background worker grants another 15 seconds if the server read more
data, waited at least one second for CPU, or is blocked in the kernel.
It stops extending at 60 seconds. Interactive searches keep a 15-second
startup budget and can fall back to local text search.

Only a background readiness timeout requests extra checks at 20, 40 and
80 seconds. Each check reopens the current snapshot and reconciles pending
IDs. A process exit, rejected batch or count mismatch still fails the run.
Inspect `journalctl --user -u ags-graph-index@docs.service` for elapsed
time, probe errors, activity samples and up to 2 KiB of startup output.
The worker captures that diagnostic before sending any document rows.

Before launching an optional index worker, AGS compares available memory with
the last peak of that worker's own service, including sandbox processes.
Outside a dedicated service it falls back to child peak RSS. Metadata-only
updates retain the previous measurement. AGS also checks Linux memory pressure
before and after scanning the inputs. A new full memory stall counts when the
10-second average is positive and at least the 60-second average. Either
insufficient headroom or active stalls defer the build to the next timer.
`ags-graph status` shows the reason. The published index stays in place and
queries still check hashes. Missing measurements are skipped.

CPU use alone never defers a build. The watcher, searches and running jobs
continue normally. This admission check cannot predict a sudden allocation
after a worker starts.

The native calls indexer uses six workers in fast mode. On the 12-core
Ryzen 9 5900X, a December 16, 2026 comparison with Codebase Memory 0.13.0
took 110.5 seconds with six workers and 143.8 seconds with three. Sampled
worker CPU time rose from 206 to 218 seconds. Peak worker RSS stayed near
2.1 GiB. These are single runs under varying background load.

Both disposable indexes excluded one actively edited script
(`i6_gluing_strike.py`) to keep inputs stable. Production includes it.
All 9,727 manifest entries, 180,928 stored nodes and 1,080,004 stored
edges matched, including properties, coverage and unresolved candidates.
When retuning, compare by qualified name and relationship endpoints across
the same inputs. Database row IDs can depend on parallel insertion order.

Only the native calls worker overlays its read-only view of the root
`.gitignore` with additional exclusions for `.md`, `.json` and `.jsonl`.
This avoids interpreting result keys as calls. Native symbol counts and
native document references can decrease. Use the AGS file graph for report
links, evidence, configuration files, mechanisms and replay hashes. The
checkout and its Git rules stay unchanged.

Across the whole Lab, including new lanes and shared libraries, the worker fixes the
list of Python, Lean, C, headers, generated includes, linker scripts, assembly, C++, Rust and shell source
names at the start of a scan. This also covers additions in new experiment
directories. New programs enter the next calls pass because their paths
change the generation key. They remain visible to the file graph throughout.
The private name rules precede the checkout rules. Pattern-sensitive
names disable the name filter for that pass.

On December 20, a native 0.13.0 check added C, include, assembly and Python
files after discovery in an isolated 241-file fixture. Without the new lane
rules the first publication aborted. With the rules it published the 241
starting files, then all 245 on the next pass. The final source hashes,
8,918 nodes and 11,794 edges matched a clean build including properties
and qualified endpoints. The two passes took 3.23 seconds combined versus
4.77 seconds for the aborted pass plus retry. This measures one concurrent
addition scenario. It does not establish a general throughput improvement.

The native worker normally has 900 seconds per attempt. On timeout it
can keep the same process running once for the measured increase in its
own cgroup's full I/O stall time, up to 900 extra seconds. This covers
storage contention such as the December 21 SSD trim. The two attempts
share 1,900 seconds including the snapshot waits. A retry needs room for
a full attempt. Missing counters grant no extension. The timer, six
workers and validation rules stay unchanged.

For the same source families, the calls worker reads timestamps and hashes
in one graph transaction. Files modified or metadata-changed within one
normal attempt (900 seconds) receive a read-only bind mount in the worker
only. The source bytes must match the graph SHA-256 before launch. The calls
lock protects reusable private disk slots under `state/cache/calls`. Slots
are emptied on exit. No Git checkout, branch or index is created.

The calls worker also protects previously indexed Lab sources whose
current hash differs from the last native manifest. This covers experiments
edited in bursts more than 900 seconds apart. It adds no checkout walk.
After publication the manifest comparison drops matching files from this
set. Ordinary recent-file protection still applies.

Semble uses that same time window across the Lab for extensions from its
last successful build, including Markdown. Before loading previous vectors
and models it captures recent files in memory after checking the path,
size and SHA-256. The cache holds up to 16 times Semble's file size limit.
Overflow and cold inputs follow the normal checked read path. The first
build discovers extensions through that path too. Renames after capture
retain the starting path, text and chunk order until the next generation.
An input that already moved before capture still triggers a retry.

On a deferred refresh, the worker also considers sources added since the
last publication, up to the two-pass window including I/O credit and retry
waits. These additions have no previous hash to flag them once they age
out of the ordinary window. The native overlay includes Lab web sources,
configuration files and local ignore files. Ignore files are never added to
the generated patterns. Semble gives the conflicting path first chance
at its existing cache budget if still eligible. The service journal records
the source of a capture conflict or a native rejection with its key and
overlay counts. A rejected pass never advances freshness.

Only the starting generation is credited for that pass. If the watcher
has already seen a change to the symbol inputs, the worker spends its second
attempt catching up immediately, subject to pressure and deadline checks.
Cold paths, renames, removals
and changes to discovery inputs can still cause a native abort. Native
validation and the two-endpoint hash check on imported edges remain in force.

On December 21, 2026, Codebase Memory 0.13.0 indexed a synthetic Python
provider and 240 consumers with 32 functions each. A Linux close-after-read
notification triggered an in-place change to the provider's function and
call graph. With 18 recent sources, three alternating comparisons produced
three baseline aborts and three successful protected publications. Median
native time for both passes excluding the retry wait was 2.92 s baseline
and 3.51 s protected. Median unchanged runs were 0.965 s and 0.985 s.
In a separate end-to-end run with the watcher updated at edit time, the
original refresh loop took 28.00 s including its stability wait and the
protected loop took 3.81 s. Final hashes for 241 sources and four native
inputs, 8,183 nodes and 18,979 edges matched fresh builds. Comparisons
included properties and resolved endpoints, independent of row IDs.
These timings describe this fixture, not whole-repository throughput.

After a native abort, the worker checks for two matching source snapshots
25 seconds apart, for up to 100 seconds. If a recently edited file moves
before indexing, it waits for that specific path to change in the graph.
Both cases allow one retry with fresh inputs. Only a successful
publication advances the calls generation. Results still require matching
source hashes. Absence of an edge cannot prove a file is unused.

After a publication or deferral, a temporary user timer asks the same
guarded service to check again after one watcher poll (20 seconds). If the
source key matches, the worker exits without native indexing. Continued
changes or memory pressure extend the next waits to 40, 80 and 160 seconds.
After four extra checks, or if scheduling fails, the regular ten-minute
timer remains the fallback. Check `systemctl --user list-timers 'ags-graph*'`
and the journal for `ags-graph-index@calls.service` to distinguish a
scheduled check from a published index.

Private engine data and models live in `~/.local/share/ags-graph` on disk
outside Git. Codebase Memory and XERJ run in private network namespaces.
Semble loads local models offline. The prepared dependencies on this host
are Codebase Memory 0.13.0, Semble 0.9.0 with Blink and Shimmer, XERJ
1.0.0-rc.106 with MiniLM, Bubblewrap, system Python and uv Python 3.12.
The installer configures existing engines and performs no downloads.

Worker files are hash-pinned at service start. The background reader loads
the HOLO evidence parser. Interactive queries load the message board separately.
After any worker edit, check `ags-graph status` before handoff. It compares
installed worker pins with the current source and reports failed services
and inactive timers separately from index freshness. An idle one-shot
service is normal. A matching index can still have a stopped scheduler.
Never automatically approve changed worker code. After reviewing the diff, run `/usr/bin/python3 -IB _refactor/install_graph.py --renew`
from the Lab to refresh the pins. After renewal, let the calls timer run or
start it with `systemctl --user start ags-graph-index@calls.service`. The first
filtered run can take as long as a full index and uses Codebase Memory's
existing publication path. Inspect health with `ags-graph status`,
`systemctl --user list-timers 'ags-graph*'` and
`journalctl --user -u 'ags-graph*' -n 20`. To pause without removing data,
stop the three timers and the file watcher with
`systemctl --user stop 'ags-graph-index@*.timer' ags-graph.service`.

## Incremental checks against fresh indexes

From the Lab, set `TMPDIR` to a fresh managed disk Scratch payload. Run
the following twice for six pairs per engine. Each invocation alternates
update-first, fresh-first, update-first. The inputs are synthetic and
each pair has private stores. No live indexes are written.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ionice -c3 nice -n 12 \
  ~/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12 -IB \
  _refactor/benchmark_index_updates.py calls semantic docs
```

December 21, 2026, median elapsed seconds including process startup,
excluding seed builds and comparisons. Each pair edits, adds, renames
and retires one file each. All 18 comparisons passed.

| Worker | Inputs | Update | Fresh | Comparison |
| --- | ---: | ---: | ---: | --- |
| Codebase Memory | 200 Python | 1.36 | 1.24 | SQLite integrity, file hashes, nodes and resolved edges including multiplicities |
| Semble | 200 Python | 1.89 | 2.04 | Manifest paths, chunk text and locations, dense vectors within 1e-5 absolute and relative tolerance |
| XERJ | 20 Markdown | 4.57 | 6.53 | Counts and every path/hash returned by a shared query |

Calls uses the production fast CLI with an existing database. The CLI
decides what it can reuse. XERJ receives three upserts and two removals.
The comparisons do not establish equal ranking on arbitrary queries.
Concurrent load varied significantly, including one 14.60 s XERJ update.
These small fixtures measure correctness and startup costs. They cannot
predict whole-repository throughput. Keep the existing indexing algorithms.
Event dispatch saves the wait until a timer, not native processing time.

### Native calls database, December 21, 2026

The live watcher requests SQLite memory mapping only on its read-only
connection to the published calls database. The window follows the file
size. Pages load on demand. The database is published by replacement.
Do not truncate it in place. SQLite can limit or decline the mapping.
The join, source-hash checks, ambiguity rules and write path are unchanged.

Two six-read sequences on one 744 MiB publication started with opposite
settings. All 248,412 joined rows matched in order, including properties
selected by the query. Excluding the first read of each sequence, median
query time fell from 0.980 s to 0.720 s. The process read-call counter
rose by 50,976 versus 4 per query. Mapped page faults still incur I/O.
The first reads were 2.643 s ordinary and 18.057 s mapped in different
load conditions. These are not controlled cold-cache comparisons or
end-to-end refresh times.

**Keep the native writer default.** In Codebase Memory 0.13.0 an existing
database permits an unchanged-input shortcut or a dependency repair.
The planner can also decline repair and rebuild after checking the old
database. A warm invocation alone says nothing about which route ran.
See [the native routing code](https://github.com/DeusData/codebase-memory-mcp/blob/v0.13.0/src/pipeline/pipeline_incremental.c#L4733-L4795).

To repeat the writer comparison, use the command above with `large-calls`
as its only benchmark argument. Only this synthetic trial changes
`CBM_SQLITE_MMAP_SIZE`. Three rounds rotate worker order across two
seeded databases and independent fresh builds. Each edits a Python function
body in a 4,600-file fixture. Times in seconds exclude fixture preparation
and verification.

| Run | Native default | Larger writer mapping | Fresh |
| --- | ---: | ---: | ---: |
| Instrumented 1 | 7.004 | 5.730 | 5.484 |
| Instrumented 2 | 9.221 | 34.773 | 15.990 |
| Instrumented 3 | 6.482 | 24.940 | 7.974 |
| Replay 1 | 18.233 | 12.735 | 5.793 |
| Replay 2 | 6.981 | 7.240 | 6.667 |
| Replay 3 | 5.977 | 6.489 | 6.782 |

Both warm variants matched each fresh build on SQLite integrity, hashes,
55,215 nodes and 161,001 edges. Replay also compared coverage, unresolved
candidates, document links and language surfaces. The larger mapping cut
sampled worker read-call traffic but lost four of six timing comparisons
under variable disk load. It stays out of the production writer.

## Heavy Lab jobs

On this Ubuntu host, give a long compute job its own transient scope so it
doesn't share the desktop agent's process group. For example, from the Lab
with the project environment and managed disk scratch already set up, run

```bash
systemd-run --user --scope --quiet --collect --slice=background.slice -- \
  python3 -B -m pytest -p no:cacheprovider -q _refactor/test_live_graph.py
```

Replace the command after `--` with the job. This preserves the working
directory, environment and exit status. The host's background slice can use
idle cores and yields CPU share to apps under contention. It has no CPU or
memory ceiling here. Check the scope in `/proc/self/cgroup` from the child.
Linux can select the job separately under memory pressure. Other processes
can still be affected. Already running agents stay in their original groups.

## Manual snapshots

**Looking for an idea from another project?** Start with
[cross-project discovery](CONNECTIONS.md). Run
`python3 -B _refactor/repo_graph.py discover "$GRAPH" CAT_CAS/active/birth_of_a_compass/fault_depth`
for up to three leads. Set `AGS_DISCOVERY_GRAPH="$GRAPH"` on a single-file
impact command to surface one lead alongside its dependencies.

Run from `THOUGHT/LAB`. The first command works directly on the checkout.

```sh
python3 -B _refactor/impact.py CAT_CAS/4_holographic/33_mera_compression/13_patch_model.py
python3 -B _refactor/repo_graph.py build "$GRAPH" --cbm "$CBM"
python3 -B _refactor/repo_graph.py check "$GRAPH"
python3 -B _refactor/benchmark_graph.py "$GRAPH"
python3 -B _refactor/repo_graph.py trace "$GRAPH" THOUGHT/LAB/_lib/formula.py --kind imports --depth 2 \
  --to THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/test_knowability.py
```

Use a fresh filename in managed disk-backed Scratch for `GRAPH`. The optional
`CBM` input is a local Codebase Memory SQLite database indexed at the Git root.
The benchmark needs that database's relationships in the graph and the history
of `8109a042`. Running without `--cbm` still builds the file and evidence links.
Manual builds are independent of the user service. Keep both databases out of Git.

## Separate private backup

The Shizzle save watcher uses the full vault, including chats, archives and
attachments. Its [file selection](shizzle_source.py) skips protected material,
symlinks, Git internals, workspace state and common temporary files. Inspect
the user service `cat-cas-vault-backup.service` and its journal for the latest
verification, retries and held files. Its name predates the expanded scope.
The service requires the Lab drive at startup and pins both backup scripts by
SHA-256. Review and renew those pins after editing the scripts.

The [backup client](vault_backup.py) verifies the private repository ID and
Git blob hashes. It stores file contents as regular files. Local deletions
and renames keep the old paths on GitHub. A separate remote edit pauses
updates. Restore selected files from a verified snapshot and recheck permissions
before enabling any hooks. The local vault's Git history stays local.
