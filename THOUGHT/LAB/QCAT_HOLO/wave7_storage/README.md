# Which evidence should survive a storage failure?

Research-Gate: diagnostic negative result for qch-storage/001. STOP_LOCAL_TUNING.

**Keep a record of which pieces of evidence get checked together.** In this
test, that information let ordinary replication keep more questions answerable
after severe damage than spreading the copies evenly. The spectral compiler
added no reliable benefit over direct use of those relationships. Keep
conventional erasure coding when any two resident losses must be harmless.

[Persistent goal](GOAL.md) · [Protocol](PLAN.md) · [Registration](../../_research/gates/qch-storage/001.plan.json)
· [Gate decision](../../_research/gates/qch-storage/001.result.json) · [Counts and costs](comparison.json)

## What the user could still do

Each question needed **three exact original records**. A successful reply
contained the answer and every requested byte, deduplicated within its batch.
The grader checked the source bytes, each decision, all other recovered
records and every abstention. All ten policies answered all 96 intact jobs
on both workloads. Across 1,860 batches there were 106,661 complete replies,
71,899 abstentions and **zero incorrect certificates**. These are repeated
observations of 192 distinct jobs across policies and masks.

| Workload and missing residents | Spectral compiler | Best conventional policy | Difference in points | Wins / losses / ties |
|---|---:|---:|---:|---:|
| Compass edits, any three | 4,245 / 5,376 (78.96%) | Direct grouping 78.96% | 0.00 | 0 / 0 / 5,376 |
| Compass edits, four adjacent | 484 / 768 (63.02%) | Frequency per byte 66.80% | −3.78 | 109 / 138 / 521 |
| Board chains, any three | 3,810 / 5,376 (70.87%) | Direct grouping 74.81% | −3.94 | 691 / 903 / 3,782 |
| Board chains, four adjacent | 506 / 768 (65.89%) | Direct grouping 73.05% | −7.16 | 90 / 145 / 533 |

Even using **just direct grouping** for every panel ties both Compass
panels and wins both board panels. The result survives removing hindsight
from comparator selection. The registered threshold was +5 points in every
panel. The shuffled Compass burst control also missed its two-point
requirement, with a separation of only 14 / 768 (1.82 points).

With **any two** files missing, systematic Reed–Solomon (8,6) returned
2,688 / 2,688 jobs in each domain. The compiler missed 354 Compass and
460 board jobs. A strategy that helps beyond the parity limit can give up
an absolute guarantee inside it. None of these data justify replacing the
Lab's storage or reducing protection on a single original.

## Why the spectral step failed

The [Lab graph](../../_refactor/CONNECTIONS.md#L162) points to a prior
case where 96.05% retained energy coexisted with 1,956 changed answers.
The [Compass buffer witness](../../_refactor/handoffs/COMPASS-20261226064834.md)
also motivated scoring decisions directly. We used the [pinned history
reader](../../_lib/verification/holo_history.py) recommended on the
[board](../../_refactor/handoffs/GRAPH-20261226065330.md).

The input was a trace of ordinary one-hop checks. Rows of X are checks and
columns are evidence records. The compiler receives keys and bytes, no
importance labels. The direct control uses XᵀX. Its diagonal counts requests
and its off-diagonal counts co-access. The proposed compiler estimates
an effective dimension from the singular values, then rebuilds XᵀX from
just the retained modes. The projected diagonal prices extra replicas.
The projected off-diagonal helps place related records together so more
complete bundles survive the same failures. Both methods use identical
capacity and placement rules. No original record is approximated.

On Compass, the check matrix consists of eight stars. Each edit connects
to its sender's initial frame. For a star with d leaves, XXᵀ is I plus the
all-ones matrix. Its eigenvalues are d+1 once and 1 repeated d−1 times.
The measured spectrum of XXᵀ was seven 20s, one 18 and 142 ones.
The participation rank was 300² / (7×20² + 18² + 142) ≈ 27.56. A cutoff
at 28 splits a 142-way tie. Preserving that eigenspace to avoid an arbitrary
basis choice retained all 150 modes. **All eight serialized streams matched**
direct grouping byte for byte. All eight initial frames acquired four copies.
The direct count already exposed exactly why they matter.

On the board, 64 modes retained 87.39% of squared singular-value mass.
The projection changed placements for 96 of 122 records, including changes
in copy count for 14. It lost 212 complete answers under three losses
and 55 under bursts relative to direct grouping. This joint intervention
cannot attribute those losses separately to placement and depth.

The [Lean proof](Depth.lean) establishes replica marginal values and a
price-based upper bound under independent half-loss and additive utility.
Each record earns weight times 16 times its probability of surviving.
The second, third and fourth copies contribute 4, 2 and 1 times weight.
For price p and extra budget B, any feasible selection has total incremental
value at most pB plus the sum of positive per-slot surpluses. This bound
does **not** prove optimal placement or predict the success of three-record
jobs with correlated erasures. Joint survival is precisely the distinction
the service measures. Lean 4.37.1 checked both theorems with only propext,
Classical.choice and Quot.sound.

## All policies and negative controls

Cells give exact percentages rounded to two decimals across every indicated
loss mask. A burst spans four consecutive residents on an eight-node ring.
White replaces the training matrix with independent Gaussian entries of
the same shape. Permuted shuffles its columns. Both preserve the records,
file sizes and late questions. White is flat in expectation only.

| Allocation | Edits, two | Edits, three | Edits, burst | Board, two | Board, three | Board, burst |
|---|---:|---:|---:|---:|---:|---:|
| Single copy | 42.49 | 24.74 | 12.24 | 42.11 | 24.37 | 13.67 |
| Balanced copies | 61.79 | 44.07 | 44.92 | 62.95 | 44.79 | 41.02 |
| Frequency per byte | 79.65 | 69.03 | 66.80 | 80.80 | 66.82 | 69.53 |
| Direct grouping | 86.83 | 78.96 | 63.02 | 85.27 | 74.81 | 73.05 |
| Grouped RS(3,2) | 73.10 | 37.69 | 14.58 | 74.14 | 42.21 | 18.75 |
| Systematic RS(8,6) | 100 | 25.67 | 16.15 | 100 | 25.86 | 15.76 |
| SVD-directed RS | 84.75 | 69.31 | 41.41 | 85.86 | 70.98 | 59.11 |
| Spectral replicas | 86.83 | 78.96 | 63.02 | 82.89 | 70.87 | 65.89 |
| Permuted | 73.92 | 62.78 | 61.20 | 58.59 | 41.24 | 29.95 |
| White | 75.04 | 64.77 | 58.85 | 70.09 | 52.18 | 43.75 |

The spectral advantage over flat streaming shrank under white noise in all
four scored panels. Frequency and grouping already exploit the structure.
RS(8,6) keeps intact systematic records available past its decoding limit.
The SVD-directed RS variant allocates parity with the same access spectrum
and losslessly codes the actual bytes. This study does not test lossy
tensor compression, KV caches, adapter co-tenancy or physical host outages.

## Full bill

[Cold workers and every batch](host.json) · [Layouts, stream digests and certificates](receipt.json)
· [Challenge seal](challenge.json) · [Filed rows](pairs.json)

| Domain | Original evidence bytes | Single-copy framed bytes | Eight native files | Allocated disk | Logical bytes read per policy |
|---|---:|---:|---:|---:|---:|
| Compass | 321,024 | 322,454 | 509,440 | 524,288 | 31,075,840 |
| Board | 679,528 | 294,593 | 476,672 | 491,520 | 29,076,992 |

Each policy also needs **256 trusted bytes** for eight roots. All actual
files include names, checksums, framing, local compression, alignment,
padding and HFS5 metadata. Budget per payload is 1.5 times the framed
total divided over eight nodes, rounded up per node to 4096. The physical
bill exceeds that nominal multiplier. Unused space is charged. Inputs are
read-only and remain separately available to the grader. No deployed
savings, network latency, cold device bandwidth or independent failure
domains are assumed. The host page cache was available.

| Service | Audit, s | Cold pack, s | Recovery, s | Total, s | CPU, s | Max 96-job batch, ms | Peak MiB | Evidence replies, bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Compass spectral | 0.736 | 0.494 | 1.676 | 2.905 | 2.742 | 19.11 | 86.0 | 15,891,888 |
| Compass grouped | 0.736 | 0.424 | 1.597 | 2.756 | 2.645 | 19.07 | 82.9 | 15,891,888 |
| Compass frequency | 0.736 | 0.477 | 1.580 | 2.793 | 2.677 | 20.16 | 82.9 | 14,186,452 |
| Board spectral | 0.484 | 1.309 | 0.968 | 2.761 | 1.679 | 7.23 | 142.8 | 40,852,417 |
| Board grouped | 0.484 | 0.466 | 0.975 | 1.925 | 1.737 | 7.22 | 118.2 | 41,712,573 |

Totals use unrounded observations. Each arm pays its complete source worker,
including input acquisition, checks and calibration. The pack worker includes
transport, encoding, placement, native commits, sync and readback. The service
pays setup and all 93 masks, 488 resident mounts, decoding, inventories,
decisions and actual response writes to a pipe. The external grader is
separate. The peak is the maximum process high-water mark across the three
charged workers. It can include inherited launcher memory. The host ledger
also records anonymous and file-backed resident pages at worker exit.
The recovery workers recorded zero device read bytes on this cached run.
Output volume depends on the number of completed jobs.

The ten policies, controls, external grading and orchestration used 38.56 s
overall on the first run with acquisition shared once per corpus. The driver
used 1.18 CPU s and its children 31.69 CPU s. Peak driver RSS was 143.1 MiB.
The spectral board pack spent 975 ms writing and syncing, versus 98 ms for
grouping, while their measured compiler stages took 12.45 and 12.71 ms.
Single timings cannot rank algorithms. The two native verification replays took 37.78 s and 50.25 s.

## Reproduce from the Lab root

The registration was frozen at 6b74c8597 before the gate cleared the run.
All 160 files were sealed before the random nonce selected 96 of 1,333
possible edit triples and 96 of 186 board chains. The challenge was
unknown to the pack workers. The tasks are new combinations of **known**
edges. They do not demonstrate discovery of unknown relationships.
The Reopen adapter checked 158 wires from an audited generation-219 HFS5
head and matching loan receipts. Counts compare the decoded signed 16-bit
entries. The largest observed guarded residual was below 0.000131, within
the 0.01 test. The numerical check does not enclose QR error rigorously.
Board memory uses 150 digest-verified links from revision afdc75692.

Run with Python 3.14.4 and NumPy 2.3.5 for the recorded environment.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -W error -m QCAT_HOLO.wave7_storage.checks
python3 -B -W error -m QCAT_HOLO.wave7_storage.audit
lean -DwarningAsError=true QCAT_HOLO/wave7_storage/Depth.lean
~~~

The [audit entry point](audit/__main__.py) checks the registered digest,
rebuilds the questions, recomputes every coverage bit, inventory and
returned evidence digest from source and verifies every gate row. The
original runner wrote raw rows at the registration path. Publication
preserved those bytes in pairs.json and placed the required pointer in
the register. The audit resolves this indirection for the sealed runner.
Use the audit entry point for all published replays.

For a full physical rebuild supply a fresh, empty, managed disk-backed
fixture directory to the same audit command with the option
**--replay DIRECTORY**. It checks the seal before using the existing
nonce. Native timestamps and mount roots change. Stable resident streams,
placements and replies must match exactly. The original roots were also
checked against all 160 first-run files. No challenge was redrawn.

The [compiler](storage.py) exposes compile_images(records, edges, method)
and recover(survivors). The [service](worker.py) accepts the questions
and trusted roots in a fresh process. The [grader](grader.py) independently
checks reachability, decodes edit coordinates and verifies dependency
links using the original sources. The [gate calculation](score.py) gives
each stratum the best complete ordinary policy. [P0](../p0/ACCOUNTING.md)
supplies the finite observation contract. It establishes whether all
witnesses are present. What to protect is learned only from prior checks.

Stop this spectral allocation approach here. The reusable result is the
evidence service and the direct grouping control. The original Compass
trials, message board sources and CatOS storage stay intact.
