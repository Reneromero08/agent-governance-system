# Two layouts meet both deadlines at 64 sites

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B joint.py --verify && python3 -B joint_bound.py && python3 -B joint_audit.py
Research-Gate: diagnostic trial 023 · joint limits met · stop local speed tuning

[Explore the moving sites](joint.html) · [All costs and peaks](JOINT_TABLES.md) · [Frozen protocol](JOINT_PLAN.md) · [Earlier gap](DUAL.md)

**The 10,000 / 5,000 region is reachable.** Two layouts kept the entire
field immediately readable throughout seven stages of nonlinear evolution.
Neither borrowed a bit. Both passed every instruction deadline, including
streams where the observer never asked a question. The strongest direct
baseline also uses vector arithmetic.

| 64 sites | Peak interval instructions | Peak reply instructions | Total ticks per stream | Total with inverse |
|---|---:|---:|---:|---:|
| Fixed vector order | 8,609 | 4,092 | 127,026 | 146,716 |
| Rotating vector order | 8,210 | 4,230 | 129,623 | 151,236 |
| Prior single-site origin | 37,135 | 4,260 | 124,924 | 143,409 |
| Prior stage-local phase | 9,741 | 10,920 | 117,646 | 131,105 |

**Use fixed order for these limits.** It gives more room on replies,
has simpler addressing and had the lower median total. Rotation saved
399 instructions on the longest interval at the cost of 138 on the
longest reply. Neither dominated in elapsed time. For example, with an
8,500-instruction interval and the same 5,000-instruction reply, only
rotation would have qualified among these thirteen methods.

## What changed

The [previous comparison](DUAL.md) showed the cost of carrying every
score and the cost of reconstructing one after a surprise. Here we
carry every score but change how many updates fit in one instruction.

Each site has two signed costs differing by at most two. Store a shared
64-bit base and one 16-bit word per site. If m is the smaller residual
in half units, the word is 4m plus a flag. Flag 0 means a tie, 1 means
the first polarity wins and 2 means the second wins. At stage boundaries
both layouts use the prior single-site lower bound to keep the words
small. The [previous range argument](DUAL.md#does-one-site-suffice-to-choose-an-origin)
bounds the half-unit residual by 4,160, safely below 16,384.

To combine two words x and y in the same lane, compute

    q = x + y - (x & y & 3)
    left = q + ((q & 3) == 3)

This adds the two minima and takes the union of the two flags. If the
preferences disagree, the flag pair is 3. Adding one raises the minimum
and leaves a tie. For the other output first exchange the two nonzero
flags of y. The [lane generator](joint_lanes.py) checks all nine flag
pairs against the original capped sums. SSE2 does eight of these word
updates in parallel. The exact scalar reference still scores every site.

Each vector holds eight sites. In fixed order the first three layers
combine matching lanes of different vectors. In the last three layers,
partners lie in the same vector, so the method must group and restore
them. Rotation interleaves each pair of output vectors, moving the next
pairing axis into position. The site address bits in order of decreasing
significance follow this cycle.

| Before layer | Vector index bits | Lane index bits | Site bit to mix |
|---:|---|---|---:|
| 1 | 2 1 0 | 3 4 5 | 0 |
| 2 | 2 1 3 | 4 5 0 | 1 |
| 3 | 2 4 3 | 5 0 1 | 2 |
| 4 | 5 4 3 | 0 1 2 | 3 |
| 5 | 5 4 0 | 1 2 3 | 4 |
| 6 | 5 1 0 | 2 3 4 | 5 |

After layer six the first order returns. At any intermediate moment a
768-byte read-only map gives the current location of a requested score.
The fixed reader indexes the words directly. In the matched test the
paired median rotating clock cost was 9.3% lower and service cost was
9.7% higher. The two methods share the packing and vector width.
The experiment isolates the effect of rotation between these two.
It does not isolate vector width from packing in the older scalar code.

## Two checks on the deadlines

The [guest](joint.c) measures cumulative solver advance work from
setup completion to the first question, between replies and through
terminal finish. A reply spans the handler from entry through publication
and return. No per-layer reset during silence. A single violation in
any law or changed suffix disqualifies a method. The six ordinary vector
boots measure elapsed time and the six matched counted boots meter
guest instructions. Twelve additional boots reran the eleven prior
methods on the same inputs and questions.

The [independent path check](joint_bound.py) follows the ordinary
[disassembly](joint_paths.json), identical for these handlers across
the six vector executables. The interval with the most possible work
can contain the entire stream. A question only partitions that work.
Allow the longer origin adjustment at the start of every stage, even
the first. Include three instructions for tick zero and one for finish.

| Layout | Six layer bounds in order | Whole stream upper bound | Point | Full minimum | Full sum |
|---|---|---:|---:|---:|---:|
| Fixed | 239, 181, 181, 226, 208, 202 | 8,663 | 65 | 4,092 | 2,830 |
| Rotating | 245, 187, 187, 187, 187, 187 | 8,264 | 78 | 4,230 | 2,968 |

Each whole-stream bound is four plus seven times its row sum. Skipping
one adjustment saves 54 instructions. Each reader visits eight masks
and clears one set bit per loop, at most 16 per mask. The path check
enumerates the cost for all column populations and reproduces every
measured reply peak from the request stream. These bounds are for the
captured instructions, fixed horizon and interface. They do not imply a
wall-clock guarantee. A vector instruction counts once even though its
execution can take multiple host operations.

## Paid cost and decision

- [Plan](../../../../_research/gates/observer-minimum/023.plan.json)
  frozen at e5bb14dc1. Six seeds 24541–24546, reduced-priority headless
  QEMU 10.2.1 and GCC 15.2.0. All 24 boots passed. Launch through exit
  totaled 47.847 host seconds including both builds of both families.
  The [runner](joint_guest.py) alternates vector and scalar guest order
  and the two vector policies share each vector boot. Scalar guests
  also retained the earlier 32-site checks outside this comparison.
- Per 64-site method and build, 3,360 primary streams, 45 empty streams,
  41,426 questions and 70,209 control questions. Exactly 40,273 primary
  answers after tick zero changed under the stale-layer intervention.
  All passed against wide references and independent stream signatures.
  Both vectors passed full score checks on every tick, common-prefix
  checks with changed futures and inverted guards, final scores and
  recovery of the source without rereading it. No output was dropped.
- Full totals include enabling SSE2 on the guest for each vector stream,
  clearing, setup, conversions, advance, silent polling, delivery,
  readout, publication, output checks, finish and an integrity scan of
  input, answer, stack guards and 4,096 tape bytes. Inverse recovery
  appears separately and added. Setup, delivery and validation count
  in the total only. Build, boot, oracle, diagnostic inspections,
  instrumentation, controls and logging are outside the solver totals.
- **Zero dirty bits.** Peak vector kernel allocation is 252 of 256 clean
  bytes. The field uses 136 bytes, four vector registers 64, general
  registers 32, stack switch 16 and return address 4. The vector routine
  makes no calls and clears its registers before returning. Other phases
  reuse the allowance. Both vector images occupy 45,056 read-only bytes.
  Scalar images use 57,344 ordinary and 61,440 counted, all within 61,568.
  The guest writable segments are 67,440 and 67,472 bytes respectively
  for ordinary and counted runs, including oracle, logging and the shared
  dispatch stack. As in 022, dispatcher time counts and it retains no
  solver data across ticks. The clean cap applies to the kernel.
- Reported totals are medians of boot means on four equally weighted
  hidden laws, 448 primary streams per boot. The stress law is separate
  in the ledger and always included in qualification. The paired median
  rotating/fixed total ratio was 0.994, ranging from 0.928 to 1.062.
  The method running first in the first job of the boot paid more on the
  mix in all six comparisons. Cold execution and run order matter.
  Including inverse gave a paired median ratio of 1.004. The 5% speed
  criterion failed. The [gate](../../../../_research/gates/observer-minimum/023.result.json)
  stops local tuning. Both absolute instruction limits passed.
- [Verification](joint.py) checks the [raw records](joint_boots.json),
  [metrics](joint_costs.json) and [gate evidence](joint_pairs.json).
  The [second audit](joint_audit.py) reads the serial totals independently,
  checks eligibility and compares the permutation to the address-bit cycle.
