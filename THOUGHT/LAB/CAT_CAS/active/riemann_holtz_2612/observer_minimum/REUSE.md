# When does keeping every score pay for itself?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B reuse.py --verify && python3 -B reuse_audit.py && python3 -B reuse_chart.py
Research-Gate: diagnostic amortization curve and stopped packed-field trial 018

[Interactive chart](reuse.html) · [Every stopping time](REUSE_TABLES.md) · [Protocol](REUSE_PLAN.md) · [Previous single question](LATE.md) · [Decision](../../../../_research/gates/observer-minimum/018.result.json)

**The strongest direct algorithm kept the whole field.** It expanded
both signed scores into the order the observer uses. That extra work
paid for itself against partial caches at four questions on the pooled
median. It cleared the variation check in every workload from 28 through
64. Against the strongest direct baseline the original packed field
had no lasting break-even in this range.

## What changed at the fourth question?

The [previous decoder](DEFER.md) produces two exact costs per frequency.
The input stays fixed. Each new question asks for one signed cost, the
cheapest eligible message and its cost, or the sum of eligible costs.
The solver only learns the next question after answering the previous one.

The 48-byte packed field stores the outcomes in four-bit entries with
shared offsets. Each selected entry still needs decoding. The expanded
direct method pays once to convert those entries to both residual
costs in mask order. An eligibility bit now identifies the byte to
read. Eight extra bytes identify the cheapest signed slot in each
column. The method can skip a search if the mask allows that slot.
It uses up to 144 clean bytes for its cache, 96 more than the packed
method, within the same existing allocation. No dirty bits were used.

All rows below are cumulative time ratios. Less than one favors the
numerator. At each length take the best rival on the same boot and
workload over the entire batch, then the median over 48 paired ratios.
No solver can switch methods after seeing a question. The winning
method in a column can differ across batches.

| Questions | Packed / strongest direct | Expanded / best partial | Expanded wins out of 48 |
|---:|---:|---:|---:|
| 1 | 1.033 | 1.131 | 0 |
| 2 | 1.010 | 1.065 | 0 |
| 3 | 0.992 | 1.013 | 2 |
| 4 | 1.009 | 0.971 | 25 |
| 8 | 1.103 | 0.872 | 43 |
| 16 | 1.242 | 0.773 | 45 |
| 28 | 1.371 | 0.708 | 48 |
| 32 | 1.403 | 0.691 | 48 |
| 64 | 1.529 | 0.634 | 48 |

- **Registered test.** The 017 packed field beat the fastest direct
  alternative on the pooled median only at three questions, by 0.81%.
  At 64 it took 52.89% more total time. Dropping verification leaves
  a 61.09% excess. Charging all integrity scans leaves 6.52%. The
  packed field missed the required margin. Stop local tuning.
- **Which work amortizes?** Wait and tiles keep lower results and
  derive upper columns on demand. Keys keep upper lookup addresses
  and offsets. These are the partial caches. All preserve the ability
  to answer every question. The complete caches are flat (a byte
  per frequency), packed and expanded. The fastest complete cache
  beats the fastest partial one from three questions on the pooled
  median. This comparison allows a different complete layout to win
  at each length. For a single fixed expanded layout the corresponding
  crossing is four. Each leave-one-boot-out median also crosses by four.
- **Stricter check.** The expanded layout won every individual comparison
  against all five others from 27 through 64. To account for timing
  spread we separately computed each cell's median ratio plus its
  maximum absolute deviation across the six boots. Against partial
  caches, that upper value stayed below one in all cells starting at
  28, and below 0.95 starting at 33. Against all five rivals together
  the expanded method did not pass this stricter rule through 64.
  This is a conservative empirical rule, not a confidence interval.
- **Cost of checking.** Comparing the best complete and partial caches,
  the spread rule crosses at 23 without checks and 28 on the primary
  total. If every question is a separate integrity boundary with a
  full scan, the rule never clears within 64, although at 64 the
  median ratio is 0.932. The accounting boundary matters.

## Variation across inputs

Each crossing here is the first count whose median stays below one
through 64 for that cell. The last column is the registered packed
comparison at 64 with the measured maximum absolute deviation.

| Sites | Stages | Input | Best full / partial crossing | Expanded / partial crossing | Packed / best direct at 64 |
|---:|---:|---|---:|---:|---:|
| 32 | 2 | Uniform | 7 | 15 | 1.255 ± 0.527 |
| 32 | 2 | Planted | 3 | 4 | 1.358 ± 0.534 |
| 32 | 8 | Uniform | 3 | 4 | 1.338 ± 0.434 |
| 32 | 8 | Planted | 2 | 4 | 1.329 ± 0.484 |
| 64 | 2 | Uniform | 3 | 3 | 1.606 ± 0.566 |
| 64 | 2 | Planted | 3 | 4 | 1.595 ± 0.584 |
| 64 | 8 | Uniform | 3 | 4 | 1.544 ± 0.491 |
| 64 | 8 | Planted | 3 | 4 | 1.533 ± 0.554 |

All boots were retained. Boot 18735 took 5.006 host seconds compared
with 3.58–3.67 for the other five and had large packed-to-expanded
ratios. The first cell includes cold execution. The measurements do
not establish a universal threshold outside these workloads.

## Verification and cost boundary

- [Plan](../../../../_research/gates/observer-minimum/018.plan.json)
  committed in 7be303995. One fixed batch. Six headless reduced-priority
  QEMU 10.2.1 boots, GCC 15.2.0, seeds 18731–18736. Host launch through
  exit totaled 23.168214 seconds. The [guest](reuse.c) links the
  unchanged [017 kernels](late.c) and drops the old harness.
- 112 fresh words per cell and boot, uniform or planted parity with
  N/8 distinct flips. Rotate the order of seven methods including
  the rebuild control, reverse on alternate boots. The 5,376 streams
  contain 114,763 point requests, 114,963 masked minima and 114,338
  masked sums. A separate deterministic stream supplies ten fresh
  draws per question, hidden from solver code. Each method gets the
  same sequence. Pseudorandom here means unpredictable to the solver
  interface. The next question is independent of the prior answer.
- All 344,064 answers per method and all repetitions with inverted
  tape guards passed. Each session also checked every final score
  against independent full-width trees. The optional packed inverse
  restored the initial input and zero base on every stream. Reusing
  the packed field saved 63.9–84.9% of task time at 64 across cells
  compared with regenerating it every question. Rebuilding is a
  control only.
- All methods have 224 workspace and stack bytes plus 32 general
  register bytes. Compiled bounds including switching are 160 for
  the packed, tiled and key paths, 180 flat, 208 expanded and 152
  for the optional inverse. No borrowed memory. The shared read-only
  image uses 49,152 of 61,568 bytes, including 33,978 table bytes.
  Generating and checking the fixed tables took 0.18 host seconds.
  The 34,864 writable guest bytes include reference and timing
  arrays outside the solvers. Input and output ports each have eight
  bytes. The current question has 24. Object and linked-code checks
  exclude future question and harness references from the kernels.
- Every prefix uses actual cumulative ticks from a single stream.
  Setup includes workspace clearing, input and indexing. The wait
  method instead pays its computation on question one. Task includes
  setup, delivery, stack switches, every evaluation, publication and
  return. Primary total adds each output check and one terminal scan
  of the input, output, 4,096 guarded tape bytes and stack boundaries.
  We timed a scan at each possible stop, so even excluded scans can
  affect execution conditions. The ledger also charges every scan.
  Optional inverse is separate because no borrowed state needs return.
  Fixture and oracle generation, diagnostic inspections, inverted
  reruns, logging, boot and compilation are outside task time.
- [Replay](reuse.py) checks [serial counters](reuse_boots.json),
  [cost curves](reuse_costs.json) and [registered evidence](reuse_pairs.json).
  The [independent audit](reuse_audit.py) reconstructs all answers
  using enumerated local block inversions and resums every prefix.
  The [chart generator](reuse_chart.py) reproduces the interactive view.

For this decoder, each new question can reuse the field. The larger
saving comes from storing results in the order the observer will read
them. A change to the input invalidates the cached results. This trial
does not measure updates or a catalytic advantage.
