# A question chosen after the computation

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B late.py --verify && python3 -B late_audit.py
Research-Gate: diagnostic late selection, exact information bound and stopped timing trial 017

[Previous trial](DEFER.md) · [Frozen protocol](LATE_PLAN.md) · [Guest](late.c) · [Full costs](LATE_TABLES.md) · [Decision](../../../../_research/gates/observer-minimum/017.result.json)

**Keep the ability to answer every question.** When the observer
could ask about any terminal score, the old winner lost information
the observer needed. A packed copy of all terminal scores shortened
the median wait after the question arrived by 2.72% against the
fastest direct response. Preparing it raised median total cost by
3.47% against the fastest direct total. Those comparators differ.

## A late question separates two apparently identical results

Use the [same nonlinear decoder](DEFER.md) for eight stages on 16
sites. Set only bit 1 or only bit 2. The original observer asks for
the cheapest message. A new observer asks what message 3 would cost.

| Input in hex | Cheapest message | Winning cost | Cost of message 3 |
|---|---:|---:|---:|
| 0002 | 16 | 1,789,569,704 | 1,789,569,706 |
| 0004 | 16 | 1,789,569,704 | 1,789,569,708 |

For each of two and eight stages, all 65,536 binary words produced
65,536 distinct joint phase fields and just 98 distinct winning
(message, cost) pairs. For a uniformly chosen word and signed message,
the optimal predictor given only that winner and the requested message
gets 1,266,400 of 2,097,152 point queries right at depth two and
1,123,104 at depth eight (53.55%). The [audit](late_audit.py) groups
inputs by winning pair and query, then always guesses the most common
exact score. This allows unrestricted processing after the reveal.

**General bound.** Suppose two inputs share a retained representation
and the solver cannot reread the input. Since every individual cost
can be requested, the two full score vectors must agree for all
answers to be exact. Equal vectors have identical signed differences.
The [inverse phase map](RETURN.md) then recovers the same original
binary word. Thus the representation needs at least 2^N distinguishable
states, or N bits at fixed width. Retaining the original N bits and
recomputing attains the information bound. With read-only input still
available, even those N bits need no extra copy. This argument gives
no lower bound on response time. The requirement changes if the
observer can only ask for the global winner.

## What the guest knows

Each independent input receives one question. Choose the cost of one
signed message, the cheapest eligible message and exact cost, or the
sum of all eligible costs. The last two use a fresh mask over 2N
signed messages, with a singleton fallback if empty. Break ties by
smallest message. One signed score is at most 2^48 and even summing
128 scores fits in 64 bits.

The preparation call returns before delivery. The guest draws a
question from a separate deterministic stream after the first method
prepares, then regenerates it after every other method prepares.
The question port is cleared to an invalid type before each run.
Object checks restrict preparation to its input, constants and clean
workspace. No preparation routine can read the question generator or
question port through its recorded references. The type distribution
and possible operations are known. This is an API separation test.

All methods use the same packed intermediate phases. Across the
last layer we vary how much work has finished when the question arrives.

| Method | Live bytes reserved at reveal | What remains |
|---|---:|---|
| wait | 0 | Use the read-only input and do the tiled computation after reveal |
| tiles | 40 | Combine only requested columns from lower octet results |
| keys | 32 | Fetch the requested upper rows by prepared table address |
| flat | 72 | Read a normalized byte per frequency and a common base |
| field | 48 | Read packed four-bit entries with per-column offsets and a common base |

These are maximum reserved sizes including padding. The two complete
arrays, flat and field, contain every terminal score. Keys already
specify the complete upper answers by reference. Tiles and wait can
check a column's cheapest message first when filtering by eligibility,
as can keys. The direct algorithms can use the same geometry. The
packed field itself is also a direct implementation. No test here
separates computing models.

## QEMU results

Six boots × eight mixtures × 384 primary jobs gave 18,432 questions.
All five methods answered all primary questions and 18,432 same-type
redraws correctly. Prepared bytes stayed identical with inverted
tape guards and changed questions. The redraw changed 14,996 answers.
An additional intervention filled every score with the old minimum.
That simple shortcut was wrong 18,079 times. The optimal predictor
bound above is a separate exact result on the smaller domain.

| Requested result | Primary count | Changed on redraw | Wrong with constant score | Field / fastest late | Field / fastest total |
|---|---:|---:|---:|---:|---:|
| Point | 6,219 | 4,828 | 6,053 | 0.997 | 1.053 |
| Masked minimum | 6,123 | 4,097 | 5,936 | 1.027 | 1.041 |
| Masked sum | 6,090 | 6,071 | 6,090 | 0.980 | 1.015 |

These splits are descriptive. The registered comparison uses one
strategy throughout each mixed batch. Each ratio divides the packed
field time by the best of the other four for that cost measure. Late
starts at delivery completion. Task includes preparation, question
delivery and late time. Total adds the same integrity checks on both
sides. Spread is the largest absolute deviation from the median of
six paired total ratios. A lower ratio favors the field.

| Sites | Stages | Family | Late | Task | Total ± spread |
|---:|---:|---|---:|---:|---:|
| 32 | 2 | Uniform | 1.040 | 1.497 | 1.158 ± 0.216 |
| 32 | 2 | Planted | 0.946 | 1.099 | 1.032 ± 0.024 |
| 32 | 8 | Uniform | 0.965 | 1.031 | 1.019 ± 0.036 |
| 32 | 8 | Planted | 0.959 | 1.037 | 1.019 ± 0.016 |
| 64 | 2 | Uniform | 0.969 | 1.130 | 1.043 ± 0.056 |
| 64 | 2 | Planted | 0.990 | 1.110 | 1.038 ± 0.013 |
| 64 | 8 | Uniform | 0.953 | 1.039 | 1.027 ± 0.017 |
| 64 | 8 | Planted | 0.956 | 1.059 | 1.037 ± 0.007 |

The packed field won 34 of 48 latency comparisons and zero total
comparisons. Without common checks it also lost all 48 task comparisons
(median ratio 1.0703). Wait won 27 totals, tiles 21. They run the same
tiled algorithm on opposite sides of the reveal, so differences between
them can reflect timing and execution order. The first cell shows large
variation. No small latency difference establishes a reliable speedup.

To check the timing of the question more strictly, exclude wait.
Against the fastest prepared alternative, the packed field won 10
totals out of 48 and cost 1.90% more at the median. Against just keys
and flat, whose terminal scores are already indexed or explicit, the
field won 29 totals and cost 0.44% less at the median. Against tiles
alone it reduced the median post-reveal wait by 21.67%. These diagnostic
comparisons explain where the time went. A direct baseline can retain
the same distinctions without expanding every terminal column.

## Full accounting and replay

- [Plan](../../../../_research/gates/observer-minimum/017.plan.json)
  committed at a7dead58f. One fixed batch, seeds 17621–17626. Rotated
  arm order and reversed on alternate boots. Uniform words and planted
  parity with N/8 distinct flips. Headless reduced-priority QEMU 10.2.1,
  GCC 15.2.0. Launch to exit summed to 10.758701 host seconds.
- Equal 256 clean bytes including 32 register bytes. Workspace and
  stack bounds including switch are 180 bytes for flat and 160 for
  the other four within 224. Input and output each have an eight-byte
  port. The question port is 24 bytes. Zero dirty bits used. All 4,096
  guarded tape bytes, input, output and both stack guards checked.
- Common read-only image 49,152 bytes page-rounded under 61,568.
  Linked tables use 33,978 bytes. The unused initial table from
  trial 016 was omitted. Generating and checking the full shared
  tables took 0.18 host seconds separately. No calibration or learned
  parameters. The writable guest segment including independent
  reference arrays, fixtures and harness stack uses 20,288 bytes.
- Timed task includes clearing, both sides of dispatch, stack switches,
  input, all phase evolution, encoding, table work, question generation
  and delivery, selection or summation, publication and return. Common
  checks are large. [Ledger](LATE_TABLES.md) lists each component and
  optional inverse cost. The separate inverse reconstructed the input
  and initial base every time using only the packed terminal state.
  No borrowed storage needed restoration. The extra return timing
  includes unpacking and reversing, excluding the harness comparison.
- Independent full-width trees, inspection of every score, redraws,
  return diagnostics, fixture generation, builds, boot and logging
  are outside primary totals. [Replay](late.py) checks [raw serial](late_boots.json),
  [costs](late_costs.json) and [gate pairs](late_pairs.json).
  [Independent audit](late_audit.py) reconstructs answers with
  enumerated subsets of block inversions and checks timing arithmetic.

**Stop local tuning.** The registered 5% total saving failed.
This workload asks one question. A hard response deadline or several
queries sharing one preparation would be a different objective.
