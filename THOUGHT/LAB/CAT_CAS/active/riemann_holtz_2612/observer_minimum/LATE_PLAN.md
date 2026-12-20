# When the question arrives after computation

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B late.py --verify
Research-Gate: diagnostic prospective timing comparison for observer-minimum/017

OFF-FRAME for discovery. The motion carries the entire family from
[016](DEFER.md). This calibration resolves one value. The old task
specified a global winner in advance. Now prepare for one unknown
question about the exact 2N terminal costs. Draw it only after the
preparation call returns. The methods know the distribution. Give all
methods identical read-only input, rounds, tables, clean budget and
question. No intermediate queries. No amortization across questions.

Choose a random signed message and ask its cost, or ask for the
least-cost eligible message with its cost, or ask for the sum of
eligible costs. Select type approximately uniformly with a separate
xorshift32 stream modulo three. For the last two draw an independent
fair inclusion mask per signed message, with a singleton fallback if
empty. Break ties by smallest message. Exact 64-bit outputs. Group
mask bits by low frequency so all methods can skip empty columns.

Test a complete terminal field stored as eight columns of packed
residuals with offsets. Every signed cost can be read without further
evolution. Compare the fastest of the following direct alternatives.

- Wait with the original input and do all work on demand.
- Prepare through the penultimate stage and the lower octet lookups.
  Compute just the needed upper columns upon reveal.
- Cache the upper table addresses and offsets. Defer the table reads.
- Keep an explicit array with one normalized byte per frequency plus
  the common base. Direct is allowed to materialize every result.

Share packed dynamics, lookup tables and selection logic as applicable.
Use the inexpensive unconstrained winner when eligible in column minima
where the table key is available. Report results against the best
direct alternative per boot for each mixed workload. A direct solver
can also adopt the candidate unchanged. Interpret any difference as
an implementation tradeoff. Separately time full recovery of the input
from the cached columns with no input access. Check every cached score
against independent trees. No inverse is required for clean memory.

Time workspace clearing, stack switches, input, all preparation and
indexing, question delivery, late work, output and return. Report
preparation, post-reveal latency and common checks separately. Include
common integrity checks in the primary total. Report totals without
checks too. Count fixed tables and generation. Exclude boots, building,
logging, independent truth, separate interventions and diagnostic
inspections. Use the same 224 stack/work bytes plus 32 general register
bytes, zero dirty bits, 61,568 read-only bytes. Check all tape guards.
No setup access to the question or its generator. Regenerate the same
question after each method prepares. Repeat the job with a different
draw of the same type and inverted guards. Preparation representations
must stay identical. Check both answers. Require at least 10% changed
answers per mixture. Also test replacing the field with a constant
score equal to the old winner. Exhaust small point-query signatures
and look for matching old winners requiring different late answers.

One fixed implementation, one batch. Six reduced-priority headless
QEMU boots with seeds 17621 through 17626. Each boot runs 384 new
inputs for every combination of N=32,64 and R=2,8, uniform or planted
parity with N/8 distinct point flips. Rotate order and reverse on
alternate boots. Report by question as diagnostics only. A useful win
requires at least five percent less total time after subtracting the
maximum deviation around the median of the six paired ratios in
every mixed cell. Fail on any fault, weak intervention or missed
margin. Stop at the first batch. No tuning on outcomes.
