# Compute an edit cost by moving a boundary

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B edit.py --verify
Research-Gate: diagnostic prospective trial 030 on exact text comparison

OFF-FRAME for a complexity crossing. Leave the seven-behavior observer.
Return the minimum number of single-byte insertions and deletions to
transform one line into another, with substitutions costing two. This
is a building block for ranking changed lines in a diff. Input is two
ordinary byte buffers of length 0 to 64 with explicit lengths. No match
masks, vocabulary, partial scores, calibration or shared training.

Evolve a binary staircase across the two-dimensional alignment grid.
Each incoming byte creates a spatial match mask from the raw other line.
Addition moves an entire row of steps by propagating carries. No branch,
address, stopping choice or published score may depend on the moving
boundary before the last row. Read its area increment count once at
the end. Count construction of masks and propagation across word edges.
This is a software realization of geometric computation.

Test against the fastest measured direct algorithm per seed and family.
Give direct solvers the same SIMD, packing, raw inputs, and space. Include
one-row dynamic programming, bit-parallel shift/subtract, the complementary
packed addition identity, trimmed packed algorithms removing shared ends,
and a bounded shortest edit path search with charged packed fallback.
Report comparison to the scalar row separately. Be explicit if the
direct algorithm is using the same mathematics. No credit for rediscovery.

Freeze seeds 33701 through 33706. Per seed, 16 pairs each from short
and wide source changes, unrelated source lines, near copies and
repetitive text. Use real Lab files from 8d17165ca, comparing successive
or related study implementations from discover, source, silence and
future. Pair replacement blocks in order. Short fits 32 bytes and wide
exceeds 32. Split sampled pairs without reuse across seeds within a
source family. Generate near copies with 1 to 4 scattered changes and
repeated text from a small alphabet. Include separate edge probes at
empty, full and word boundaries. Verify by an independent exact oracle.
Remove carry propagation on the repetitive family. At least half its
answers must change per seed. Reverse both strings and change irrelevant
buffer slack and unused guards. Require zero exact errors.

One ordinary and one metered reduced-priority headless boot per seed.
Use opposite orders, keep cold starts, charge all per-pair initialization,
raw reads, conversions, propagation, decisions, fallback, retirement
of clean arrays, final decoding, answer publication and checking. Report
shared boot and grading harness, data preparation and build separately.
Cap clean work at 256 bytes including charged registers and stack and
read-only load at 61,568 bytes. Zero dirty bits. Static checks permitted.
One batch. General win requires at least 5% lower elapsed cost after the
maximum absolute deviation around six paired median ratios in each family.
Stop at any invalid control, error, exhausted budget or missing benefit.
