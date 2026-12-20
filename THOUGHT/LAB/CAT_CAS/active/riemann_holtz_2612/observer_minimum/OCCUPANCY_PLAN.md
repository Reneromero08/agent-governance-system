# Can an exact empty-window map avoid endpoint work?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B occupancy.py --verify
Research-Gate: diagnostic preregistration of a new observer

On a circle of 2^32 discrete positions ingest arbitrary hands. For each
new start p output one byte answering whether [p,p+W) contains any hand,
including across zero. No reread after construction. The output is the
whole stream in order. All arms see identical integer tuples, traverse
starts in order and return bytes. No hidden precision or calibration.
This asks for existence across arbitrary jumps. The old counting
experiment remains closed.

Let B be the number of aligned blocks of W slots each. In a block of
starts, emptiness requires passing the last hand of this block while
the moving right edge has yet to pass the first hand of the next.
Thus all empty starts in a block form one interval. Collapse every
always-occupied block to a single shared marker. For independent hands
at density λ per block, the continuum estimate of the fraction of such
blocks is 1−(1+λ)exp(−λ), from two exponential edge distances.
At λ=2 or 6 the marker could remove about 59% or 98% of endpoint
unpacks. Test whether that pays for canonicalization. At λ=2 roughly
14% of queries should still be empty. Include a separate clustered
regime with substantial empty arcs.

Freeze B=256,4096,16384, N=2B uniform, 6B uniform, or 4B confined to
alternating pairs of blocks out of each four with a random origin.
Use 64B uniform queries per panel. Seven independent blocks of seeds
68101 through 68107, distinct draws by row and panel. Within each
seed use max(1,16384/B) panels per row. Counterbalance method order
by cyclic shifts and reversal. Include construction, boundary handling,
all queries, answer allocation, conversion and disposal of the index
in host CPython process CPU ns. Time the same prepared input in all
arms. Exclude input generation, result disposal, independent oracle and
diagnostic checks. No tuning, no warm-up exclusion or outlier trimming.
Record peak traced allocations separately on one panel per row,
resident index object bytes and source/runtime identity. No scratch
binaries or guest claims. One candidate.

Compare to the fastest matched aggregate per seed of binary successor
search with wrap, separate endpoint arrays with short circuit, and
a prepared pair of adjacent endpoints per block including pre-shifted
next threshold. This last control does the same single indexed read
but keeps both endpoints everywhere. Compare every output to a separately
implemented sorted sweep over queries. Force all blocks to occupied
to test the effect of erasing the residual gaps. Rotate hands and
queries together by an arbitrary offset and require identical answers.
Exhaustively compare small possible worlds. No borrowed bits or writes
to inputs. Require at least 5% CPU saving in every row after subtracting
maximum absolute deviation from seven paired median ratios. Stop on
failure. Report costs against the prepared endpoint comparator even
if the search comparison is dramatic.
