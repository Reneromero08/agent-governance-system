# Can a nonlinear decoder escape the direct shortcut?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bend.py --verify
Research-Gate: diagnostic prospective test for observer-minimum/014

OFF-FRAME for discovery. Follow [the wave](WAVE.md) with the same packed
inputs and signed parity messages. A different machine cannot invalidate
a correct shortcut for an unchanged question. Retain the old distance as
a control. Add a second kind of noise to give nonlinear evolution a job.
A single sample flip costs one. Inverting any aligned dyadic block of
2,4,...,N samples costs two. Allow nested changes. Minimize total cost,
then pattern index k, then sign b. Output both message and cost.
Measure sender recovery separately under both loss functions.

At each site carry two heights (cost given normal or inverted phase).
Start with (x,1-x) for input x. From adjacent sites (u,v) and (w,z)
form (u+w,v+z) and (u+z,v+w). Lower any height more than two above
its mate to its mate plus two. Send the results to the lower and upper
halves, cycling the axes as in the wave. This is one fixed piecewise
linear map, with no terminal decision fed back. It is a nonlinear
change of the propagation law, not a nonlinear final detector. Compare
physical cycling and a moving coordinate frame that avoids the shuffle.
Use exact byte components. Pay for all phases and both components.

Try to defeat the old and new shortcuts before claiming an advantage.
Remove the height cap and reproduce ordinary Hamming decoding. Track the
fraction of messages changed, and how often the old message has strictly
higher block cost. Check all final heights against per-pattern dynamic
programming, plus exhaustive block-subset minimization at eight sites.
Exhibit nonadditivity and check whether reversing the order of axes can
change a result. Negating all input samples exchanges the two costs for
each pattern. Check every arm on this control with complementary guards
and handle tied signs explicitly.

Direct controls get the same factorization. Include a table of complete
eight-site subtrees with in-place continuation. Also collapse upper levels
to one lookup per low frequency. Beyond one pair, cost differences are
even and at most two. Factor out the smaller cost, retaining three
possible differences per block. Four or eight blocks require 81 or 6,561
keys. Give direct both looped and fixed-size versions. Count all public
constants, build work and storage. No fixture-specific table. Compare the
fastest direct and fastest motion per boot and cell. Removing a whole
scan over patterns might save more than 5 percent. The ternary reduction
could erase that saving. No unrestricted hardness claim is possible.

Six fresh reduced-priority headless QEMU boots 14251 through 14256.
512 jobs per boot per length and family. N=32 and 64. Uniform random
words, planted words with N/8 distinct random flips, and planted words
with N/32 distinct aligned eight-sample inversions followed by N/16
distinct random single flips. Rotate order, reverse alternate boots.
Record ties, exact outcomes and sender recovery. No data-dependent
training. All arms use 224 stack and 32 register bytes, zero dirty bits,
at most 61,568 common read-only bytes. Time setup, clearing, switch,
input, lookup, state evolution, output including tie handling and return.
Record common oracle comparison and guard check separately and combined.
Exclude fixture and reference generation, full field checks, negative
controls, boot and serial output from job timing. Require 5 percent
lower time after maximum deviation from median in every family. Require
at least 1 percent of uniform words at both sizes to strictly defeat
the old message as a mechanism test shared across strata. Abort on
incorrect results or damaged inputs or guards. Two motion arms, one
batch, no retuning. Separate usefulness from speed.
