# Can a single movable marker expose three dimensions?

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B marked.py --verify
Research-Gate: diagnostic information test, no tuning or performance claim

Follow [010](ECHO.md). OFF-FRAME for a complexity crossing. Use local
ports, a clock, a uniquely detectable home and one initially clear
marker. Assume reversible routes. A lazy random outbound path of t
ticks places the marker at its endpoint, then retraces to home. On
a home endpoint record that case and use a home comparator. Send two
fresh independent paths of length t. Each toggles a reply bit at the
endpoint iff it sees the marker, then retraces. Replay the first path
to clear the marker and return. Read only the replies and home flag.
No station address, map, dimension, shell or generator label to the
decoder. Count randomness, route storage, local operations, travel,
readout, removal, resets, sampling and inference. State any physical
assumptions. Test a disabled marker, permutation and restored state.

1. On 010's two indistinguishable twelve-site graphs also enumerate
   all six nonreversing two-hop routes for placement and queries.
   Predict that one averaged hit ties and two split. Check whether
   one fixed marker with all six queries can distinguish them.
2. In the main test use 010's lazy rule, all nine anonymous networks
   and three labeled calibrations, plus one fresh source per anonymous
   family (new networks with seeds 282111 through 282113, source 0).
   Score t = 32,64,128,256,512. For endpoint probabilities p, estimate
   q2 = sum p² by one hit and q3 = sum p³ by two hits on one marker.
   Compare q2 with direct unrestricted return at 2t. Check the new
   statistic against independent propagation or explicit routes.
   Report both total and remote-only signals. Score −log₂(q3(2t)/q3(t))
   under the same diffusion assumption as 010. Require all last three
   slopes within 0.25 of three, and check controls for their own d.
   No fitting. Compare counts of reachable stations independently.
3. Apply the same test to all four biased trees of 010, preserving the
   original transition law. For these dyadically branching controls
   also report fourfold time ratios through 4096 to test the scaling
   prediction. Verify against explicit individual sites at short times.
   Look for an exact ambiguity at finite cost even with a marker.
4. Simulate 64 surveys of one million placements per time and case
   through 512, multinomial seed 282110. Treat a zero double-hit bin
   in a required window as unresolved. Report the cost of a 95% chance
   of even one remote double hit. Validate actual routed probes on
   small controls and a bounded sample of large runs independently
   of the exact-law simulations. Stop after these tests, including
   negative outcomes. Neither a collision exponent nor a supplied
   calibration layout establishes emergent physical space.
