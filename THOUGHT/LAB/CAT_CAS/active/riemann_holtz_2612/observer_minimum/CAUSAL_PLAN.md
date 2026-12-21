# Does a speed limit select three spatial dimensions?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B causal.py --verify
Research-Gate: diagnostic prospective causal growth test and counterexamples

Continue [006](PREPARATION.md) and the [standing goal](ENTANGLEMENT_GOAL.md).
OFF-FRAME for a complexity crossing. No optimization of code or timings.

Start with independent four-spin stations and a branch choice at one
station. No coordinates, neighbor list or ambient metric in the primary
problem. Each point-to-point contact costs one time slot τ, can affect
the remote endpoint only on completion, and excludes other contacts at
either station for that slot. One direct light path has length cτ by
convention. Distinct partner limits 1, 2, 3, 4 and unrestricted are
separate resource assumptions. Require the coherent branch of 006
across all stations, followed by local quartet encoding and eventual
recovery at one station. Count contacts, links, parallel delay, local
work, preparation and return separately. Compare with the work and
delay lower bounds. No free entangled resource or classical broadcast.

Measure the reachable population V(t) from the contact events. Test
whether least work and delay force three-dimensional volume growth
V(t) proportional to t³ before size saturation. Report the doubling
slope log2[V(2t)/V(t)] and changes with scale. This necessary test for
uniform 3D growth cannot identify physical space on its own. Seek an
exact optimum or a falsifying family and independently enumerate
reachable schedules through eight slots. Reconstruct the contact trees
for 64, 1,024, 16,384 and 196,608 stations. Verify forward reach and
reverse collection. Check the physical singlet encoding, phase read
and one missing contact on small circuits to 1e-9. No extra all-pairs
Hamiltonian during the causal protocol.

Test transfer away from a tailored tree. Draw three uniform perfect
matchings on anonymous stations, conditioning on distinct partners,
and cycle them. Use sizes 1,024, 16,384 and 196,608, three draws per
size with seeds 215000 + N + j for j = 0,1,2, eight distinct random
roots per draw. Keep all outcomes, including disconnected graphs.
Report half and complete coverage, doubling slopes and size dependence.
Check the effect of relabeling and doubling the physical delay. Count
unused wiring separately. The network describes available contacts,
not an instruction to force interactions on every edge.

Positive calibration only. Contrast the largest size with three ports
on a periodic cubic array of 32³ cells, six stations per cell, cycling
two alternating internal matchings and one across opposing ports of
neighboring cells. Verify long-range growth analytically before making
any dimensional claim. Test whether other growth laws can share the
same local costs. Record the prediction even if one finite scale looks
three-dimensional. No tuning or inference from a fitted slope alone.
