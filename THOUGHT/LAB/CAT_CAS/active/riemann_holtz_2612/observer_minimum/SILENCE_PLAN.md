# Does changing the observation make proving silence cheaper?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B silence.py --verify
Research-Gate: diagnostic prospective trial 028 on finite exact absence

OFF-FRAME for a complexity crossing. Continue [027](SOURCE.md) from
one source with four actions, a deterministic stationary device and
at most seven reachable future behaviors. Decide whether any finite
word lights the binary output, including the empty word. No learned
model required. A silent output does not imply an empty internal state.
Keep the same task for all arms. No prepared reset coverage.

Use three levels of access. Terminal only uses the query-optimal
all-dark search through depth six, short or long first. A one-bit
latch ORs all visited lamps along a six-action path. Run the full
and early-exit latch. Include the cost of the extra internal readings.
Finally permit one exact comparison between the endpoint of a held
path and another replay from the source. Setting the reference returns
the terminal bit and consumes a charged clean register. Every comparison
replays the second path. No hidden state label leaves the instrument.
The solver must build all access paths itself. Breadth first search
can merge equal endpoints and stop extending at depth six. Up to 16
stored paths. On overflow switch to the exact latch sweep, charging
both attempts. Clear work and invalidate the reference. Include a
separate stronger-access control with raw indexed graph access.

Give direct methods identical sensors. Compare an adaptive move-to-front
comparison order to the fastest direct method per seed and stratum,
including both endpoint sweeps, both latches and breadth first comparisons
in insertion and reverse orders. No general speed claim unless full
elapsed savings exceed 5% after maximum deviation about the six paired
median ratios in every stratum. Report access effects separately, with
the fastest eligible direct method for each sensor set. Keep cold starts.

Freeze seeds 30701–30706. For each seed use four strata of twelve cases.
The first three are silent with 1–7, 8–16 and 17–20 reachable physical
states respectively. Include a spanning four-way tree prefix in the
overflow group so every state is reached before depth six. The fourth
group consists of positive controls at depths two through six, including
transient singletons and suffix matches. Force a false merge by replacing
state equality with lamp agreement on the positive companions. Require
at least half to fail per seed as the intervention shared by each dark
stratum. Retest after hidden state renumbering and complementary guards.
No errors allowed on any in-contract test. Test the bound separately
with an eight-state delayed light. Check the [027 alternatives](source_silence.py)
independently. No empirical result about a different device interface
counts as a speedup of a terminal-only solver.

One ordinary and one metered headless QEMU image per seed, at reduced
priority. Two opposite timing orders per job. Instrumented run records
every policy including the direct controls. Count requests, action steps,
internal lamp samples, comparisons and fallback. Keep telemetry out of
ordinary timing. Include all solver initialization, actual sensing,
replay, comparison, cleanup, publication and answer checking. Report
shared harness, fixture generation, image, build and boot separately.
Use zero dirty bits, at most 256 clean solver bytes including registers,
instrument state and nested call frames, 61,568 bytes read-only per
image. One batch of twelve boots. Static build checks permitted. Stop
on error, exhaustion or absent user benefit. No retuning.
