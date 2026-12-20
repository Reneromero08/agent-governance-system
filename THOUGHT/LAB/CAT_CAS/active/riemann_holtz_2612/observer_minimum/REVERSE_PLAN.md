# Can undo replace reconstruction in reverse playback?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reverse.py --verify
Research-Gate: diagnostic protocol for observer-minimum/011

OFF-FRAME for discovery. This calibration resolves ordinary public sample
values. No clock or AND tuning. Decode a read-only delta-coded scanline
in reverse for a consumer that also needs causal smoothing in playback
order. Starting from x[0]=0, add each delta modulo 256 to get x[1..n].
Emit n pairs in reverse order, each containing the exact sample and
the smoothed sample. Initialize the filter with x[n]. Each output uses
y = floor((3*y + x + 2)/4). No output reads or scratch in the stream.

Rebuilding x[i] from raw deltas alone needs all i increments in the
worst case. Each can independently change the answer. Summing that cost
over fresh queries gives n(n+1)/2, not a lower bound on the job. Save
the endpoint once and undo deltas to recover earlier values instead.
Store d + x[n] on the arbitrary byte, retaining d in charged clean space.
Read d + x[i], subtract d for playback and subtract the delta from the
encoded state to restore d in stages. Test per-sample tape updates and
eight-sample register blocks with actual writeback and reload at each
boundary. Form the endpoint with the same wide summation as direct.
No input-specific tables. Verify the final return including delta one.

Compare against the fastest of direct reverse subtraction in a register
with scalar, eightfold unrolled and packed word summation, and forward
checkpoints every 64 samples with a 64-byte local replay buffer. Allow
direct to skip the last subtraction. Checkpoints fit both scales inside
the same 224 stack bytes plus 32 register bytes. Also include a packed
direct loop with both scalar and unrolled reverse traversal. All arms
pay identical stack initialization, dispatch, endpoint construction,
loads, computation, filter, output stores and return including any tape
traffic. Time complete jobs and separately record common independent
output and integrity checking costs. Exclude fixture preparation, boot,
timer aggregation and serial output from task time. No calibration.

On every fixture skip a single nonzero interior undo step near the
middle during per-sample return. Require a wrong next raw output and
wrong tape. As a specificity test omit only the final subtraction and
require all outputs right and the predicted tape residue. Repeat timed
methods with complemented tape and guards outside scoring. Check every
output, input, stack guards and the entire guarded tape. Replay hashes
from a forward decoder. Inspect compiled memory references and stack.

Freeze six fresh headless reduced-priority QEMU boots 11231 to 11236,
n=1024 and 4096, uniform bytes and local changes from -3 through +3,
64 jobs per cell per boot. Rotate and reverse order. This is a bounded
falsification. Removing repeated reconstruction could save nearly the
entire independent-query cost. The best direct control can use the same
inverse, so expect no unique benefit unless the physical implementation
also beats that control. Require 5% lower time after maximum deviation
from the paired median in all four cells. Report checkpoint comparisons
separately. Two variants, one batch, no tuning.
