# Does the message earn back its training cost?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm

Register after [transfer scores](transfer.json). With a previously
trained sender, 32 local trials plus a seven-bit message beat 32
local trials alone on 112 of 128 charts. A lone reader with the full
combined budget did better. Test whether reusing the packet changes
the comparison **at equal team cost**, including the sender's forecast.

## Paid readers and new events

Calibrate 32 devices once using the inherited paid procedure with
panels 1,500,000 to 1,500,031. Freeze the learned basis and clock
of each device. Report any refusal or support mismatch. Charge all
calibration readings to each policy using that team. There are no
additional devices or private anchors.

Run 256 independent synthetic events conditional on that fleet.
For each event e, draw the sender's balanced word by shuffling
[1,-1] repeated five times and a final zero with default_rng
[792410,e]. Each other reader j sees the same shape with an
independent roll, reversal and global sign drawn from [792411,e,j]
as in [the packet study](TRANSFER.md). Use [792412,e,j] for the
parent forward draw law and [792413,e,j] for the tape. Draw 288
trials for the sender and 65 for each other reader. Share prefixes
within each paired comparison. Reader zero is always the sender.
Readers never get the other readers' readings, indices of correct
words or physical naming conventions. All know the balanced alphabet.

Use nested teams of the first K readers for K = 8, 16 and 32.
For each event compare the following allocations.

* **Equal allocation.** Every reader gets 32 + 256/K trials and
  uses the posterior over all 2,772 words with no message.
* **Concentrated allocation.** Everyone gets 32 trials and the first
  reader gets all 256 extra trials. Each uses its own data alone.
* **Shared shape.** Same concentrated allocation. Reader zero makes
  its own unrestricted forecast and sends the most likely shape
  once. Every other reader uses the posterior inside that class.
* **Mixture.** Same as shared shape but with half of prior mass
  assigned to the unrestricted model, as in the transfer study.
* Repeat shared and mixture arms with an unrelated packet from the
  next event cyclically, leaving the sender's own forecast intact.
* Give each reader in the equal allocation one extra trial as a
  deliberately generous communication control. That is 132 extra
  sensor bits each, more bits than a seven-bit unicast. These resources
  remain in different units.

The sender's own local target counts equally. No shift is presumed
known. Each team uses 32K + 256 trials in each matched arm, 132
sensor bits each, with the same K calibrations. Count seven transmitted
bits per event for a broadcast or 7(K-1) with separate deliveries.
Score the same held-out Brier gain, using all settings and all readers.
Primary contrast is shared shape versus equal allocation at K = 32.
Report wins, losses, exact mean gains, recovery, and standard errors
paired by **event**, including the cost of wrong packets. Report the
other sizes separately without fitting a crossover. Do not count
within-event readers or nested teams as independent evidence.

Lock all messages and rounded forecasts in Git before pricing.
Check the likelihood calculation independently against the private
clock and verify calibration support only after the lock.

## Next step

carrier: catalytic_tape
geometry: half-spaces of future gain within an eleven-dimensional cube
tape-native loop: borrow, XOR phase changes, read, reverse, verify, decide
repro: python3 -B run_validation.py check
hardware dependency: none
