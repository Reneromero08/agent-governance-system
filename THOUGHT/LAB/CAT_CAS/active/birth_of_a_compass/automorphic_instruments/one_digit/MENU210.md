# How many sites does the instrument need to offer?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B menu210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This is a secondary design after sealing the [individual choices](t210_choices.json).
The primary predictions stand. The gas answers and new hidden
weights have not been computed. The wave comparison for the
first three zeros is running. The point forecasts alone predict
that the fixed pair fails on packets 17 and 23 at 25 factors.
Packet 23's best individual site has only 0.33% predicted
headroom. Check both apparent collisions using the numerical
targets and explicit weights. Keep any differences between
fitting the original targets and fitting padded rectangles.

## Decision order

Use all seven sites. The instrument builder sees all the sealed
predictions including the three supplemental packets. No oracle
enters the design. For a fixed menu $M$, score it in two ways,
where $i$ is a packet, $j$ a site, $k$ a product length and $d$
the squared separation in [the protocol](TRANSFER210.md).

* If the observer must select exactly one site after seeing the
  packet and before knowing the rival length, use
  $A(M)=\min_i \max_{j\in M} \min_k d_{ijk}$.
* If the observer buys every ratio in the menu and can use any
  one as a witness against each length separately, use
  $B(M)=\min_{i,k} \max_{j\in M} d_{ijk}$.

At each size from one to seven optimize both values over all
menus, with lexicographically earlier ties. Also choose a pair
separately per packet maximizing its worst separation over
lengths, using both sites. Report the 32-packet results and
the original 29 outputs with their three missing cases. The
panel-wide menus require access to the batch of forecasts.
Distinguish that cost from selecting a pair from one packet alone.

Predict the individually chosen pair will certify at least as
many packets as the fixed 50 and 100 and more than the single
adaptive reading on the complete batch. Test whether any
single menu of two or three chosen in advance suffices on all
32. A successful comparison requires an individual exclusion
for each length. An open interval is a failure to certify.
Test competing pairs that fail for an actual common passing
assignment. Also test whether the certified minima themselves
exhibit a strict gap between these two orders of choice.

All results use the same seven ratios in the convergent
half-plane and the same error limit. This is a decision about
a family of finite products, conditional on the stated inputs.

carrier: catalytic_tape
geometry: a fixed menu, an informed choice and an unknown product length
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: python3 -B menu210.py --check
hardware dependency: none
