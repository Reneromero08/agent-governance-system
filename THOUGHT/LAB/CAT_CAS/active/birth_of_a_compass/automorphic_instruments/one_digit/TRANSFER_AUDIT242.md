# What does a wave tell us before we read the gas?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh check_transfer242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 audit which gas decisions the wave can predict before a new arrival
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds

**For the 76 archived Picard levels, the wave alone excludes a tie in
the actual message on every triple touching [43,44), conditional on
the error model.** Some other messages on those same triples can
still be ambiguous. The difference is which links must agree.

This is a retrospective check of [Neon's Band 4 comparison](../../neon_compass_aids/knowability_bridge/primon_cross_band_skip_audit.py)
and [bounded deferral](../../neon_compass_aids/knowability_bridge/primon_online_arrival_controller.py).
It preserves [Study 242](SPATIAL242.md) and the wider warning screen.
We already knew the results. No new levels or gas samples were collected.

## The two questions on probe 7

The wave supplies a contrast estimate $\hat x$ from four signed
spatial samples at height $r/14$. The contrast is the difference
between conjugate prime weights above 5. The model assumes Hecke
normalization and $|\hat x-x|\le e=0.006$. The [independent cosine
boxes](MERA242.md) lie within 0.001266 of these estimates on this
archive. They depend on the spectral seeds and [model assumptions](TRANSFER239.md).

Bob sends the parity of his x order and the full y order relative
to the same pilot list. Use the [existing bounds](BUY241.md)
$h=0.01415$, $b=(Y+E)/c$ and $L=h+b=0.0240002476568\ldots$ in x
units. For a fixed y-to-pilot assignment, an x report gives an
interval of width at most $2h$. A y report and its pilot together
give a second interval of width at most $2b$ for the associated x.

**Actual message.** Relabel by the true assignment. The true $x_i$
belongs to both intervals $X_i$ and $P_i$. A distinct link sharing
the actual message has the same parity, so it is a three-cycle. Each
of its edges from $i$ to $j$ requires $X_i$ to meet $P_j$. Thus

$$ |x_i-x_j| \le \mathrm{width}(X_i)+\mathrm{width}(P_j) \le 2L. $$

The three-cycle visits every unordered pair, including the extremes.
A necessary condition for an actual tie is therefore

$$ \max \hat x-\min \hat x \le 2L+2e=0.0600004953137\ldots . $$

**Any possible message.** The two rival links may both differ from
truth. Their cycle gives the [wider necessary window](WINDOW242.md)
$2L+2h+2e=0.0883004953137\ldots$. The checker revalidated all 28
[adversarial triples](MERA242.md) outside the narrow window. In every
one the two demonstrated alternatives have opposite parity to truth.
Two touch [43,44). These are genuine warnings for a different message.

| Question on the 471,460 signed triples involving Band 4 | Retained | Observed positives retained |
|---|---:|---:|
| Could the actual message tie? | 122 | 14 / 14 |
| Could any message tie? | 312 | 30 / 30 |

A necessary condition gives permission to exclude, never to declare
a tie. Pairing constraints can further reduce these counts. The
different questions prevent interpreting the difference as a saving
on the original all-message task.

## Three meanings of skipping a band

* **Defer on arrival.** In the [archived locator run](BAND_AUDIT242.md)
  [39,40), [40,41) and [43,44) initially needed no gas access. Rows
  50, 84 and 120 later tie at spectral parameters 40.307349050,
  44.971720911 and 48.471287568. Their conjugates tie too.
* **Leave gas unread through the last known arrival.** For [43,44)
  we enumerated all 86,456 touching triples in the 568,840-triple
  rolling archive. The closest wave spread is 0.061402806 on rows
  10, 70 and 94, a margin of 0.001402310686 over the actual-message
  cutoff. This uses the known positions and their wave samples.
  The earlier all-message skip used paid gas information elsewhere.
* **Omit the spectral search.** Still open. Neither a fit at a known
  position nor an overlap fraction on a finite list covers the
  continuum between positions. The peer precision sweep used the
  wider pre-measurement envelopes even for earlier rows and scored
  intersections only through each band's arrival. Its grid values
  are not universal critical precisions or limits on future bands.

## Rebuild the chronological comparison

The peer fit split the features at level 43 after building labels
from all four bands. Of 18 training levels marked as participants
in warnings, 9 qualified only through Band 4. The corresponding
counts for actual ties were 10 of 13. We reconstructed labels
using only triples whose three row IDs were below 86 and refit
the same four-feature centroid on early warning participation.

The relational score uses the negative of the smallest estimated
contrast spread of any triple containing that level. Its batch version
can see all 76 waves. Both participation columns ask about the same
33 later levels, with 13 warning participants and 7 actual tie
participants. AUROC measures the fraction of positive-negative
pairs ranked correctly, counting equal scores by halves.

| Information used | Warning AUROC | Actual tie AUROC |
|---|---:|---:|
| Peer centroid with pooled labels, reproduced | 0.4462 | 0.4945 |
| Centroid with chronological labels | 0.4846 | 0.5275 |
| Relational score using the whole wave batch | 0.9538 | 1.0000 |

The relational score sees other waves and uses calibrated signed
amplitudes. The comparison does not isolate architecture or equalize
costs. A separate online score uses each arriving level and only
earlier levels, asking whether the arrival **completes** a triple.
There are 10 warning arrivals and 5 actual tie arrivals. AUROC was
0.9783 and 1.0000. Reused levels, sign mirrors and retrospective
selection limit what we can infer from these small panels.

With ideal point centers the cross-edge threshold is $L$. Applying
that stricter threshold to wave estimates flagged the five correct
tie arrivals and no others, yet identified only 12 of 14 signed
ties. It missed rows (30,98,100) and (31,99,101). A different triple
already flagged that last level. Grade exact triples as well as
arrivals before trusting any proposed skip.

## Why waiting can change the bill

[The prefix witnesses](GAP242.md) change a required past answer
while leaving all later packets identical. Waiting even until the
end cannot distinguish those two inputs using later packets alone.
If every original spectral prefix must eventually be certified,
the minimum stays 109 for every wait budget. A delayed decision
about the current map can instead use a newly arrived bridge.
The 94-sample [learned schedule](MEMORY242.md) changes which
prefixes are encountered. Nineteen selected IDs belong to Band 4.
Nine blocked pairs touch it and four lie wholly inside. The map
requires identity binding. Its 312 stored bits and the 160-bit
shared-template count use different codes, so subtraction cannot
price the anonymous geometry.

## Reproduce the audit

The [checker](check_transfer242.py) recomputes the wave estimates and
triple scores before loading outcome labels. The [ledger](transfer_audit242.json)
pins the inputs and records the misses. Use the existing Study 242
environment and disk-backed managed Scratch.

~~~bash
bash ../compass_cpu.sh check_transfer242.py --check
bash ../compass_cpu.sh -m unittest -q test_band_audit242 test_gap242 test_arrival242 test_memory242 test_242 test_mera242
~~~

carrier: catalytic_tape
geometry: three-cycle compatibility with the true assignment under interval uncertainty
tape-native loop: reconstruct packet witnesses, extract timing obligations and check restoration in the arrival replay
repro: bash ../compass_cpu.sh check_transfer242.py --check
hardware dependency: none
