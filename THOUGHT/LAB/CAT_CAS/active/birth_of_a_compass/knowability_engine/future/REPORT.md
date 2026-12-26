# E22 · Can the Compass record first and learn the distinctions later?

Research-Gate: diagnostic theory and frozen arithmetic test. No tuning, promotion or changes to stopped lanes.

[Plan](PLAN.md) · [Proof and stability bounds](LAW.md) · [Packet scores](grades.json) · [Arithmetic audit](audit.json) · [Replay](replay.sh)

**Yes, for every bounded linear question about a mixture of these calibrated waves.** The recorder received neither field assignments nor prime profiles. We froze 756 records, then supplied the questions. All 802,872 numerical evaluations met the specified absolute tolerance of $1/8192$. The full-input solver also passed all of them. The gain is the ability to discard the original samples and answer later from a bounded record.

![Cumulative sign rank and a recovered prime distinction](future.png)

## The example that mattered

Take panel B, modes 121 and 141 in the field of discriminant $-3191$. At their admissible calibration centers the [E21 recorder](../common_record/REPORT.md) gives exactly the same five numbers. The answers at prime 5843 are nearly opposite.

| Mode | Normalized response $a_{5843}/2$ | Sign |
|---|---:|---|
| 121 | +0.99585684 | Positive |
| 141 | −0.99896367 | Negative |

A decoder receiving the same record for both modes must make an error of at least 0.99741 on one of them. E22 kept them distinct. This example is the largest such separation in B, selected retrospectively. In A the analogous pair is 77 and 96 at prime 6287.

The complete census matters more. At least one of the 256 primes separates **every one of the 2,870 same-field pairs** that E21 could merge. Even the sign labels separate all of them. Across all 16,191 pairs within the two panels, no two pure modes had the same sign profile. Distinct pure modes alone would still leave open the possibility of identical mixtures. We checked that stronger question by rank and a quantitative inverse.

## What the primes reveal together

For a chosen prime, divide the modes into those with negative, zero and positive coefficients. Ask for the total mixture weight in each group. This differs from asking for the sign of the mixed coefficient. The latter can be unstable near zero.

For these unramified primes, zero occurs on whole inert fields. Split fields have odd class order and no zero cosine. Given the field masses, the zero mass is therefore known. The other two masses add to one minus the zero mass. **One prime can add at most one independent coordinate.** In 506 of 512 panel–prime combinations it adds exactly one to the field totals in isolation. The other six add none. [The audit](audit22.py) compared E21's overlap-component formula with a direct integer rank in every case.

What happens if we keep asking new primes? The following [retrospective census](growth.py) takes the sealed primes in ascending order, always retaining the field rows. Ranks exclude the already known normalization.

| Exact linear dimension | A · 105 modes | B · 147 modes |
|---|---:|---:|
| Six field masses alone | 5 | 5 |
| After the first 100 prime groupings | 101 | 104 |
| Independent additions over the full list | 99 | 141 |
| First prefix reaching full dimension | 167, ending at 5527 | 214, ending at 5923 |
| Final dimension | **104** | **146** |

The full sign bank can even dispense with the field queries. Taken separately, the 256 prime coefficients and the 768 sign-sector masses each span the entire space of questions about the weights, modulo normalization. The [inverse certificates](spans.json) establish this using actual arithmetic bounds. A continuous recorder with even one fewer real coordinate must admit two mixtures with disjoint supports that give the same record. On the larger panel some normalized prime question then forces an error at least **25.8 times** tolerance. The corresponding lower bound in A is 94.3 times. See the [dimension proof](LAW.md) for the topological argument and the distinction between continuous dimensions and digital bits.

**The invariant is the variation left inside a record.** For any two mixtures that the recorder merges, the most revealing question assigns opposite signs wherever their weights differ. Its answer gap is their total absolute weight difference. A recorder protects unknown future questions by bounding that difference across the entire set of possible explanations. In this experiment even the much narrower language of prime questions exposes every independent direction. The support of a single wave and the recoverability of an arbitrary mixture are separate issues.

## How we made the record

1. Reuse [E20's enclosed critical-line table](../entropy/REPORT.md). The writer sees anonymous columns in a stable order, 80 complex values per column at $1/2+it$ with $t$ from 104 down to 25. Columns are class-character L-functions. A packet is a normalized nonnegative mixture. It need not itself have an Euler product.
2. [Fit an affine inverse](writer.py) to the individual mode indicators. A human supplied the linear inverse and coding strategy. The Compass fitted the rows, bounded their joint uncertainty and chose a denominator from the requested tolerance. It does not need to discover which columns are related. It does need the columns and their binding across heights.
3. Accumulate weighted sums using both components of each reading. Infer the last weight by normalization, clip negative entries and normalize. Round to integer counts with a fixed total and encode their arrangement as one integer. The [late reader](late.py) receives the rank, panel and public format. It has no access to the original packet in its calculation.
4. Only then supply the arithmetic interpretation and the new question table. Every answer becomes a weighted sum. The integer rank preserves an approximate mixture. Once that mixture is known, the future reader can ask any bounded linear question for which it supplies a correctly bound table of mode responses.

| Payload and precision | A | B |
|---|---:|---:|
| Noise and fit bound before packing | $6.950\times10^{-7}$ | $3.432\times10^{-6}$ |
| Integer denominator | 432,543 | 619,527 |
| Worst observed error over all signed contrasts | $6.555\times10^{-5}$ | $6.323\times10^{-5}$ |
| Uniform upper bound including packing, rounded up | 0.000122070190 | 0.000122070211 |
| Tolerance | 0.0001220703125 | 0.0001220703125 |
| Plain fixed-width counts, last inferred | 1,976 bits | 2,920 bits |
| Packed binary capacity | **1,396 bits** | **1,966 bits** |
| Lower bound for every bounded signed contrast | 1,253 bits | 1,757 bits |
| Distance above the lower bound | 143 bits | 209 bits |

The upper bounds have little slack because we chose the smallest integer denominator meeting a sufficient inequality. The [finite-bit lower bound](LAW.md) uses the volume of a simplex and its difference body. It applies to any fixed-width code with no packet-dependent side channel. It does not prove optimality. E21 used only 130 output bits per packet and answered its original field queries successfully.

## Controls at equal acquisition

Each panel includes every pure mode at its center, then two fresh positive mixtures at every support size from one to the full panel. Their supports and weights are independent of the field map. Both components of each blend were perturbed. [Scoring](score.py) checked the disk condition including enclosure uncertainty, input census, code, question digest and each answer. All queries apply to every packet, with no abstentions or excluded mixed supports. These are repeated measurements on 756 packets, not 802,872 independent trials.

| Absolute error below $1/8192$ | Evaluations | E22 | Unpacked inverse | E21 with field means | E22 with shifted IDs |
|---|---:|---:|---:|---:|---:|
| Field masses | 4,536 | 4,536 | 4,536 | 4,536 | 1,170 |
| New signed contrasts | 24,192 | 24,192 | 24,192 | 28 | 4,231 |
| Prime coefficients divided by two | 193,536 | 193,536 | 193,536 | 35,406 | 20,921 |
| Masses grouped by coefficient sign | 580,608 | 580,608 | 580,608 | 264,486 | 132,321 |
| **Total** | **802,872** | **802,872** | **802,872** | **304,456** | **158,643** |

E22 gained 498,416 correct answers and lost zero relative to the simple field-mean decoder. The mean is one explicit baseline. Only the collision witnesses establish impossibility for every decoder of that record. Compared with the unpacked inverse, E22 gained and lost zero passes. The unquantized estimates were more accurate. Deliberately cycling the weights by one anonymous ID caused 644,229 failures. Identity remains essential. No tolerance comparison straddled the arithmetic enclosure.

## Where the arithmetic came from

The first 256 primes above 4096 run from 4099 to 6301. The [late table](reveal.py) counts representations of each prime by reduced binary quadratic forms and applies the class-character weights used by the calibration. A second [calculation](audit22.py) constructs forms with first coefficient $p$ from roots of $b^2\equiv-D\bmod 4p$ for the absolute discriminant $D$. It reduces the forms, finds their position $j$ on the folded class cycle and checks the character phase $\cos(2\pi k j/h)$ for mode $k$ of order parameter $h$. All 64,512 normalized coefficients agreed within one unit at scale $2^{62}$. The methods share class order, the split-prime action, the identity key and the ball arithmetic library. They do not use the unknown mixture for table generation.

These were new arithmetic questions on existing columns. A late reader is given the mode responses. This experiment tests which weights need to survive so that new responses can be combined. It **does not infer an unknown Euler factor without the mode dictionary**. No new spectral band or independent population was acquired.

## Exposure and cost

- Plan `7c9038dd4` preceded the writer. [Records](records.json), full comparison data and recipes were sealed in `fddf37eb9`. The [question generator](reveal.py) checks the recording digest before use. The prime range was prespecified. The additional 32 signed vectors per panel come from that digest and are deterministic. [Answers](answers.json) and tables were sealed in `5be750755` before grading. The files are separated by code and chronology in a shared local checkout. No external custodian enforced secrecy.
- Calibration reused 20,160 complex table entries. Earlier E20 work used 6,048 additional entries for grouping, which the E22 writer never reads. Packet acquisition cost 60,480 complex samples, shared by the controls. The two inverse tables use 104 and 146 rows of 161 integer coefficients with 56 fractional bits. Per packet this costs 16,640 or 23,360 weighted component updates plus biases. The signed sums require up to 131 or 133 bits by the saved bound. The counting, ordering and large-integer coding work is additional. Payload excludes the panel tag, calibration, reader, working space and later arithmetic tables. The JSON receipts are not packed files. No speed, energy or acquisition saving was measured.
- Three Sol reviews covered topological obstruction, rounding and late arithmetic controls. The Lab [safe forgetting card](../../../../../_refactor/handoffs/KBQA-20261226091410.md) and the AGS graph link to [restoration](../../../riemann_holtz_2612/observer_minimum/FUSE.md) motivated separating the retained information from implementation cost. The [graph review](../../../../../_refactor/handoffs/GRAPH-20261226090951.md) called for matched gains and losses. The [E21 handoff](../../../../../_refactor/handoffs/PRIMONSWARM-20261226090754.md) proposed checking the overlap formula. No OpenCode was used.
- Run `bash replay.sh` in this directory. The Lab environment uses NumPy, python-flint, matplotlib and Lean via FormalGen. Set `RECORD_PYTHON` for an equivalent environment. Floating-point fit and rendering versions may affect byte-identical replay. [FormalGen](kernel.json) checked six [Lean implications](Future.lean). The [mathematical note](LAW.md) distinguishes those from the external theorems and integer certificates.

## The next distinction

The most consequential assumption left is the later dictionary. Can anonymous critical-line calibration alone predict a new prime-response row when its arithmetic identity and target coefficients stay hidden? A clean test would seal predictions before unveiling any field key or target row and compare against a matched solver with that key. The present recorder already shows how errors would propagate. For response error at most $\delta$ on each mode, the extra error on a normalized mixture is at most $\delta$.
