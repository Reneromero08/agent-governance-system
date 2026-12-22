# Can a learned distinction become the address for a new experiment?

FRAME: readout
OFF-FRAME: local communication on archived binary fields
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_twill.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize new local measurements from observed indistinguishability
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads

Research-Gate: diagnostic preregistration for compass-counterfactual/057

[Plan](../../../../_research/gates/compass-counterfactual/057.plan.json) · [Design and execution can diverge](assay.md) · [Earlier directed pulses](willow.md)

## Challenge

Each of 256 anonymous sites has one bit of local contrast. In a paid step, choose one of two unknown fixed permutations and issue one Boolean program shared by the entire field. Each site transmits a bit computed from its own history. Every site appends the bit it receives. A global planner sees just the histogram of records, with the previous commands. No coordinates, ports per site, routing tables or hidden calibration data. A distinct local record is a distinct address for future actuation. Maximize addressability at eight transmissions. Two independent readers seeing the same field under a change of site labels should construct the same addresses. This is a software readout on finite records.

Use the archived Lab tree at d639f9183b3607d24cc62535157b3a5ddc7ccd29. Take the first 24 distinct contents of at least 512 bytes per list sorted by SHA256 of "twill/" followed by Lab-relative UTF-8 path. Use FORMULA Python and CAT_CAS/active/birth_of_a_compass PNG. Exclude by content all practice and evaluation files in Alloy and Assay using the sealed Assay practice manifest and the four evaluation manifests. For code take 256 consecutive bytes starting at the integer digest modulo size minus 255 (apply modulo to the number of starts). For images use Pillow on white with Alloy's grayscale conversion and bilinear resize directly to 16 by 16. No exclusion for insufficient contrast. Initial bit is strict excess over the lower median for that tile. Lay out row major. Each cell receives from one step to the right or one step down on a periodic square, respectively ports 0 and 1. Control receives neither the layout nor the size of each dimension. Fresh state per tile.

## Discovery

Record bits in chronological order, oldest most significant. For a proposed port, divide receivers by their previous answers on that port. Divide senders by their previous broadcasts on it. The matching bins have the same size n because routing is bijective. Within a bin let u count pairs with identical current records on the receiving side. A proposed mask of weight w in the sender bin separates an expected u times w times (n minus w) divided by choose(n,2) such pairs under a uniform matching. Singleton bins contribute zero. Use exact rational comparison. This conditional model is an inference prior. True spatial routes can violate exchangeability.

For each sender bin choose a subset of whole observed record classes to get closest to half the weight via subset sum. Process numeric records in increasing order, retaining the first construction of each sum, preferring the smaller sum on equal balance. Together the subsets define a new instrument over the observed records. Absent inputs default to zero. Choose the higher predicted separation, ties to port zero. Recompute after each real outcome. No target mask or schedule. The planner, prior, subset compiler and motivation are human supplied.

## Comparisons

Under the identical model optimize all nonzero linear combinations of history bits, then separately optimize only forwarding a single bit. Prefer lower port then smaller positive bit mask for ties. Affine complements are informationally equivalent. Also compare always forwarding the most recent bit to port zero, to port one, or alternating from zero. Breadth first forwards each record bit oldest first on both ports before advancing. Random uses Python Random(57001) restarted per tile, drawing a port then a bit for each sorted observed record with randrange(2). Score the best total over each family. Report all costs and controls. Require 24 fewer final unresolved pairs per family. No speed claim.

## Adversarial reconstruction

Separately allow a privileged planner the true field and every possible relay-only program of eight transmissions. A relay copies any prior bit with optional inversion. The observable partition depends only on the set of offsets reached by adding one unit to an already reached offset. Enumerate every such set, including repeats or a wasted step. A newly measured distinction can be physically necessary even though the chosen implementation has alternatives.

Compute the maximal observable partition after t steps by adjoining both neighbors' complete previous labels at each iteration. Equal labels give a universal obstruction, even with arbitrary Boolean instruments and global design. A difference is witnessed by some path of length at most t. This bounds a single pair and does not imply simultaneous addressability. Require a pair first distinguishable by any method at t that the live policy separates at t. Its senders on the chosen port must themselves first be distinguishable at t minus one and separated then by the actual preceding answer. Require both masks to disagree with every affine Boolean rule on their own observed supports. On the same tile require lower final loss than the omniscient eight-step relay oracle and lower final loss than any two replacement relays after step six retaining all earlier records. The linked choices may occur anywhere. Report their positions separately. This tests individual access, necessity of more than forwarding and use of nonlinear synthesis. It does not establish necessity against every linear program or autonomous invention of a new language.

Conjugate both routes by reversal of site labels and check the live trajectory exactly. Independently replay every decision on the field and verify terminal scores. Seal all traces before privileged audit. One trial with byte replay only. STOP_LOCAL_TUNING at any miss.
