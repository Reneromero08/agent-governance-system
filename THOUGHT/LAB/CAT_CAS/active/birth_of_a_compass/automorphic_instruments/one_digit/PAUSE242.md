# Study 242 paused before grading

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh forecast242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements

Raúl requested a pause. The [protocol](SPATIAL_PLAN242.md) and 33
spectral candidates were frozen in `e7e8d45d3`. The [spatial packets](sample242.json)
and [forecast digests](forecast242.json) were committed in `219f7e20f`
before new angular readings. Both spatial reconstructions rounded
to identical packets. Each of the 31 rules per panel has its own full
score digest, thresholds and warning-set digests.

[Gas acquisition](gas242.json) finished for all 66 new lifts, each with
16 base readings and two for probe 7. Shape and all 16 source digests
checked. File SHA-256 is
`de6a72930b7250a522c7f927e19397e180b347f40ba30d1a96fe5a50cb503082`.
The independent cosine run was interrupted for the pause. Its first
two candidates reported widths, but it writes only on completion.
It produced no reference file. There is no active job to resume.

**No outcome has been scored.** Keep the warnings frozen. On resume
run the independent cosine check from the start, then validate the
bounds and score the two panels. From this folder with the managed
disk Scratch launcher and the dependencies of [241](BUY241.md), run

~~~bash
set -e
bash ../compass_cpu.sh forecast242.py --check
bash ../compass_cpu.sh companion242.py --write
bash ../compass_cpu.sh screen242.py --write
bash ../compass_cpu.sh grade242.py --write
~~~

The sample and gas generators also support `--check`. Use it for
existing records. The new screening code passed a rehearsal on the
241 mixed panels. The grading script is untested on fresh outcomes.
Finish the lowest-mode control, error checks and applicable proofs
before reporting a result or updating the Canon. No claim about the
success of signed wave geometry follows from this checkpoint.

carrier: catalytic_tape
geometry: spatial Gram rankings before acquisition of independent reference boxes
tape-native loop: verify stored inputs and regenerate warning digests
repro: bash ../compass_cpu.sh forecast242.py --check
hardware dependency: none
