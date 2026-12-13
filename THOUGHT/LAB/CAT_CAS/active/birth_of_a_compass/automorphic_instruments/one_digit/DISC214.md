# Does the shape of the uncertainty decide which products work?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh disc214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Supplemental prediction on the frozen choices

After committing the [fold budgets](FOLD214.md), I inspected
the two open primary decisions at the quarter-ppm allowance.
Packet 8 at cutoff 157 has its largest guide discrepancy at
$t=50$ and packet 33 at 163 at $t=20$. Neither is at the folded
site. I have not opened the direct ratios. This follow-up uses
the same fitted product points and primary guide. No change
to [the registered score](TRANSFER214.md).

For a guide $w$ allow each target $T$ in the **closed** disk
$|T-w|\le b|w|$. First take the original uniform target-relative
allowance $|T-w|\le e|T|$ with $e=1/4000000$. Then take
$b=5/10^8$ at the first six sites and the [sealed](t214_budget.json)
$b_{157}$ at the last one. The latter radii are hypotheses
about the guide on this band. Check every site against each mesh.
Report every violated condition. All tests are on the stored binary
product outputs, with the original guide choices unchanged.

For $0<t<1$, a product reading $p$ passes exactly when

$$
|p-T|<t|T|\quad\Longleftrightarrow\quad
|(1-t^2)T-p|<t|p|.
$$

Use $t=10^{-5}$. Disk containment gives universal acceptance.
Disjointness at any site excludes a product. Tangencies count
against strict success. Require a single passing product for
the whole panel of seven readings per packet, or exclusion
of all ten. Also test the original selected product separately.
No assumption of independent physical variation is needed to
infer either decisive answer. For the uniform control, the
target disk has center $w/(1-e^2)$ and radius $e|w|/(1-e^2)$.

I predict **both** uniform open cases really permit opposite
answers in the independent disk model. Exhibit two explicit
vectors per case inside the original allowance, one admitting
some product and the other excluding every product. These are
uncertainty witnesses, not additional automorphic states.
I predict the site-dependent rule settles every emitted packet,
including exclusion on 8 and acceptance on 33, with no reference
violations and no errors. Keep the missing packet and its
supplemental reading separate. A result on the two meshes
cannot prove the assumed radii for an unseen state.

carrier: catalytic_tape
geometry: inclusion and separation of disks of possible gas readings
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh disc214.py --check
hardware dependency: none
