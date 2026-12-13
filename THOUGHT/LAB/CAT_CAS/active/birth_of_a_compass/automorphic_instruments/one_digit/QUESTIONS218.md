# Which wave readings would settle the three open decisions?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reach218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This is a retrospective follow-up. The [forecast](t218_reach.json)
left exactly three endpoint decisions open. An initial direct
calculation found successes at packet 2 with 137 and packet 7
with 139, and a failure at packet 12 with 163. In the last
case the $t=5$ and $t=100$ readings impose opposing bounds
separated by about .0021. I have seen the active guide sites.
There is no new holdout credit here. Preserve all three original
abstentions in the guide score.

Define one question as disclosing both recorded target values
at one of the seven sites. Other targets may vary independently
within the original site disks. Earlier fitted weights and
the allowed range of the last weight remain fixed as in
[the intervention](REACH218.md). The question is whether
some last weight works. It may depend on the target vector.

* Test the empty set, the full set and every other subset of
  the seven questions. Keep both exact constraints at disclosed
  sites. Use smaller and larger tolerances for undisclosed
  sites. A common pass or a universal exclusion is decisive.
* For each unresolved subset try to find two target vectors
  giving opposite answers. The recorded targets supply one.
  Try moving the undisclosed targets inside their disks toward
  or away from the product evaluated at a trial weight. Test
  the actual rational proposals against the original radii
  and recheck every single-site or paired exclusion. A search
  failure cannot certify that the reading is unnecessary.
* Propagate valid conclusions only by set inclusion. Keep
  residual gaps open. Report smallest sufficient subsets,
  largest ambiguous subsets, the number of each outcome,
  whether exactly the displayed questions are necessary,
  and any failure of the guide premise. Count disclosures
  on the recorded answers. This is not the worst-case
  complexity of an adaptive interrogation.

My first guess is to ask for the $t=100$ reading in each
case. I expect at least one case to require it. I expect
that one disclosure to be insufficient for packet 12 and
the pair $t=5,100$ to suffice. I expect genuine ambiguity
at zero disclosures on all three endpoints. The alternative
targets are points in a mathematical uncertainty set.
They may not come from any Maass form.

carrier: catalytic_tape
geometry: minimal disclosed site sets for intersection of seven local intervals
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh reach218.py --check
hardware dependency: none
