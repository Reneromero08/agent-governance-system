# Unseen test on 194–196

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Questions fixed before inspecting the band

Can the [moving window](MOVING.md) replace an entire wide
search on a fresh population? Can [exhausting the local
step](boundary.json) warn us that we chose the wrong solution?
And can the inferred prime weights predict what a sensor would
say about the real-axis [gas](PRIME_BUDGET.md)?

1. Search the full interval $194 \le r < 196$ with the two
   [matrix pencils](MATRIX.md), preserving projections, meshes,
   residual checks and pairing. Also translate the [earlier
   scalar scan](reference192.py) by two. Reuse the two
   collocation grids for both methods. Keep every paired
   solution from either procedure. On overlap within .000001
   in parameter use the matrix version. Flag ambiguous pairings
   and coefficient differences over .00001. Keep rejects,
   duplicates and all differences for inspection. Predict at
   least ten admissions, with the matrix method covering every
   scalar admission. This numerical catalogue has no guarantee
   of completeness.
2. Give each reader only shuffled packets of twelve labeled
   coefficients through 37 rounded to six places. Freeze the
   estimates and first three zeros before making the independent
   waves. No training on new states, state IDs, true parameters,
   band floor or additional purchases. Report all disagreements
   of the two grids on input rounding. Grade against the second
   grid. Keep disagreements in the denominator.
3. Search from 8 to 196 in steps of .25 with the same local
   minimizations and endpoint checks as before. At each trial
   the moving method uses half-width $\lceil 8r\rceil/8+30$.
   Thus the common full width for this comparison is ±226.
   Use ±226 for both final local corrections within .01, then
   predict 41, 43, 47. Use the same fixed 17 reflection sites
   relative to the turning point of 41. The fixed control
   uses ±226 throughout. For each search record actual
   site-frequency products including all refinements. Report
   both the paired cost at identical trials and separate totals.
   Keep the ±192 original with ±224 local correction as a
   third, diagnostic control. Do no restarts and retain every
   raw estimate. Only the finite wave uses clipping to ±2.
4. Keep the [separate mesh for comparison triples](compare190.py),
   the upper cutoff .03 in maximum norm, reciprocal unique
   nearest matches and the sealed graph before isolating
   fourths. Use the same two independent PARI/GP integrations
   through term 47. Both must have four positive ordered zeros,
   agree to .000001, and agree with comparison triples to better
   than .001. Keep any reference faults visible. The integer
   count audit applies to each stored finite reconstruction.
   Score every short list as a failure on the absent tasks.
5. Predict both full-width and moving methods get all states end
   to end. Each must recover all three raw weights within .01,
   match the correct state and pass the independent fourth at
   .001. Predict moving also reaches .003 at 47 on every case,
   and saves at least 40% of initial grid products and 35% over
   all global trials compared with full width. These are counts
   of products, independent of elapsed time.
6. On the diagnostic control predict the union of the classical
   Hecke violation and a local move of at least .00999999 flags
   every .01 weight miss with zero false alarms. Compare with
   defect above .000001, the Hecke check alone, and their union.
   Report each detector on all three methods. Record a lack of
   misses as an untested sensitivity.
7. Before looking at labels, use the raw moving forecast at 41
   to name one of twelve equal intervals of the classical range
   $[-42/\sqrt{41},42/\sqrt{41}]$. Put internal boundaries
   in the interval on the right. An inadmissible value fails.
   Also report a set of all intervals intersecting the prediction
   ±.01. Predict the single answer is correct everywhere and
   check both grids separately. Score each ambiguity. An inferred
   interval is a hypothesis. The [guarantee for a measured
   message](reply_budget.json) assumes the message is correct.

Separate the score for each prediction. Subsequent changes,
including investigations of reference failures, get their own
records. This tests the supplied Maass model in the laboratory.

carrier: catalytic_tape
geometry: effects of a moving integration window on a blind search
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score194.py --check
hardware dependency: none
