-- SPDX-License-Identifier: Apache-2.0
import TheoryBridge

-- Deliverable 1: Exact Model Audit
#print axioms TheoryBridge.signed_swap_three_shears
#print axioms TheoryBridge.diag_scale_four_shears
#print axioms TheoryBridge.progMat2_det_eq_one
#print axioms TheoryBridge.bare_swap_impossible_char_ne_two
#print axioms TheoryBridge.diag_scale_three_shears_impossible
#print axioms TheoryBridge.nonlinear_cycle_degree_obstruction
#print axioms TheoryBridge.matrix_lift_scalar_identities

-- Deliverable 2: Steel Probe
#print axioms TheoryBridge.affine_passive_degree_bound
#print axioms TheoryBridge.heisenberg_coboundary_deficit
#print axioms TheoryBridge.opus_target_separations

-- Deliverable 3: Complexity Bridge
#print axioms TheoryBridge.williams_am_gm_sqrt_barrier
#print axioms TheoryBridge.williams_weighted_am_gm
#print axioms TheoryBridge.williams_log_factor_lower_bound
#print axioms TheoryBridge.cook_mertz_stack_invariance
#print axioms TheoryBridge.cook_mertz_time_superpoly
#print axioms TheoryBridge.vinciguerra_streaming_register_exp
#print axioms TheoryBridge.r_times_eps_monotone_penalty

-- Non-Vacuity
#print axioms TheoryBridge.NonVacuity.nonvac_diag_scale_mod5
#print axioms TheoryBridge.NonVacuity.nonvac_bare_swap_impossible_mod5
#print axioms TheoryBridge.NonVacuity.nonvac_affine_bound_int_r4
