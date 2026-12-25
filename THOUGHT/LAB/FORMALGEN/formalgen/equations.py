"""Closed rational arithmetic shared by record checks and transfer witnesses.

Only assignments to declared fields are executable. Text, unknown calls, unsupported
operators and references to quantities outside the record stay unproved.
No model text is executed as Python or interpolated into Lean.
"""
from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from .abc_bridge import abc01_coherent_liouville, cw08_batched_b3
from .boundaries import clock_projection, first_law, observer, planck_area, readout
from .bridges import cavity, regime, rescue, screen, select_axis, wave
from .cache_points import thickness, timing
from .compass import Observation, observation
from .costs import PointResult, energy_ledger, memory_cost
from .custody import attest, borrow, handback, xor_point
from .dynamics import cascade, cft_fit, full_control, lattice_cone
from .holtz import contour, cutoff, mellin, twist, volume, winding
from .wall_bridge import (
    cw01_relay,
    cw02_dihedral,
    cw03_quotient,
    cw04_adaptive,
    cw05_finite,
    cw05_tradeoff,
    cw06_universal,
    cw07_adversary,
)
from .schema import MechanismRecord, MorphismSpec, ObjectSpec
from .typing_and_feasibility import point_in_domain, rational

Point = dict[str, Fraction]
Environment = dict[str | tuple[str, str], Fraction]

# The original FORMULA record is receipt-bound. Bind the graph proof to that
# exact record, including its topology, capacities, assumptions and endpoints.
_Q57_RECORD = "01287222e4b771b9f2ae5b124afde95c99f92472d5c4ca4b084f60ba68d2b756"
_EH11_RECORD = "e765e84cc37a7e2e27d126b88f4f2557c3048444824d32411d751e86e1fa035f"
_EH12_RECORD = "666e586b8f6fbfc48554e3d8e35a8cd03bfc845b9f613a12902bc2669710e702"
_EH13_RECORD = "4f3716d64a92fe54960b0ee6de441a95687682368f6592d23132eb174a9ab1d7"


@dataclass(frozen=True)
class _FiniteLaw:
    """A trusted translation paired with a Lean predicate on every input and output."""

    predicate: str
    expression: str | Callable[[Point, Point], PointResult | None]
    declared_input_only: bool = True
    assumptions: tuple[str, ...] = ()


@dataclass(frozen=True)
class _FiniteModel:
    digest: str
    source: str
    laws: dict[str, _FiniteLaw]
    needs_ln2: bool = False
    dependencies: tuple[str, ...] = ()
    auxiliary_inputs: tuple[str, ...] = ()


# The record hash fixes the ordered fields, parameters and hypotheses.
# Neither Lean source paths nor predicate names come from the JSON.
_EXP_ASSUMPTION = "Use the alternating-series bound for exp(-x) at 0 ≤ x ≤ 3 with partial sums 22 and 23."
_FINITE_MODELS = {
    "q07_multiscale": _FiniteModel(
        "4120d0a60bd5f6692fbe972f90dd54e998905588a2bdc817858d6f6953854609",
        "DirectSumPoint.lean",
        {"spectral_direct_sum_pr_composition": _FiniteLaw(
            "q07DirectSum",
            "composed_df = fragment_df_a + fragment_df_b; composed_survival_factor = coherence_sigma ** out.composed_df",
            assumptions=("Two orthogonal rank-one modes with equal unit variance in dimension 32.",),
        )},
    ),
    "formula_df_alpha_screen": _FiniteModel(
        "c927dc799ff0ba152c2ab19257b8bcf141dc37b5bef1bae87e69fae659515ea4", "BridgePoints.lean",
        {"df_alpha_negative_control": _FiniteLaw(
            "q49Sample", screen,
        )},
    ),
    "cat_chat_phase_selector": _FiniteModel(
        "ee2bc74ed8ec4d99ad7fe72a5257100cb6c7d41820f32cfae1f80d00ba14649c", "BridgePoints.lean",
        {"select_contextual_relation_axis": _FiniteLaw(
            "axisSample", select_axis,
        )},
    ),
    "holo_phase_cavity": _FiniteModel(
        "7315afc25fe61179b092b730edc04816a1835303bd1ef775d7356220f2400ba8", "BridgePoints.lean",
        {"cavity_eigenmode_sieve": _FiniteLaw(
            "cavitySample", cavity, declared_input_only=False,
            assumptions=(_EXP_ASSUMPTION,),
        )},
    ),
    "agents_lilq_context_rescue": _FiniteModel(
        "6809c90a2f2d8fcd2fbf215549abc0f83b15ca06086398fc48b7a2663e45be8d", "BridgePoints.lean",
        {"lilq_context_rescue_transition": _FiniteLaw(
            "rescueSample", rescue,
        )},
    ),
    "formula_meaning_wave_speed": _FiniteModel(
        "cbdbfc7dde9e7a8aef32f72009160909c4c1ac5ebbc746d1dc7fb47c8766c245", "BridgePoints.lean",
        {"semiotic_dispersion_law": _FiniteLaw(
            "waveSample", wave, declared_input_only=False,
            assumptions=(_EXP_ASSUMPTION,),
        )},
    ),
    "agents_market_shift_regime": _FiniteModel(
        "94b94ae30ce436eb925aa65a0ca0ba9302c30cf66ef82cc593a1d100b368e40f", "BridgePoints.lean",
        {"paradigm_shift_detector": _FiniteLaw(
            "shiftSample", regime, declared_input_only=False,
            assumptions=(_EXP_ASSUMPTION,),
        )},
    ),
    "cat_cas_xor_tape": _FiniteModel(
        "ae92746ab97d2fc7d1b6cfb1e30852e3576bdaf39ab876c098d8b03fa0e49dfc", "CustodyPoints.lean",
        {"xor_tape_involution": _FiniteLaw("custodyXor", xor_point)},
    ),
    "example_cat_cas_xor_tape_json": _FiniteModel(
        "d3faa4bfcd7dee1397c98395f4f771cb3e8ad53f2adaee3037e709ad1805b0cb", "CustodyPoints.lean",
        {"xor_tape_involution": _FiniteLaw("custodyXor", xor_point)},
    ),
    "holo_borrow_return": _FiniteModel(
        "f14b0f12238b066fcab19f88954dc42334008b10984559cad50fa33a6dfc54c3", "CustodyPoints.lean",
        {
            "holo_borrow_weights": _FiniteLaw("custodyBorrow", borrow),
            "holo_return_weights": _FiniteLaw("custodyReturn", handback),
            "holo_borrow_compute_return": _FiniteLaw("custodyFused", handback),
        },
        auxiliary_inputs=("borrow_fraction",),
    ),
    "cat_chat_bundle_attest": _FiniteModel(
        "9d91eff30aae655157eb6708f71d9c621c632e849ba91d7aa40ce09ef3001328", "CustodyPoints.lean",
        {"attest_conversation_bundle": _FiniteLaw(
            "custodyBundle", attest, declared_input_only=False,
            assumptions=("Ed25519 and SHA-256 are checked by replay. Lean checks the exact digest transfers.",),
        )},
        auxiliary_inputs=("message_count",),
    ),
    "cat_cas_rh01_theta_volume_and_cutoffs": _FiniteModel(
        "14e207a09598c444ed7cd5b83b4fc1f272795f558a211c680848f1ffc834d242", "HoltzPoint.lean",
        {
            "adelic_volume_comparison": _FiniteLaw(
                "rhVolume", volume,
                assumptions=("The minimum slack and floating residuals come from the RH-01 trials.",),
            ),
            "finite_place_theta_estimate_A": _FiniteLaw("rhCutoff", cutoff),
        },
    ),
    "cat_cas_rh02_fourth_power_mellin_quadrature": _FiniteModel(
        "a7e4fef0c6d25004af91b44ceb2319a85638f617d98195deb80f08cbd16dc2f1", "HoltzPoint.lean",
        {"fourth_power_mellin_quadrature": _FiniteLaw(
            "rhMellin", mellin,
            assumptions=("Q and M are the RH-02 synthetic pole measurements at s - beta = 1e-5.",),
        )},
    ),
    "cat_cas_rh03_quadratic_large_sieve_twist": _FiniteModel(
        "facb3f1f2c62582f669fd80f7fbc700d85b91ff059e44a4862630eb6ae8fcda0", "HoltzPoint.lean",
        {"heath_brown_quadratic_twist": _FiniteLaw(
            "rhTwist", twist,
            assumptions=("The 191 twist samples and their four measured moments are empirical inputs.",),
        )},
    ),
    "cat_cas_rh04_landau_rh_to_eh02_bridge": _FiniteModel(
        "c16600b782153afe13847cde8b05b7f55392390d8914acb5f36abc902ff2072e", "HoltzPoint.lean",
        {"landau_rh_to_eh02_bridge": _FiniteLaw(
            "rhContour", contour,
            assumptions=("The three RH-04 measured contour pairs are inputs. Only five residue signs are tested.",),
        )},
    ),
    "cat_cas_eh02_zero_puncture_functor": _FiniteModel(
        "0a1c6af18200b2c01d0dc1cb9c24e59212aaae8dd8644214cc651a174560ef7c", "HoltzPoint.lean",
        {
            "punctured_winding_map": _FiniteLaw(
                "eh02Winding", winding, declared_input_only=False,
                assumptions=("The turn gap 2π lies between 6.283185307179586 and 6.283185307179587.",),
            ),
            "bounded_noise_perturbation": _FiniteLaw(
                "eh02Contract", "perturbed_phase_rad = total_phase_rad; puncture_radius_post = 4 * puncture_radius / 5",
            ),
            "perturbed_winding_map": _FiniteLaw("eh02Winding", winding),
        },
    ),
    "cat_cas_grok_boundary_catalysis_screen": _FiniteModel(
        "79b2bece748389e350de0e0dd1d7d2f7101ec1e1af75964076e0259e23ec9612",
        "ObserverPoint.lean",
        {
            "quantum_catalytic_observer_embedding": _FiniteLaw(
                "observerPoint", observer, declared_input_only=False,
                assumptions=("EH-04 supplies the four-qubit Bell boundary independently of the six-bit tape.",),
            ),
            "boundary_readout_thermo_split": _FiniteLaw(
                "readoutPoint", readout, declared_input_only=False,
                assumptions=("Winding survival is the empirical EH-02 fraction across three noise levels.",),
            ),
        },
        dependencies=("EntropyPoints.lean", "ClockPoint.lean", "CostPoints.lean"),
        auxiliary_inputs=("S_A_given_B_bits",),
    ),
    "cat_cas_eh01_dual_regime_entropy": _FiniteModel(
        "8e1628cfd2e48136ba84226d3f229c56740b5ecda576393ba6df2de6fa4ff634",
        "EntropyPoints.lean",
        {"dual_regime_entropy_law": _FiniteLaw(
            "eh01Point",
            "H_min_post_bits = H_min_tape_bits; I_ox_post = I_ox_bits; n_eff_ratio_post = 1; "
            "bad_weight_post = 2 ^ clean_qubits_S / 2 ^ H_min_tape_bits",
        )},
    ),
    "cat_cas_eh03_catalytic_resource_theory": _FiniteModel(
        "7dddbbd80edc2d97fef2db63107419a2ab223bd8e25177db15a3a6096c0f569d",
        "EntropyPoints.lean",
        {"free_catalytic_operation": _FiniteLaw(
            "eh03Point",
            "I_ox_post = I_ox_pre; H_min_post = H_min_pre; carrier_disturbance = 0",
        )},
    ),
    "cat_cas_eh04_entanglement_boundary": _FiniteModel(
        "b6b64c6dbac4a9a7d966c18f22954d258c2edc5733247a6eeb16c2fec2188d03",
        "EntropyPoints.lean",
        {"partial_trace_boundary_projection": _FiniteLaw(
            "eh04Point",
            "S_A_bits = S_B_bits; S_A_given_B_bits = S_AB_bits - S_B_bits; H_min_A_bits = boundary_qubits_k",
        )},
    ),
    "cat_cas_eh05_landauer_si_bridge": _FiniteModel(
        "4b2aaee1278db8f32e65e966288c7ab68abf7e95a6b7a3671abe065c3ccd8d56",
        "CostPoints.lean",
        {"si_landauer_energy_bridge": _FiniteLaw(
            "eh05Point", lambda src, _: energy_ledger(src), declared_input_only=False,
        )},
    ),
    "cat_cas_eh06_operational_arrow": _FiniteModel(
        "d75abd0bf53321ccd6ffa059d1e71ec8dfad57c3f498c164f6a5c1e9a57e8817",
        "BathPoint.lean",
        {"partial_inverse_bath_control": _FiniteLaw(
            "eh06Point", full_control, declared_input_only=False,
            assumptions=("The initial system and bath form a pure product state, as in the control sweep.",),
        )},
    ),
    "cat_cas_eh07_catalytic_clock": _FiniteModel(
        "b43a51117ebf7c39b60c68e891ce1e216f1b675573e3a321828fd212b0cc49bf",
        "ClockPoint.lean",
        {"page_wootters_clock_projection": _FiniteLaw(
            "eh07Point", clock_projection, declared_input_only=False,
            assumptions=(
                "The uniform eight-tick history has unit sequential states and orthogonal clock labels.",
                "A reset or query cost uses the full measured clock record only if it is erased or queried.",
            ),
        ),
         "commuting_e14_timeless_loop": _FiniteLaw(
             "eh07Loop", "record_disturbance = 0; S_record_pre_bits = 0",
             assumptions=("The external record starts in the pure zero label and each internal gate acts as identity on it.",),
         ),
         "noncommuting_record_tick": _FiniteLaw(
             "eh07Write", "evolution_fidelity = 1; S_record_prefix_bits = 3",
             assumptions=("The completed uniform history writes all eight orthogonal labels.",),
         )},
    ),
    "cat_cas_eh08_dimensionless_formula": _FiniteModel(
        "ca8414449bef906a14f06991544a4b19620e9f1d799ab69b37bac5329ae16b0b",
        "CascadePoint.lean",
        {"dimensionless_cascade_map": _FiniteLaw("eh08Point", cascade, declared_input_only=False)},
    ),
    "cat_cas_eh09_silicon_cache_null": _FiniteModel(
        "15a1e81a04a8b25db89b6f73f8e283ebed5600cc7ebe15732f81d1a4dd4bdd0c", "CachePoints.lean",
        {"cache_tier_clt_timing_map": _FiniteLaw(
            "eh09Timing", timing, declared_input_only=False,
            assumptions=("Ryzen medians and restoration counts are the archived 14-size sweep.",),
        )},
    ),
    "cat_cas_eh09b_phenom_cross_cache": _FiniteModel(
        "23035f59ecb642c2899701d994a822dff2d430922fa0ad26256fc34252577548", "CachePoints.lean",
        {"phenom_k10_cache_tier_map": _FiniteLaw(
            "eh09Thickness", thickness, declared_input_only=False,
            assumptions=("Phenom thickness uses 12 archived sizes. The tape and key each occupy half the working set.",),
        )},
    ),
    "cat_cas_eh10_runtime_readout_decoupling": _FiniteModel(
        "d2d998d176a9bf534da894fb1c5b83401377ca6f2b71ba2ea333f04552d05dc5",
        "RuntimePoint.lean",
        {
            # The direct route never reads the tape. Only the borrowed route
            # has a four-bit entropy assumption in the sealed record.
            "standalone_fine_bulk_evolution": _FiniteLaw(
                "eh10Standalone", "runtime_fid_ok = 1; query_bits = 1", declared_input_only=False,
            ),
            "catalytic_dirty_tape_fine_runtime": _FiniteLaw(
                "eh10Borrowed", "fine_corr_fid = 1; macro_invariant_out = 1",
            ),
            "macro_invariant_boundary_query": _FiniteLaw(
                "eh10Query", "runtime_fid_ok = fine_corr_fid; query_bits = macro_invariant_out",
            ),
        },
    ),
    "cat_cas_eh11_holographic_rt_geometry": _FiniteModel(
        _EH11_RECORD, "ErasurePoint.lean",
        {"planck_area_rt_bridge": _FiniteLaw("eh11Point", planck_area, declared_input_only=False)},
        needs_ln2=True,
    ),
    "cat_cas_eh12_lieb_robinson_light_cone": _FiniteModel(
        _EH12_RECORD, "ConePoint.lean",
        {"local_unitary_causal_propagation": _FiniteLaw(
            "eh12Point", lattice_cone, declared_input_only=False,
            assumptions=("The measured arrival times, early signals and entropy differences are inputs.",),
        )},
    ),
    "cat_cas_eh13_entanglement_first_law": _FiniteModel(
        _EH13_RECORD, "FirstLawPoint.lean",
        {"modular_first_law_map": _FiniteLaw("eh13Point", first_law, declared_input_only=False)},
        needs_ln2=True,
    ),
    "cat_cas_eh14_critical_cft_lorentz": _FiniteModel(
        "1f60f6cac20f07f18392a30e0e945d9562cb383fa0e27f74e4a582340b8d570c",
        "CftPoint.lean",
        {"peschel_cft_continuum_map": _FiniteLaw(
            "eh14Point", cft_fit, declared_input_only=False,
            assumptions=("Inputs are the measured ten entropy and fifteen hopping pairs from the 256-site run.",),
        )},
    ),
    "cat_cas_eh15_memory_and_cost_dominance": _FiniteModel(
        "389397711f35df95ecc293835424cc70eaed697c22b146c9f49bcec04f4eb229",
        "CostPoints.lean",
        {"memory_and_asymptotic_cost_map": _FiniteLaw(
            "eh15Point", lambda src, _: memory_cost(src), declared_input_only=False,
        )},
    ),
    "cat_cas_cw01_nonlinear_s5_palindrome_relay": _FiniteModel(
        "e4de44904c15fab04f78fba3a142e6743256242a9d035dbed6f0376e971b674a",
        "WallBridgePoints.lean",
        {"lift_palindrome_relay_to_nonlinear_s5": _FiniteLaw(
            "cw01Relay", cw01_relay,
            assumptions=(
                "The 8-gate FMGMFMGM and 18-gate nested dirty GF(2) identities are kernel-verified across all 64 states.",
                "The 4-pass S_5 commutator max rate 4/25 is the empirical CW-01 sweep observation.",
            ),
        )},
    ),
    "cat_cas_cw02_dihedral_commutator_audit": _FiniteModel(
        "c2b321b92b3b55012d15d80ac401d3b16ef351808c258b667f594b3d697865b7",
        "WallBridgePoints.lean",
        {"dihedral_commutator_access_audit": _FiniteLaw(
            "cw02Dihedral", cw02_dihedral, declared_input_only=False,
            assumptions=(
                "The commutator equivalence [T_a, tau] = 0 <=> 2a = 0 mod N and trial counts are kernel-verified across all 7 moduli.",
            ),
        )},
    ),
    "cat_cas_cw03_wall2_quotient_killcheck": _FiniteModel(
        "68e97c7979466e64372376c3e9844202a1581fe817aa0d2fcd46c77862856af0",
        "WallBridgePoints.lean",
        {"audit_wall2_quotient_saturation": _FiniteLaw(
            "cw03Quotient", cw03_quotient, declared_input_only=False,
            assumptions=(
                "Quotient saturation ratios (120/120, 39/39) and abelian collapse 1/64 come from the CW-03 core_wall2_harness sweep.",
            ),
        )},
    ),
    "cat_cas_cw04_adaptive_catalytic_separations": _FiniteModel(
        "aa86d0831211c7e7ed09e94e3cfe05d23a308de9144b7a1c11c674180782ce81",
        "WallBridgePoints.lean",
        {"audit_adaptive_catalytic_separations": _FiniteLaw(
            "cw04Adaptive", cw04_adaptive, declared_input_only=False,
            assumptions=(
                "The 3-bit MUX 2/3 ratio, short-circuit AND_8 expected calls 255/64, and t=3 linear construction are exact; the 3d+0c UNSAT gap is a CW-04 Z3 witness.",
            ),
        )},
    ),
    "cat_cas_cw05_1bit_ctime_element_distinctness": _FiniteModel(
        "02d6e560e7afb13581a7fa37e4cc8f6e9c40672b89d03176da9ba963dd19fe89",
        "WallBridgePoints.lean",
        {
            "verify_finite_ctime_ed_sweeps": _FiniteLaw(
                "cw05Finite", cw05_finite, declared_input_only=False,
                assumptions=(
                    "The 4-op catalytic XOR toggle restoration is exact; the single-hash M=2n false-positive rate is a CW-05 sweep observation.",
                ),
            ),
            "extrapolate_word_ram_ctime_tradeoff": _FiniteLaw(
                "cw05Tradeoff", cw05_tradeoff, declared_input_only=False,
                assumptions=(
                    "Linear (1.51) and quadratic (1.03) time exponents are finite-sweep CW-05 empirical fits, not proved asymptotic bounds.",
                ),
            ),
        },
    ),
    "cat_cas_cw06_universal_t3_f2_sharpness": _FiniteModel(
        "fd167d818124ba032bbe5edfbea45e2e7bf24e1fb961a8be9e0362ead4df43bf",
        "WallBridgePoints.lean",
        {"verify_universal_t3_and_sharpness": _FiniteLaw(
            "cw06Universal", cw06_universal, declared_input_only=False,
            assumptions=(
                "The pure-linear GF(2) t=3 construction and hybrid AND_3 average (2+5)/2 = 3.5 are kernel-verified; 0/22560 GL(4, F_2)^3 solutions is a CW-06 exhaustive search result.",
            ),
        )},
    ),
    "cat_cas_cw07_crt_vs_adversary_ctime_ed": _FiniteModel(
        "72abe023b2b60211376df58a46c322defa4f7f82f0971fce69b959023ea77532",
        "WallBridgePoints.lean",
        {"prove_crt_adversary_vs_randomized_separation": _FiniteLaw(
            "cw07Adversary", cw07_adversary, declared_input_only=False,
            assumptions=(
                "The Eisenstein D_2([0,0,7]) = D_2([0,3,8]) = 98 shift-invariant masking identity is kernel-verified; CRT (1.98) and randomized exponents are finite-sweep CW-07 empirical fits.",
            ),
        )},
    ),
    "cat_cas_cw08_oblivious_batched_b3_t4": _FiniteModel(
        "fd160533062a0cd223812ff4da29ec7edb2248f46063a4c0b35c90e55f46bda5",
        "AbcBridgePoints.lean",
        {"verify_oblivious_batched_b3_and_deg4_ceiling": _FiniteLaw(
            "cw08BatchedB3", cw08_batched_b3, declared_input_only=False,
            assumptions=(
                "The single fixed f-oblivious (p=1) 4-call B_3 restoration + 8-monomial basis across all 4,096 tuples and the 16-point involution proving degree-4 impossibility are kernel-verified in Lean 4.37.1.",
            ),
        )},
    ),
    "cat_cas_abc01_coherent_t5_liouville_bridge": _FiniteModel(
        "a998082079f6a17ea5e0cf902bff968641ea4f498ff5ad050b2d1f979fc1c9ad",
        "AbcBridgePoints.lean",
        {"bridge_abc_rh_437_to_catalytic_bounds": _FiniteLaw(
            "abc01CoherentLiouville", abc01_coherent_liouville, declared_input_only=False,
            assumptions=(
                "Upstream 649-module abc_rh_437 Mathlib 4.37.1 replay is SHA-256 pinned via receipt.json and inputs.json; signed A1+A2=I2 Eq. 6 falsifier, rational T5-COHERENT & ObeysLiouville bounds, and 1-bit serial reread C-Wall 2 negative control are kernel-verified in Lean 4.37.1.",
            ),
        )},
    ),
}


class Unsupported(Exception):
    """An expression is outside the rational fragment."""


def literal(x: Fraction) -> str:
    return f"({x.numerator} / {x.denominator} : Rat)"


def _expression(text: str, env: Environment, checks: list[str]) -> tuple[Fraction, str]:
    text = re.sub(r"\bin\.", "source.", text.strip().replace("^", "**"))
    if "#" in text:
        raise Unsupported
    if len(text) > 512:
        raise Unsupported
    try:
        root = ast.parse(text, mode="eval").body
    except (SyntaxError, RecursionError, ValueError):
        raise Unsupported from None

    def visit(node):
        if isinstance(node, ast.Name) and node.id in env:
            value = env[node.id]
            return value, literal(value)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            key = (node.value.id, node.attr)
            if key in env:
                return env[key], literal(env[key])
            raise Unsupported
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id == "sqrt" and len(node.args) == 1:
                x, body = visit(node.args[0])
                if x < 0:
                    raise ValueError("square root of a negative rational")
                root = Fraction(math.isqrt(x.numerator), math.isqrt(x.denominator))
                if root * root != x:
                    raise Unsupported("square root is outside the exact rational fragment")
                checks.append(f"0 ≤ {literal(root)} ∧ {literal(root)} ^ 2 = {body}")
                return root, literal(root)
            if node.func.id == "loglog_ols" and 3 <= len(node.args) <= 64:
                # In the exact power-law case log(lambda_k) = log(c) - a log(k).
                # Verify every rank algebraically. A noisy fit needs independent evidence.
                modes = [visit(arg) for arg in node.args]
                lead, body = modes[0]
                if any(v <= 0 for v, _ in modes):
                    raise ValueError("expected positive spectral modes")
                for a in range(1, 65):
                    if all(v * k**a == lead for k, (v, _) in enumerate(modes, 1)):
                        for k, (_, term) in enumerate(modes, 1):
                            checks.append(f"0 < {term} ∧ {term} * ({k} : Rat) ^ {a} = {body}")
                        return Fraction(a), literal(Fraction(a))
                raise Unsupported("a noisy spectral slope requires a separate fit")
            raise Unsupported
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            token = ast.get_source_segment(text, node)
            if not re.fullmatch(r"\d+(?:\.\d*)?(?:[eE][+-]?\d+)?", token):
                raise Unsupported
            if not 0 <= abs(node.value) <= 1e100 or ("e" in token.lower() and
                    abs(int(token.lower().split("e")[1])) > 100):
                raise Unsupported
            value = Fraction(token)
            return value, literal(value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            x, src = visit(node.operand)
            return -x, f"(-{src})"
        if not isinstance(node, ast.BinOp):
            raise Unsupported
        x, left = visit(node.left)
        y, right = visit(node.right)
        if isinstance(node.op, ast.Pow):
            if y.denominator != 1 or abs(y) > 64:
                raise Unsupported
            if max(x.numerator.bit_length(), x.denominator.bit_length()) * abs(y) > 8192:
                raise Unsupported
            checks.append(f"{right} = {literal(y)}")
            if y < 0:
                if not x:
                    raise ValueError("negative power of zero")
                checks.append(f"{left} ≠ (0 : Rat)")
                left = f"(1 / {left})"
            return x ** int(y), f"({left} ^ ({abs(int(y))} : Nat))"
        if isinstance(node.op, ast.Add):
            return x + y, f"({left} + {right})"
        if isinstance(node.op, ast.Sub):
            return x - y, f"({left} - {right})"
        if isinstance(node.op, ast.Mult):
            return x * y, f"({left} * {right})"
        if isinstance(node.op, ast.Div):
            if not y:
                raise ValueError("division by zero")
            checks.append(f"{right} ≠ (0 : Rat)")
            return x / y, f"({left} / {right})"
        raise Unsupported

    return visit(root)


def declared(obj: ObjectSpec) -> Point:
    return {key: rational(value) for key, value in obj.witness or ()}


def auxiliary_inputs(record: MechanismRecord) -> Point:
    """Only explicitly modeled independent measurements can replace free solver variables."""
    model = _FINITE_MODELS.get(record.mechanism_id)
    if not model or not model.auxiliary_inputs or model.digest != record.sha256():
        return {}
    obj = record.object_map()[record.entry_object]
    point = declared(obj)
    return {k: point[k] for k in model.auxiliary_inputs if not obj.field_map()[k].required}


@dataclass
class Obligations:
    """Ground propositions only. Never infer a universal theorem from one point."""

    checks: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    opaque_laws: list[str] = field(default_factory=list)
    evaluated_laws: list[str] = field(default_factory=list)
    model_assumptions: list[str] = field(default_factory=list)
    observations: list[dict] = field(default_factory=list)
    model_conflicts: list[str] = field(default_factory=list)
    supplements: dict[str, str] = field(default_factory=dict)

    def _claim(self, base: str, statement: str, proof: str) -> None:
        """Reuse an identical claim, but keep every distinct instantiation of a law."""
        index = 1
        while True:
            name = base if index == 1 else f"{base}_{index}"
            source = (
                f"namespace FormalGen.Point\ntheorem {name} : {statement} := {proof}\n"
                f"#print axioms {name}\nend FormalGen.Point"
            )
            if self.supplements.setdefault(name, source) == source:
                return
            index += 1

    def condition(self, name: str, expr: str, point: Environment) -> None:
        parts = re.fullmatch(r"(.+?)\s*(==|!=|<=|>=|=|<|>)\s*(.+)", expr)
        try:
            if not parts:
                raise Unsupported
            left, op, right = parts.groups()
            a, x = _expression(left, point, self.checks)
            b, y = _expression(right, point, self.checks)
        except Unsupported:
            self.unresolved.append(f"{name}: {expr}")
            return
        if not {"==": a == b, "=": a == b, "!=": a != b, "<=": a <= b,
                ">=": a >= b, "<": a < b, ">": a > b}[op]:
            raise ValueError(f"{name}: point violates {expr}")
        lean_op = {"==": "=", "!=": "≠", "<=": "≤", ">=": "≥"}.get(op, op)
        self.checks.append(f"{x} {lean_op} {y}")

    def domain(self, obj: ObjectSpec, point: Point, src: Point | None = None) -> None:
        if not point_in_domain(obj, point):
            raise ValueError(f"{obj.object_id}: point violates the declared linear domain or field type")
        for f in obj.fields:
            x = literal(point[f.name])
            if f.lower is not None:
                self.checks.append(f"{literal(rational(f.lower))} {'<' if f.strict_lower else '≤'} {x}")
            if f.upper is not None:
                self.checks.append(f"{x} {'<' if f.strict_upper else '≤'} {literal(rational(f.upper))}")
            if f.math_type == "integer":
                self.checks.append(f"{x}.den = 1")
            if f.math_type == "boolean":
                self.checks.append(f"({x} = 0 ∨ {x} = 1)")
        for c in obj.linear_constraints:
            lhs = " + ".join(f"{literal(rational(a))} * {literal(point[k])}" for k, a in c.coeffs)
            op = {"<=": "≤", ">=": "≥", "==": "="}[c.sense]
            self.checks.append(f"({lhs or '(0 : Rat)'}) {op} {literal(rational(c.rhs))}")
        if obj.nonlinear_constraints:
            env: Environment = dict(point)
            env.update({("source", k): v for k, v in (src or {}).items()})
            for c in obj.nonlinear_constraints:
                self.condition(obj.object_id, c.expr, env)

    def guards(self, law: MorphismSpec, src: Point, dst: Point) -> None:
        """Check explicit input/parameter guards and output-only names, even for prose maps."""
        if not law.nonzero_guards:
            return
        env = {**dst, **{k: rational(v) for k, v in law.parameters}, **src}
        for guard in law.nonzero_guards:
            predicate = guard if re.search("[=<>]", guard) else f"{guard} != 0"
            self.condition(law.morphism_id, predicate, env)

    def constrain_interface(self, record: MechanismRecord, law: MorphismSpec,
                            src: Point, candidate: Point) -> tuple[Point, list[str]]:
        """Constrain individual fields without certifying the entire opaque law."""
        if (record.mechanism_id == "cat_cas_eh11_holographic_rt_geometry"
                and record.sha256() == _EH11_RECORD):
            bits = src["rt_mincut_bits"]
            if bits not in (1, 2):
                self.model_conflicts.append(
                    f"EH-11: nontrivial five-qubit cuts require 1 or 2 bits, received {bits}")
            # Use the declared SI coefficient. The wedge recovery fidelity
            # remains an independent observation from the tensor experiment.
            scale = rational(dict(law.parameters)["area_per_bit_m2"])
            area = src["rt_mincut_bits"] * scale
            self.condition(law.morphism_id, "area == scale * bits",
                           {"area": area, "scale": scale, "bits": src["rt_mincut_bits"]})
            return {**candidate, "A_RT_m2": area}, ["A_RT_m2"]
        if (record.mechanism_id == "cat_cas_eh12_lieb_robinson_light_cone"
                and record.sha256() == _EH12_RECORD):
            # Evolution on a fixed lattice cannot resize it to fit the next model.
            sites = src["n_sites"]
            self.condition(law.morphism_id, "n_sites_post == n_sites", {**src, "n_sites_post": sites})
            return {**candidate, "n_sites_post": sites}, ["n_sites_post"]
        if (record.mechanism_id == "cat_cas_eh13_entanglement_first_law"
                and record.sha256() == _EH13_RECORD):
            bits = src["S_A0_bits"]
            if not 0 < bits <= 3:
                self.model_conflicts.append(
                    f"EH-13: full-rank three-qubit entropy requires 0 < S ≤ 3 bits, received {bits}")
            if src["eps_amp"] != 0:
                return candidate, []
            # exp(-i eps V) is the identity here. This says nothing about
            # the order of the remainder for nonzero perturbations.
            point = {"delta_S_A": Fraction(0), "delta_K_A": Fraction(0),
                     "S_A_post_bits": src["S_A0_bits"]}
            for condition in ("eps_amp == 0", "delta_S_A == 0", "delta_K_A == 0",
                              "S_A_post_bits == S_A0_bits", "delta_K_A - delta_S_A == 0"):
                self.condition(law.morphism_id, condition, {**src, **point})
            return point, list(point)
        return candidate, []

    @staticmethod
    def _assignments(law: MorphismSpec, expression: str, src: Point,
                     target: ObjectSpec, checks: list[str]) -> Point:
        fields = target.field_map()
        env: Environment = {k: rational(v) for k, v in law.parameters}
        env.update(src)
        env.update({("source", k): v for k, v in src.items()})
        result: Point = {}
        for statement in expression.split(";"):
            match = re.fullmatch(r"\s*(?:out\.)?([A-Za-z_]\w*)\s*=(?!=)\s*(.+?)\s*", statement)
            if not match or match[1] not in fields or match[1] in result:
                raise Unsupported
            name, expr = match.groups()
            value, body = _expression(expr, env, checks)
            env["out", name] = value
            result[name] = value
            checks.append(f"{literal(value)} = {body}")
        for name in fields.keys() - result.keys():
            if name not in src:
                raise Unsupported
            result[name] = src[name]
        return result

    def _observed_point(self, record: MechanismRecord, law: MorphismSpec, src: Point,
                        target: ObjectSpec, measured: Observation) -> Point:
        """Check the named law and the finite table at the *incoming* point.

        The original theorem proves the stated property of the procedure. Its
        empirical output is a separate, sealed input to the table equation.
        """
        self.supplements.setdefault("compass_table", """namespace FormalGen.Point
def withObservation {P : Prop} (_ : P) (Q : Prop) : Prop := P ∧ Q
def observe (key value input : List Rat) : Option (List Rat) :=
  if input = key then some value else none
end FormalGen.Point""")
        self.supplements.setdefault("compass_" + measured.source_hash, measured.source)
        self.supplements[record.mechanism_id + "_evidence"] = f"-- Sealed evidence: {measured.evidence_hash}"
        origin = record.object_map()[law.src]

        def row(obj, point):
            return "[" + ", ".join(literal(point[f.name]) for f in obj.fields) + "]"

        key = row(origin, declared(origin))
        value = row(target, measured.point)
        claims = [f"observe {key} {value} {row(origin, src)} = some {row(target, declared(target))}"]
        if measured.budget_counts:
            methods, paid, forecasts = measured.budget_counts
            claims.append(f"({paid} * {methods} : Rat) = {literal(measured.point['budget'])} * {forecasts}")
        theorem = measured.theorem
        self._claim("check_compass_" + record.mechanism_id,
                    f"withObservation (@{theorem}) ({' ∧ '.join(claims)})",
                    f"by\n  exact ⟨@{theorem}, by decide +kernel⟩")
        self.observations.append({
            "mechanism_id": record.mechanism_id, "morphism_id": law.morphism_id,
            "theorem": theorem, "source_sha256": measured.source_hash,
            "evidence_sha256": measured.evidence_hash,
            "method": "signed_permutations" if theorem.startswith("Compass.Case47.") else "sealed_table",
            "outputs": {name: str(v) for name, v in measured.point.items()},
        })
        self.evaluated_laws.append(law.morphism_id)
        self.domain(target, measured.point, src)
        return measured.point

    def evaluate(self, law: MorphismSpec, src: Point, target: ObjectSpec,
                 *, record: MechanismRecord) -> Point | None:
        """Bare names and in.x are inputs. out.x must have been assigned earlier."""
        measured = observation(record, law, src, target)
        if measured is not None:
            return self._observed_point(record, law, src, target, measured)
        expression = law.law_expr
        if expression in ("x", "(x, x)") and all(re.fullmatch(r"[A-Za-z_]\w*", name) for name in src):
            # The constructors retain their symbolic notation for diagram
            # replay. Only their exact laws and object layouts are copies.
            from .composer import diagonal_morphism, identity_morphism

            src_obj = record.object_map()[law.src]
            if law == identity_morphism(src_obj) and target == src_obj:
                expression = "; ".join(f"{f.name} = in.{f.name}" for f in src_obj.fields)
            elif expression == "(x, x)" and (target, law) == diagonal_morphism(src_obj):
                expression = "; ".join(f"{side}_{f.name} = in.{f.name}"
                                       for side in ("L", "R") for f in src_obj.fields)
        model = _FINITE_MODELS.get(record.mechanism_id)
        if model and record.sha256() != model.digest:
            model = None
        if model:
            if law not in record.morphisms or target != record.object_map()[law.dst]:
                raise ValueError("Finite law or target differs from the sealed record")
            # Untranslated routes (e.g. Q07's Feistel assignment) still
            # have to pass the ordinary expression checker on their own.
            translation = model.laws.get(law.morphism_id)
            if translation is None:
                model = None
            elif translation.declared_input_only and src != declared(record.object_map()[law.src]):
                raise ValueError(f"{law.morphism_id}: finite proof requires the declared input")
            else:
                expression = translation.expression
        q57 = record.mechanism_id == "q57_mera_holography" and record.sha256() == _Q57_RECORD
        if q57:
            if law not in record.morphisms or target != record.object_map()[law.dst]:
                raise ValueError("Q57 law or target differs from the sealed record")
            source = Path(__file__).with_name("Q57Point.lean").read_text(encoding="utf-8")
            self.supplements["q57"] = source.removeprefix("import Std\n")
            if law.morphism_id == "mera_feistel_maxflow_mincut":
                # check_q57_mincut proves this optimum over all partitions for
                # N=32, depth two and the two-leaf interval at offset zero.
                self.condition(law.morphism_id, "feistel_rounds == 2", src)
                expression = "graph_mincut_bits = 1; global_bulk_bits = 32"
            else:
                expression = "rt_mincut_bits = graph_mincut_bits; global_bulk_bits = global_bulk_bits"
        checks: list[str] = []
        extra: tuple[Fraction, ...] = ()
        try:
            if model and callable(translation.expression):
                # Only local, digest-bound models can supply evaluators.
                evaluated = translation.expression(src, {k: rational(v) for k, v in law.parameters})
                if evaluated is None:
                    self.opaque_laws.append(law.morphism_id)
                    return None
                result, extra = evaluated
            else:
                result = self._assignments(law, expression, src, target, checks)
        except Unsupported as exc:
            if model or q57:
                raise ValueError(f"{law.morphism_id}: unsupported finite model expression") from exc
            if exc.args:
                self.unresolved.append(f"{law.morphism_id}: {exc}")
            self.opaque_laws.append(law.morphism_id)
            return None
        self.evaluated_laws.append(law.morphism_id)
        self.checks.extend(checks)
        self.domain(target, result, src)
        if model:
            if src == declared(record.object_map()[law.src]) and result != declared(target):
                raise ValueError(f"{law.morphism_id}: finite model disagrees with the recorded output")
            self.model_assumptions.extend(translation.assumptions)
            sources = ("CostPoints.lean", model.source) if model.needs_ln2 else (model.source,)
            for filename in (*model.dependencies, *sources):
                if filename not in self.supplements:
                    source = Path(__file__).with_name(filename).read_text(encoding="utf-8")
                    self.supplements[filename] = source.removeprefix("import Std\n")
            # The digest fixes the ordered fields. Bind every actual input and
            # output in that order, regardless of the incoming mapping order.
            args = [literal(src[f.name]) for f in record.object_map()[law.src].fields]
            if model.needs_ln2:
                args.insert(0, "(lnBounds 2)")
            args.extend(literal(result[f.name]) for f in target.fields)
            args.extend(literal(x) for x in extra)
            predicate = translation.predicate
            self._claim("check_" + predicate, f"{predicate} {' '.join(args)}",
                        f"by\n  unfold {predicate}\n  decide +kernel")
        if q57:
            # Instantiate the checked claims with the exact state values used
            # by the chain. Changing a transfer must also change the theorem.
            if law.morphism_id == "mera_feistel_maxflow_mincut":
                name = "check_q57_selected"
                statement = (f"q57Minimum {literal(result['global_bulk_bits'])} "
                             f"{literal(src['feistel_rounds'])} {literal(result['graph_mincut_bits'])}")
                proof = "check_q57_mincut"
            else:
                name = "check_q57_wire"
                statement = (f"rtWire {literal(src['graph_mincut_bits'])} {literal(src['global_bulk_bits'])} "
                             f"= ({literal(result['rt_mincut_bits'])}, {literal(result['global_bulk_bits'])})")
                proof = "by rfl"
            self._claim(name, statement, proof)
        return result

    def lean(self, digest: str) -> str:
        """Emit kernel-reduced equalities with explicit guards and no law assumptions."""
        if not self.checks:
            raise ValueError("No arithmetic obligations to check")
        lines = ["import Std", "set_option autoImplicit false", "set_option maxHeartbeats 2000000",
                 f"-- Bound inputs: {digest}", "namespace FormalGen.Point"]
        for i, start in enumerate(range(0, len(self.checks), 12)):
            body = " ∧\n    ".join(f"({p})" for p in self.checks[start:start + 12])
            lines.extend([f"theorem check_{i} :\n    {body} := by decide +kernel",
                          f"#print axioms check_{i}"])
        return "\n".join([*lines, "end FormalGen.Point", *self.supplements.values(), ""])


def record_obligations(mech: MechanismRecord) -> Obligations:
    proof = Obligations()
    objects = mech.object_map()
    for obj in mech.objects:
        if obj.witness is not None:
            predecessors = [objects[law.src] for law in mech.morphisms if law.dst == obj.object_id]
            if not predecessors or not any("in." in c.expr for c in obj.nonlinear_constraints):
                proof.domain(obj, declared(obj))
            else:
                for parent in predecessors:
                    proof.domain(obj, declared(obj), declared(parent))
    for law in mech.morphisms:
        src = declared(objects[law.src])
        dst = objects[law.dst]
        value = proof.evaluate(law, src, dst, record=mech)
        if value is not None and objects[law.src].witness is None:
            proof.unresolved.append(f"{law.morphism_id}: missing input witness")
        proof.guards(law, src, declared(dst) if value is None else value)
    # Re-evaluate both routes from the same actual input. A declared intermediate
    # point is insufficient evidence that two compositions agree.
    laws = mech.morphism_map()
    for claim in mech.commutativity_claims:
        if not set(claim.path_a + claim.path_b).issubset(proof.evaluated_laws):
            continue
        endpoints = []
        for path in (claim.path_a, claim.path_b):
            state = declared(objects[claim.src])
            for step in path:
                law = laws[step]
                value = proof.evaluate(law, state, objects[law.dst], record=mech)
                if value is None:
                    raise ValueError(f"{claim.claim_id}: unsupported intermediate value")
                proof.guards(law, state, value)
                state = value
            endpoints.append(state)
        left, right = endpoints
        if left != right:
            raise ValueError(f"{claim.claim_id}: paths disagree at the recorded input")
        for key in sorted(left):
            proof.checks.append(f"{literal(left[key])} = {literal(right[key])}")
    proof.evaluated_laws = list(dict.fromkeys(proof.evaluated_laws))
    return proof
