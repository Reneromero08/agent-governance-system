"""Replay only pinned QCAT proofs. Print full reports without replacing old receipts."""
import json

from _lib.env_paths import lab_root
from _lib.experiments import decode, inputs
from _lib.verification import check_record, require_checks
from _lib.verification.proof import receipt

# Proof and original result bytes reviewed at ebc5ac62c (1-5) and efdc0870a (6).
# No experiment driver runs.
WAVES = (
    (
        "QCAT_HOLO/wave1/qcat_v1_unitary_catalysis_and_renyi_cone.lean",
        "94d8b0be06206a3b1aca8029afd5b31372ebc917d4a893622894438843a5261a",
        "QCAT_HOLO/wave1/qcat_v1_holographic_catalysis_results.json",
        "5874ebc1b712bce3087ef46987bcb629c0ed6a1d5060be10e39bfda8408ccd41",
    ),
    (
        "QCAT_HOLO/wave2/qcat_v2_multitile_happy_area_law_and_magic.lean",
        "2634d6b7d77ebc9350ca5eacbf4e22d9aa8729160208f068f6ce4949c5a8c58d",
        "QCAT_HOLO/wave2/qcat_v2_multitile_happy_results.json",
        "211b4fe333dc2ea99fa7a9c7637f1e7e1972cdee1bf31551c7d0bcf71fcc3ad5",
    ),
    (
        "QCAT_HOLO/wave3/qcat_v3_magic_doped_holo_and_curved_bulk.lean",
        "67a14f3feed49ff50288b9d5d5d1903a48edd18a6775bd323fd0aa83dbaa6590",
        "QCAT_HOLO/wave3/qcat_v3_magic_doped_holo_results.json",
        "dd3396ad2a1b88a16edd09d7105fb9bfe586ad4ce9190e1e7d9419dae7dcc0bd",
    ),
    (
        "QCAT_HOLO/wave4/qcat_v4_haar_holography_qcspace_obstruction_and_harmonics.lean",
        "88ef83a504ed1c1bc84222c3e69b5f576b36d7664ca8b40fcd5ffd6e8c528f58",
        "QCAT_HOLO/wave4/qcat_v4_haar_qcspace_harmonics_results.json",
        "12453fde60d6bb4297781fb0479d9f6bde1834da1a935e1c0c4defaa49639dfc",
    ),
    (
        "QCAT_HOLO/wave5/qcat_v5_hyperbolic_holo_stack_and_wormhole.lean",
        "cdba9f0972ae1d6067aefca855770907edd1486917ab5e5a9900f3777b2f61fa",
        "QCAT_HOLO/wave5/qcat_v5_hyperbolic_holo_stack_results.json",
        "90e512e9960ecdc92b65de631a24ed08848e204e11ecb602aa4e90b40240645a",
    ),
    (
        "QCAT_HOLO/wave6/qcat_v6_mera_and_holo_bridge.lean",
        "1821ef46f3b2b7209f6a1978657c83320d9dc9e6da7e2725d2b76fddb515b623",
        "QCAT_HOLO/wave6/qcat_v6_mera_and_holo_bridge_results.json",
        "e32e61d259323ed27db4a964b938151ef7169123b549a9cf25b1d8557cf20caf",
    ),
)


SILENT_WAVES = (
    ("QCAT_HOLO/wave7_gr/qcat_v7_holographic_gr_derivation.lean",
     "738547b2a0d2e88ff6fccb2a5dd1067f6bb5bccd5369bb980c25209d2f1461e0",
     "QCAT_HOLO/wave7_gr/qcat_v7_holographic_gr_results.json",
     "ef8918a8c357e309ee33675df7b8655ffb7d8c52760410a34a3355a51ee18dac",
     "QCatHoloV7GR", ("int_sq_nonneg", "fisherSurplus_nonneg"), 100),
    ("QCAT_HOLO/wave8_meaning_waves/qcat_v8_meaning_waves_curved_space.lean",
     "8b62bb7e63510002e53526b577f7246240f7e6fd847536f08dfcc412285687b4",
     "QCAT_HOLO/wave8_meaning_waves/qcat_v8_meaning_waves_results.json",
     "6f6fc004751d2ba3b527a39ca8193291a0e6496967e15776858a1834300c68f7",
     "QCatHoloV8MeaningWaves", ("int_sq_le_of_abs_le", "pow_ge_two"), 110),
)


# Before adding a wave, pin its exact result section, historical path prefix,
# and declaration list. Waves 9-11 at 64f72cdb9 use semantic theorem names.
NAMED_WAVES = (
    ("QCAT_HOLO/wave9_entropy_cone/qcat_v9_holographic_entropy_cone.lean",
     "3abab0615ff8eb1345a81a846a90ca0fbccbfa55253a3d669488f61a48f7f70b",
     "QCAT_HOLO/wave9_entropy_cone/qcat_v9_holographic_entropy_cone_results.json",
     "846d046c28a4667b54c57536b1ff40bce4bf68286dc0ddc1825090b9f3bdc991",
     "QCatWave9EntropyCone", 120, 5, "LAB/",
     ("tripartite_info_inclusion_exclusion_sym", "mmi_iff_superadditive_mutual_info",
      "ghz_and_qd_violate_mmi_strictly", "perfect_tensor_five_qubit_saturates_mmi",
      "universal_holographic_vs_ghz_mmi_gap", "mmi_implies_catalytic_cross_superadditivity",
      "bnosw_5party_ghz_violation_vs_holographic_pass", "bnosw_5party_additive_under_stacking",
      "catalytic_local_unitary_preserves_cone", "primon_interval_mmi_certification")),
    ("QCAT_HOLO/wave10_real_embeddings/qcat_v10_real_llm_geometry_and_alignment.lean",
     "4fa2ad0e93d77f6549f4b8332c2eae7eb1be8108afe4f4628ed2b4108e74efe8",
     "QCAT_HOLO/wave10_real_embeddings/qcat_v10_real_llm_geometry_results.json",
     "7cabe3ae685bdc181d9dbfce1c1dca3fe78fa89dd742e68b637ff4f5ec4f6dc1",
     "QCatWave10RealLLMGeometry", 130, 5, "THOUGHT/LAB/",
     ("symplectic_J_sq_neg_id", "symplectic_J_isometry_and_orthogonal", "symplectic_form_skew_and_J_invariant",
      "disjoint_split_zero_leakage", "cross_model_beats_shuffled_null", "real_embedding_holo_rate_distortion",
      "flat_white_noise_reversal", "discrete_renyi_spectral_curvature", "semantic_geodesic_shortening",
      "primon_real_vs_null_separation")),
    ("QCAT_HOLO/wave11_swarm_and_oracle/qcat_v11_swarm_and_oracle_invariants.lean",
     "525c8fc46936ddfea228c4252fd245c04bf5462c186c71156c81eab499db1f52",
     "QCAT_HOLO/wave11_swarm_and_oracle/qcat_v11_swarm_memory_results.json",
     "3c134104066e29bb99f6af15e0ed311a07a0b621e8a9fbb6d2b85fd13aa95756",
     "QCatWave11SwarmAndOracle", 140, 3, "THOUGHT/LAB/",
     ("swarm_hyperbolic_equal_mode_budget", "bulk_quorum_survival_bound", "half_dropout_bulk_plus_mid_survival",
      "naive_2x_replication_halves_capacity", "weyl_bus_zero_dimension_growth", "weyl_bus_orthogonal_headroom",
      "catalytic_bus_exact_rollback", "hyperbolic_dominates_both_swarm_baselines",
      "white_noise_zero_erasure_tail_cost", "oracle_receipt_grounding")),
)


def kernel_companion(root, source, sha, result, digest, namespace, helpers, total):
    return _kernel(root, source, sha, result, digest, namespace, total, 5, "THOUGHT/LAB/", helpers=helpers)


def named_companion(root, source, sha, result, digest, namespace, total, part, prefix, names):
    if len(names) != 10:
        raise ValueError("Expected ten named theorems")
    return _kernel(root, source, sha, result, digest, namespace, total, part, prefix, names=names)


def _kernel(root, source, sha, result, digest, namespace, total, part, prefix, *, helpers=(), names=None):
    from _lib.verification.silent import verify

    pins = {source: sha, result: digest}
    files = inputs(root, pins)
    data = files[source]
    record = decode(files[result]).get(f"part{part}_lean_4_37_1_kernel_proofs", {})
    expected = dict(file=prefix + source, lean_version="4.37.1", sha256=sha,
                    lines=len(data.splitlines()), bytes=len(data), warnings=0, sorry_count=0,
                    non_ascii=0, theorems_verified=10, cumulative_zero_mathlib_theorems=total)
    if any(type(record.get(k)) is not type(v) or record[k] != v for k, v in expected.items()):
        raise ValueError("Silent kernel receipt mismatch")
    if names is None:
        proof = verify(data, sha, namespace, numbered=10, helpers=[namespace + "." + n for n in helpers])
    else:
        from _lib.verification.silent import verify_named
        proof = verify_named(data, sha, namespace, [namespace + "." + n for n in names])
    if inputs(root, pins) != files:
        raise ValueError("QCAT inputs changed during verification")
    return dict(proof=proof, source=source, historical_result=result, historical_sha256=digest)


def companion(root, source, sha, result, digest):
    pins = {source: sha, result: digest}
    files = inputs(root, pins)
    historical, = [v for k, v in decode(files[result]).items() if k.endswith("lean_4371_verification")]
    check_record(files[source], "THOUGHT/LAB/" + source, historical, 10)
    full = receipt(root, source, sha, expected=10, historical_lines=historical["axioms"])
    if inputs(root, pins) != files:
        raise ValueError("QCAT inputs changed during verification")
    return dict(proof=full, historical_result=result, historical_sha256=digest,
                wrapped=sum(a != b for a, b in zip(historical["axioms"], full["axioms"])))


def main():
    require_checks()
    results = [companion(lab_root(), *wave) for wave in WAVES]
    results.extend(kernel_companion(lab_root(), *wave) for wave in SILENT_WAVES)
    results.extend(named_companion(lab_root(), *wave) for wave in NAMED_WAVES)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
