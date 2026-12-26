"""Check known AGS relationships independently of the graph's extraction rules."""
import argparse
from contextlib import closing
from pathlib import Path

if __package__:
    from . import repo_graph as graph
else:
    import repo_graph as graph


def benchmark(db):
    lab = graph.LAB
    cat = graph.CAT
    mera = cat / "4_holographic/33_mera_compression"
    holo = lab / "EIGEN_HOLO/holo"
    geom = cat / "active/birth_of_a_compass/studies/geometry/geometry_of_knowability"
    bands = geom.parent / "automorphic_instruments"
    panel = bands / "spectral_150_160"
    replay = graph.REPLAY_DIR
    adjudicator = bands / "spectral_140_150/adjudicate.py"
    failures = []

    def sources(dst, kind):
        return {Path(row[0]) for row in db.execute(
            "SELECT DISTINCT src FROM edges WHERE dst=? AND kind=?", (str(dst), kind))}

    def check(label, expected, actual, exact=False):
        missing, extra = expected - actual, actual - expected
        print(f"{label}    {len(expected) - len(missing)}/{len(expected)}    {len(extra)} other")
        if missing or (exact and extra):
            failures.append(label)
            print("Missing", sorted(map(str, missing))[:4])
            if exact:
                print("Unexpected", sorted(map(str, extra))[:4])

    # Freeze the comparison to the original repair, independent of today's index.
    d07 = cat / "dormant_gold/d07_pmu_carrier_tomography"
    changed = graph.git("diff", "8109a042^", "8109a042", "--name-only", "--diff-filter=M", "--", str(d07))
    readers = set()
    for path in map(Path, changed.decode().splitlines()):
        if path.suffix != ".py":
            continue
        content = graph.git("show", "8109a042:" + str(path))
        if (b"schedule_input = _resolve_d07_tsv(" in content or b"schedule = _resolve_d07_tsv(" in content
                or b"shutil.copy2(source, SOURCE_ROOT / name)" in content):
            readers.add(path)
    if len(readers) != 43:
        raise ValueError("Historical benchmark changed. Expected 43 consumers.")
    check("Schedule resolver call files", readers, sources(cat / "_lib/paths.py", "calls"))
    writer = d07 / "official/family10h_relation_spatial_pair_readout_v1_1_segmented/run_relation_spatial_pair_readout.py"
    other = {writer, cat / "tests/test_family10h_schedule_paths.py", cat / "tests/test_refactor_pass2_integrity.py",
             lab / "_refactor/test_path_aliases.py"}
    check("Writer and tests", other, sources(cat / "_lib/paths.py", "calls") - readers, True)
    check("Schedule resolver imports", readers, sources(cat / "_lib/paths.py", "imports"))
    bench = holo / "analysis/bench_compare.py"
    autotune = holo / "pipeline/04_calibrate/autotune.py"
    pipeline = holo / "weights/pipeline/02_wormhole"
    # The original seven callers now reach the patcher directly (three)
    # or through the shared runner (four). Check both hops independently.
    direct = {holo / "_archive/deprecated/_autotune.py", bench, autotune}
    wrappers = {holo / p for p in ("analysis/bench_safe.py", "pipeline/05_inference/corrected_inference.py",
                                    "tests/test_cal.py", "tests/test_patcher.py")}
    ranks = holo / "analysis/bench_ranks.py"
    mtp = holo / "pipeline/03_wormhole/mtp_correction.py"
    infer = holo / "pipeline/03_wormhole/mtp_infer.py"
    via_runner = wrappers | {ranks, infer,
                             pipeline / "_wormhole_v2_patcher.py", holo / "tests/test_inference_benchmark.py"}

    def consumers_of(entry):
        return sources(mera / entry, "loads") | sources(mera / entry, "imports")

    check("Patcher loaders", direct, consumers_of("13_patch_model.py"), True)
    check("Shared evaluation runner", via_runner, sources(bench, "imports"))
    check("Decoder loaders", {holo / "_archive/deprecated/_autotune.py",
                              holo / "pipeline/04_calibrate/autotune.py"},
          consumers_of("8_modular_decoder.py"), True)
    deepseek = {"_infinity_engine", "_tape_engine", "_unified"}
    processors = {"_catalytic_offload", "_ds_integrated", "_ds_wormhole", "_extract_aux", "_pre_extract_ffn"}
    entries = deepseek | processors | set("""
        1_cross_layer_mera 2_subspace_overlap 3_phase_differential 4_wormhole_compress
        5_wormhole_compressor 6_wormhole_decoder 7_modular_compress 8_modular_decoder
        9_catalytic_graph_loader 10_cavity_sieve 11_tuneable_wormhole 12_memory_hierarchy
        13_patch_model 14_self_contained 15_temporal_calibration 16_auto_tune 17_pan_temporal_wormhole
        18_swarm_tape_comm 19_er_epr_verify 20_tuneable_holo_model 21_goe_validate
        22_living_formula_predict 23_wormhole_cassette_bridge 24_wormhole_alignment_key
        25_gguf_patcher _check_svh _debug_mtp _k_sweep _paths _r_diag _shard_experts
        _test_keys _verify_fidelity _wormhole_loader _wormhole_v2_patcher _residual_correct
    """.split())
    check("Shared MERA entry points", entries, {
        name for name in entries if mera / f"{name}.py" in sources(pipeline / f"{name}.py", "imports")})
    check("DeepSeek weight readers", {pipeline / f"{name}.py" for name in deepseek | processors},
          sources(pipeline / "_deepseek_weights.py", "imports"))
    consumers = set("""
        5_wormhole_compressor 6_wormhole_decoder 7_modular_compress 8_modular_decoder
        9_catalytic_graph_loader 11_tuneable_wormhole 12_memory_hierarchy 13_patch_model
        15_temporal_calibration 17_pan_temporal_wormhole 19_er_epr_verify 20_tuneable_holo_model
        21_goe_validate 22_living_formula_predict 23_wormhole_cassette_bridge
        24_wormhole_alignment_key 25_gguf_patcher _r_diag _verify_fidelity
    """.split())
    layer_readers = {pipeline / f"{name}.py" for name in consumers}
    layer_readers.update(holo / "pipeline" / name for name in (
        "03_wormhole/mtp_infer.py", "03_wormhole/mtp_correction.py", "04_calibrate/correction_tape.py"))
    check("Shared layer decoder", layer_readers, sources(pipeline / "_wormhole_loader.py", "imports"))
    check("Shared loader sibling imports",
          {pipeline / p for p in ("11_tuneable_wormhole.py", "12_memory_hierarchy.py",
                                  "15_temporal_calibration.py", "17_pan_temporal_wormhole.py")},
          {p for p in sources(pipeline / "9_catalytic_graph_loader.py", "imports") if p.parent == pipeline}, True)

    def has(src, dst, kind):
        return Path(src) in sources(dst, kind)

    lattice = cat / "4_holographic/25_lattice_holography"
    inference = holo / "pipeline/05_inference/catalytic_27b.py"
    legacy = lattice / "10_catalytic_eigen_shor.py"
    inputs = lattice / "1_lwe_simulator.py"
    student = holo / "pipeline/qwen_05b.py"
    distill = holo / "weights/pipeline/01_distill"
    lattice_readers = {lattice / name for name in (
        "3_test_sieve.py", "4_holographic_borrowing_svp.py", "5_complex_pseudo_inverse.py",
        "6_holo_compress.py", "7_holographic_oracle_svp.py", "8_eigenbuddy_lwe_oracle.py",
        "9_recursive_qubit_oracle.py", "11_native_eigen_shor.py")} | {inference}
    engine_users = {inference, lattice / "7_holographic_oracle_svp.py", lattice / "8_eigenbuddy_lwe_oracle.py",
                    lattice / "9_recursive_qubit_oracle.py", lattice / "11_native_eigen_shor.py",
                    cat / "4_holographic/26b_optical_3sat/2_optical_coherent_solver.py",
                    cat / "5_topological_proofs/34_zeta_eigenbasis/34_2_holographic_sieves/7_holo_riemann_oracle.py"}

    def consumers(module):
        direct = sources(module, "imports")
        if inference in direct and has(legacy, inference, "imports"):
            direct.add(legacy)
        return direct

    check("Lattice readers", lattice_readers | {legacy}, consumers(inputs))
    check("Qwen engine users", engine_users | {legacy}, consumers(student))

    experiment = cat / "2_substrate_expansion/12_structured_tape_acceleration/eigenmode_caching.py"
    adapter = mera / "9_catalytic_graph_loader.py"
    shared = pipeline / "9_catalytic_graph_loader.py"
    decoder = "8_modular_decoder.py"
    audio = cat / "dormant_gold/d02_audio_phase_lane"
    wave = audio / "waveform_refs"
    recursive = audio / "recursive_ising_refs"
    loop = wave / "audio_catalytic_wave_loop_v1/catalytic_wave_loop_reference.py"
    operator = recursive / "audio_recursive_wave_operator_v1/recursive_wave_operator_reference.py"
    ising = recursive / "audio_recursive_catalytic_ising_v1/recursive_catalytic_ising_reference.py"
    integrated = wave / "audio_integrated_catalytic_computation_v1/integrated_catalytic_computation_reference.py"
    heldout = recursive / "audio_catalytic_waveform_ising_heldout_v1/heldout_generalization_reference.py"
    freeze = recursive / "audio_catalytic_waveform_ising_v3/V3_FREEZE.json"
    controls = {
        "shared_encoder": has(pipeline / "5_wormhole_compressor.py", pipeline / "7_modular_compress.py", "imports"),
        "rank_comparison": all(has(ranks, dep, "imports") for dep in (
            mera / "7_modular_compress.py", mera / "15_temporal_calibration.py", autotune, bench, mtp)),
        "mtp_correction": has(infer, mtp, "imports") and has(infer, bench, "imports"),
        "expert_residuals": has(holo / "pipeline/04_calibrate/residual_correct.py",
                                pipeline / "_residual_correct.py", "imports"),
        "calibration_exclusion": has(bench, autotune, "imports"),
        "v2_to_layer_decoder": all((
            has(pipeline / "_wormhole_v2_patcher.py", bench, "imports"),
            has(bench, mera / "13_patch_model.py", "imports"),
            has(mera / "13_patch_model.py", pipeline / "13_patch_model.py", "imports"),
            has(pipeline / "13_patch_model.py", pipeline / "_wormhole_loader.py", "imports"))),
        "shared_inference": has(legacy, inference, "imports"),
        "qwen_engine": has(student, distill / "holographic_cybernetic_engine.py", "imports"),
        "qwen_paths": all(has(src, lab / "_lib/env_paths.py", "imports") for src in (
            student, distill / "distill_0_5b_holo.py", pipeline / "_paths.py")),
        "holo_receipts": all(has(src, holo / "weights/lib/holo_receipt.py", "loads") for src in (
            holo / "pipeline/04_calibrate/correction_tape.py", holo / "weights/lib/load_holo_v2.py")),
        "lattice_compressor": has(lattice / "6_holo_compress.py", distill / "distill_catalytic.py", "imports"),
        "file_generator": has(lattice / "2_holographic_svp.py", inputs, "loads"),
        "audio_freeze": has(freeze, integrated, "frozen_input"),
        "audio_chain": all(has(src, dst, "audio_input") for src, dst in
                           ((heldout, integrated), (integrated, ising), (ising, loop), (loop, operator))),
        "eigenmode_to_loader": has(experiment, adapter, "imports") and has(adapter, shared, "imports"),
        "autotune_inputs": all(has(autotune, mera / entry, "imports")
                               for entry in ("_paths.py", "_wormhole_loader.py")),
        "autotune_to_patcher": all((
            has(autotune, mera / "13_patch_model.py", "imports"),
            has(mera / "13_patch_model.py", pipeline / "13_patch_model.py", "imports"),
            has(pipeline / "13_patch_model.py", pipeline / "_wormhole_loader.py", "imports"))),
        "autotune_to_decoder": has(autotune, mera / decoder, "imports")
                               and has(mera / decoder, pipeline / decoder, "imports"),
        "law": has("README.md", "LAW/CANON/CONSTITUTION/CONTRACT.md", "links"),
        "navigation": has("README.md", "NAVIGATION/PROOFS/COMPRESSION/COMPRESSION_PROOF_REPORT.md", "mentions"),
        "capability": has("CAPABILITY/TESTBENCH/01_core/test_contract_runner.py", "LAW/CONTRACTS/runner.py", "calls"),
        "evidence": has(geom / "evidence_bound.json", geom / "knowability_bound.mechanism.json", "evidence_for"),
        "pinned_script": has(panel / "blind.json", panel / "cohort_check.py", "hash_ref"),
        "prior_panel": has(panel / "transfer_check.py", bands / "spectral_140_150/adjudicate.py", "imports"),
        "supplemental_hashes": all(
            has(replay / name, adjudicator, "replay_pin") and not has(replay / name, adjudicator, "hash_ref")
            for name in ("spectral_150_160.json", "spectral_160_170.json")),
        "shared_verifier": has(replay / "strategy_audit.json", cat / "_lib/compass_verification.py", "replay_pin"),
        "receipt_loader": has(lab / "FORMALGEN/formalgen/pipeline.py", lab / "_lib/receipt.py", "loads")
                          and has(lab / "_lib/receipt.py", cat / "_lib/evidence_custody.py", "imports"),
        "caller_path": has(bands / "spectral_100_110/recover.py", bands / "hardening/collocation.py", "imports"),
        "deferred_import": has(geom.parents[1] / "instruments/coordinate_invention/transfer.py",
                               geom.parents[1] / "instruments/autonomous_expansion/range_world.py", "imports"),
        "run_shadowing": has(bands / "spectral_60_70/transfer.py", bands / "spectral_40_50/run.py", "imports")
                         and not has(bands / "spectral_60_70/transfer.py", bands / "run.py", "imports"),
        "proof": has(geom / "knowability_bound.mechanism.json", geom / "Knowability.lean", "cites_theorem"),
        "formula": has(geom / "README.md", lab / "_lib/formula.py", "links"),
        "results": has(geom / "README.md", geom / "results.json", "links"),
        "archive": has(lab / "_archive/2026-12-11_visual_bmp.md",
                       cat / "1_foundations/03_visual_bmp/workspace/fractal.bmp", "archived"),
        "test_to_formula": has(geom / "test_knowability.py", geom / "atlas.py", "imports")
                           and has(geom / "atlas.py", lab / "_lib/formula.py", "imports"),
    }
    check("Reference controls", set(controls), {key for key, value in controls.items() if value})
    # The original recall checks include ambiguous results. Check what
    # agents actually see separately, with both negative and positive controls.
    book = str(geom.parents[1] / "phase/phase_transfer/book.py")
    direct = {src for src, in db.execute(
        "SELECT src FROM edges WHERE dst=? AND kind='calls' AND basis='indexed'", (book,))}
    rust_python = db.execute("""SELECT count(*) FROM edges WHERE kind='imports'
                               AND src LIKE '%.rs' AND dst LIKE '%.py'""").fetchone()[0]
    precision = {
        "Rust imports stay separate from Python": not rust_python,
        "FORMULA open is not Atlas.open": not any(src.startswith(str(lab / "FORMULA") + "/") for src in direct),
        "Phase Transfer still calls book": str(Path(book).with_name("run_phase.py")) in direct,
    }
    check("Resolution controls", set(precision), {k for k, ok in precision.items() if ok})
    verified = db.execute("SELECT count(*),count(DISTINCT dst) FROM edges WHERE kind='verifies'").fetchone()
    print("Schedule receipts, distinct datasets", verified)
    if verified != (36, 6):
        failures.append("receipts")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    with closing(graph.readonly(args.database)) as db:
        failed = benchmark(db)
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))
