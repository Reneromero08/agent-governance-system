"""Focused path-resolution regressions for the post-refactor AGS layout.

These tests use only stdlib import machinery. They deliberately do not import
experiment modules (torch, qiskit, stim, sentence-transformers, ...) and never
write into the source tree.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[2]
Q51 = LAB / "AGENTS" / "model_tests" / "kimi-K2.5" / "q51"
FORMULA = LAB / "FORMULA"
Q51_SCRIPTS = [
    Q51 / "phase_2_wrong_direction/tests/test_q51_berry_phase.py",
    Q51 / "phase_3_meaning_tests/tests/test_q51_composition_multiplicative.py",
    Q51 / "phase_4_absolute_proof/neural_approach/test_q51_neural_proof.py",
    Q51 / "phase_4_absolute_proof/quantum_approach/test_q51_quantum_proof.py",
    Q51 / "phase_4_absolute_proof/topological_approach/test_q51_topological_proof.py",
]
FORMULA_OUTPUT_SCRIPTS = [
    FORMULA / "baselines/v4/qec_precision_sweep/v9/code/color_sweep.py",
    FORMULA / "baselines/v4/qec_precision_sweep/v9/code/task3_geom.py",
    FORMULA / "baselines/v4/biological_validation/superradiance/parse_celardo_arxiv.py",
    FORMULA / "baselines/v4/biological_validation/superradiance/parse_celardo_table.py",
]
SIMULATOR_SCRIPTS = [
    LAB / "CAT_CAS/2_substrate_expansion/07_quantum_simulator/v17_catalytic_selector/exp_v17_catalytic_selector.py",
    LAB / "CAT_CAS/2_substrate_expansion/07_quantum_simulator/v18_bennett_selector/exp_v18_bennett_selector.py",
    LAB / "CAT_CAS/2_substrate_expansion/07_quantum_simulator/v19_factoring_sat/exp_v19_factoring_sat.py",
    LAB / "CAT_CAS/2_substrate_expansion/07_quantum_simulator/v21_multifoliation/exp_v21_multifoliation.py",
    LAB / "CAT_CAS/2_substrate_expansion/07_quantum_simulator/v21_multifoliation/exp_v21_multifoliation_35.py",
]
Q28_SCRIPTS = [
    FORMULA / "baselines/v2_2/q28_attractors/verify_q28.py",
    FORMULA / "baselines/v2_2/q28_attractors/verify_q28_dropout.py",
    FORMULA / "baselines/v2_2/q28_attractors/verify_q28_push.py",
]
HOLO_PATHS = [
    LAB / "CAT_CAS/4_holographic/33_mera_compression/_paths.py",
    LAB / "EIGEN_HOLO/holo/weights/pipeline/02_wormhole/_paths.py",
]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_linked_checkout_root_detection(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    lab = repo / "THOUGHT" / "LAB"
    (lab / "_lib").mkdir(parents=True)
    # A linked worktree has a .git file, not a directory.
    (repo / ".git").write_text("gitdir: /scratch/example.git/worktrees/repo\n", encoding="utf-8")
    shutil.copy2(LAB / "_lib/env_paths.py", lab / "_lib/env_paths.py")

    mod = _load(lab / "_lib/env_paths.py", "env_paths_linked_checkout")
    assert mod.lab_root() == lab
    assert mod.repo_root() == repo


def test_q51_helper_linked_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path / "linked-repo"
    lab = repo / "THOUGHT" / "LAB"
    (lab / "_lib").mkdir(parents=True)
    (lab / "q51").mkdir()
    (repo / ".git").write_text("gitdir: /scratch/example.git/worktrees/repo\n", encoding="utf-8")
    shutil.copy2(LAB / "_lib/env_paths.py", lab / "_lib/env_paths.py")
    shutil.copy2(Q51 / "_q51_paths.py", lab / "q51/_q51_paths.py")
    override = tmp_path / "linked-outputs"
    monkeypatch.setenv("THOUGHT_OUTPUT_DIR", str(override))

    helper = _load(lab / "q51/_q51_paths.py", "q51_paths_linked_checkout")
    assert helper._lab_root() == lab
    assert helper.output_dir("phase", "run") == override / "q51" / "phase" / "run"


def test_outputs_dir_honours_environment_override_without_creating(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    override = tmp_path / "managed" / "outputs"
    monkeypatch.setenv("THOUGHT_OUTPUT_DIR", str(override))
    mod = _load(LAB / "_lib/env_paths.py", "env_paths_outputs_override")

    target = mod.outputs_dir("q51")
    assert target == override / "q51"
    assert not target.exists()


def test_q51_helper_from_arbitrary_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    override = tmp_path / "managed" / "outputs"
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    monkeypatch.setenv("THOUGHT_OUTPUT_DIR", str(override))
    monkeypatch.chdir(cwd)

    helper = _load(Q51 / "_q51_paths.py", "q51_paths_arbitrary_cwd")
    target = helper.output_dir("phase_2_wrong_direction", "tests")
    assert target == override / "q51" / "phase_2_wrong_direction" / "tests"
    assert not (cwd / "THOUGHT").exists()


def test_q51_helper_direct_subprocess_invocation(tmp_path: Path) -> None:
    override = tmp_path / "managed" / "outputs"
    cwd = tmp_path / "invocation-cwd"
    cwd.mkdir()
    code = (
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('q51p', {str(Q51 / '_q51_paths.py')!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "target = module.output_dir('phase_3_meaning_tests', 'tests')\n"
        "target.mkdir(parents=True, exist_ok=True)\n"
        "print(target)\n"
    )
    env = os.environ.copy()
    env["THOUGHT_OUTPUT_DIR"] = str(override)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (override / "q51" / "phase_3_meaning_tests" / "tests").is_dir()
    assert not (cwd / "THOUGHT").exists()


def test_q51_scripts_have_no_retired_output_defaults() -> None:
    for path in Q51_SCRIPTS:
        text = path.read_text(encoding="utf-8")
        assert "THOUGHT/LAB/MODEL_TESTS" not in text, path
        assert "q51_output_dir(" in text, path


def test_formula_generators_use_managed_output_helper() -> None:
    for path in FORMULA_OUTPUT_SCRIPTS:
        text = path.read_text(encoding="utf-8")
        assert "outputs_dir(" in text, path
        assert "FORMULA/v4/" not in text, path
        assert "/mnt/d/" not in text, path


def test_formula_live_reads_use_data_v4() -> None:
    for path in (
        FORMULA / "baselines/v2_2/q01_grad_s/verify_q1.py",
        FORMULA / "baselines/v4/qec_precision_sweep/v9/code/curvature.py",
    ):
        text = path.read_text(encoding="utf-8")
        assert "FORMULA/data/v4/qec_precision_sweep/v8" in text, path
        assert "FORMULA/v4/qec_precision_sweep/v8" not in text, path

    assert (
        FORMULA / "data/v4/qec_precision_sweep/v8/results/v8_depol/sweep.json"
    ).is_file()
    assert (
        FORMULA / "data/v4/qec_precision_sweep/v9/results/v9_extended/analysis.json"
    ).is_file()


def test_simulator_pkg_parents_use_current_constraint_package() -> None:
    package = LAB / "CAT_CAS/active/p_vs_np_constraint_trace"
    assert (package / "constraint_relational_trace_v1/constraint_holo.py").is_file()
    expected = 'PKG_PARENT = REPO / "THOUGHT/LAB/CAT_CAS/active/p_vs_np_constraint_trace"'
    for path in SIMULATOR_SCRIPTS:
        assert expected in path.read_text(encoding="utf-8"), path


def test_q28_loads_current_native_eigen() -> None:
    target = LAB / "EIGEN_HOLO/eigen_buddy/native_eigen.py"
    assert target.is_file()
    for path in Q28_SCRIPTS:
        text = path.read_text(encoding="utf-8")
        assert "THOUGHT/LAB/EIGEN_BUDDY" not in text, path
        assert "EIGEN_HOLO/eigen_buddy" in text, path


def test_holo_paths_are_paired_current_and_configurable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("THOUGHT_MODELS_DIR", raising=False)
    current_models = LAB / "EIGEN_HOLO/holo/_models"
    current_truth = LAB / "EIGEN_HOLO/eigen_buddy/cybernetic_truth"
    loaded = []
    for index, path in enumerate(HOLO_PATHS):
        mod = _load(path, f"holo_paths_current_{index}")
        assert mod.HOLO_MODELS == current_models, path
        assert mod.CATALYTIC_27B == current_truth / "qwen_27b_catalytic_k256.holo", path
        assert mod.MTP_WORMHOLE == current_models / "qwen_27b_mtp_wormhole_k128.holo", path
        loaded.append(mod)
    assert loaded[0].MODULE_PATHS == loaded[1].MODULE_PATHS

    override = tmp_path / "external-models"
    monkeypatch.setenv("THOUGHT_MODELS_DIR", str(override))
    for index, path in enumerate(HOLO_PATHS):
        mod = _load(path, f"holo_paths_override_{index}")
        assert mod.HOLO_MODELS == override, path
        assert mod.CATALYTIC_27B == override / "qwen_27b_catalytic_k256.holo", path


def test_executor_bundle_keeps_original_runtime() -> None:
    campaign = LAB / "CAT_CAS/active/small_wall_phase6/combined_observability_campaign"
    bundle = _load(campaign / "make_executor_source_bundle.py", "executor_bundle_paths")
    repo = LAB.parents[1]
    runtime = LAB / "CAT_CAS/primitives/p03_holo_runtime/holo_runtime"
    assert repo / bundle.RUNTIME_REL == runtime
    assert bundle.RUNTIME_REL / "combined_pdn_runner.c" in bundle.SOURCE_PATHS
    assert all((repo / source).is_file() for source in bundle.SOURCE_PATHS)


@pytest.mark.parametrize(
    ("source", "relative"),
    [
        *[
            (f"EIGEN_HOLO/eigen_buddy/retrieval/{name}.py",
             "AGENTS/feral_resident/data/db/feral_eternal.db")
            for name in ("feral_search", "hop", "retrieve", "talk")
        ],
        ("AGENTS/cat_chat/examples/stress_tests/test_isotemporal_feral.py",
         "AGENTS/feral_resident/data/db/feral_eternal.db"),
        ("AGENTS/cat_chat/examples/utils/check_db.py",
         "AGENTS/cat_chat/examples/test_chats/cipher_marathon_1768949450.db"),
    ],
)
def test_archived_database_readers(source: str, relative: str, tmp_path: Path) -> None:
    """Check the real path expressions without opening the user's databases."""
    import ast
    import sqlite3

    script = LAB / source
    tree = ast.parse(script.read_text(encoding="utf-8"))
    values = {
        target.id: stmt.value
        for stmt in tree.body if isinstance(stmt, ast.Assign)
        for target in stmt.targets if isinstance(target, ast.Name)
    }
    root = values["_LAB"]
    assert ast.unparse(root).startswith("Path(__file__).resolve().parents[")
    assert script.resolve().parents[ast.literal_eval(root.slice)] == LAB
    calls = [
        node for node in ast.walk(tree) if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "sqlite3.connect"
    ]
    assert calls
    for call in calls:
        uri = call.args[0]
        assert isinstance(uri, ast.BinOp) and isinstance(uri.op, ast.Add)
        name = uri.left.func.value.id
        assert ast.unparse(uri.left) == f"{name}.as_uri()"
        assert ast.unparse(values[name]) == f"_LAB / {relative!r}"
        assert any(kw.arg == "uri" and ast.literal_eval(kw.value) for kw in call.keywords)
        missing = tmp_path / "archived database.db"
        with pytest.raises(sqlite3.OperationalError):
            sqlite3.connect(missing.as_uri() + ast.literal_eval(uri.right), uri=True)
        assert not missing.exists()


def test_formula_inputs_and_generated_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _load(LAB / "_lib/env_paths.py", "formula_env_paths")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("THOUGHT_OUTPUT_DIR", str(tmp_path / "output"))
    dest = paths.output_file("formula/v2_2/q48_riemann/angles_sample.json")
    assert dest == tmp_path / "output/formula/v2_2/q48_riemann/angles_sample.json"
    assert dest.parent.is_dir() and not dest.exists()
    with pytest.raises(ValueError):
        paths.output_file("../outside/result.json")
    assert not (tmp_path / "outside").exists()
    assert not (tmp_path / "THOUGHT").exists()
    assert (FORMULA / "baselines/v2/shared/formula.py").is_file()
    assert (FORMULA / "baselines/v2_2/q48_riemann/zeros_500.json").is_file()
    assert (FORMULA / "data/v4/qec_precision_sweep/v8/results/v8_depol/sweep.json").is_file()


def test_runner_model_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _load(LAB / "_lib/env_paths.py", "runner_env_paths")
    monkeypatch.setenv("THOUGHT_LLM_API_URL", "http://localhost:5000/v1/")
    assert paths.llm_chat_url() == "http://localhost:5000/v1/chat/completions"
    monkeypatch.delenv("THOUGHT_LLM_MODEL", raising=False)
    for default in ("zai-org/glm-4.7-flash", "nemotron-3-nano-30b-a3b"):
        assert paths.llm_model(default) == default
    for override in ("local-test", ""):
        monkeypatch.setenv("THOUGHT_LLM_MODEL", override)
        assert paths.llm_model("fallback") == override


def test_relocated_import_targets() -> None:
    pipeline = LAB / "EIGEN_HOLO/holo/weights/pipeline/03_adapter"
    for module in ("gguf_backend", "flat_llm_adapter"):
        assert (pipeline / f"{module}.py").is_file()
    scripts = [
        FORMULA / "baselines/v4/phase4b/lfm_adapter.py",
        LAB / "EIGEN_HOLO/holo/compression/llm_spectral/auto_feedback/auto_feedback.py",
    ]
    for script in scripts:
        assert pipeline.relative_to(LAB).as_posix() in script.read_text(encoding="utf-8")
    vector_lib = LAB / "EIGEN_HOLO/eigen_buddy/vector_communication/lib"
    assert (vector_lib / "large_anchor_generator.py").is_file()
    for script in (FORMULA / "baselines/v2_2").rglob("verify*.py"):
        source = script.read_text(encoding="utf-8")
        assert "EIGEN_ALIGNMENT/vector-communication/lib" not in source
