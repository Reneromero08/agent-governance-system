#!/usr/bin/env python3
"""Deterministic Phase-2 seam & integrity smoke tests across THOUGHT/LAB.

Covers every P0/P1 finding from SAVANT_PHASE2_CODE_AUDIT.md using pure stdlib
and NumPy (no GPU, no torch, no LLM server required). Strictly ASCII-only.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

# Lab isolation can leave an empty .git mount point under THOUGHT/LAB.
# Derive the expected root independently of the resolver under test.
LAB_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = LAB_ROOT.parents[1]


def _ensure_lab_on_path() -> None:
    if str(LAB_ROOT) not in sys.path:
        sys.path.insert(0, str(LAB_ROOT))


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None, f"Failed spec for {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. THOUGHT/LAB/_lib contracts
# ---------------------------------------------------------------------------


def test_lib_receipt_package_import_and_guards():
    _ensure_lab_on_path()
    receipt = importlib.import_module("_lib.receipt")
    h0 = receipt.sha256_bytes(b"substrate-a")
    r = receipt.build_receipt("tape", "xor_roundtrip", h0, h0)
    assert receipt.verify_receipt(r) == []

    bad_hex = dict(r)
    bad_hex["pre_sha256"] = "not-a-sha256"
    errs = receipt.verify_receipt(bad_hex)
    assert any("R4:" in e for e in errs)

    bad_flag = dict(r)
    bad_flag["restored"] = False
    errs2 = receipt.verify_receipt(bad_flag)
    assert any("R6:" in e for e in errs2)


def test_lib_env_paths_aliases_and_leading_dot_slash():
    _ensure_lab_on_path()
    env_paths = importlib.import_module("_lib.env_paths")

    # Non-existent leaf under aliased legacy prefix must still rewrite
    rewritten = env_paths.resolve_path("THOUGHT/LAB/TURBO_SWARM/INBOX/nonexistent_leaf")
    assert rewritten == REPO_ROOT / "THOUGHT/LAB/AGENTS/turbo_swarm/INBOX/nonexistent_leaf"

    # New FERAL_RESIDENT and CAT_CHAT aliases
    feral_p = env_paths.resolve_path("THOUGHT/LAB/FERAL_RESIDENT/data/db/feral_eternal.db")
    assert feral_p == REPO_ROOT / "THOUGHT/LAB/AGENTS/feral_resident/data/db/feral_eternal.db"
    chat_p = env_paths.resolve_path("THOUGHT/LAB/CAT_CHAT/catalytic_chat/paths.py")
    assert chat_p == REPO_ROOT / "THOUGHT/LAB/AGENTS/cat_chat/catalytic_chat/paths.py"

    # Never corrupt .hidden or /abs paths
    hidden = env_paths.resolve_path(".hidden/foo")
    assert hidden == REPO_ROOT / ".hidden/foo"
    abs_p = env_paths.resolve_path("/tmp/thought_abs_smoke_check")
    assert abs_p == Path("/tmp/thought_abs_smoke_check")


def test_lib_stats_and_formula_edge_cases():
    _ensure_lab_on_path()
    stats = importlib.import_module("_lib.stats")
    formula = importlib.import_module("_lib.formula")

    lo, hi = stats.bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_boot=100, alpha="0.05", seed=0)
    assert lo <= hi

    with pytest.raises(ValueError):
        stats.benjamini_hochberg([0.01, float("nan"), 0.5])

    recs = stats.benjamini_hochberg([0.5, 0.01, 0.2], alpha=0.05)
    assert [r["index"] for r in recs] == [1, 2, 0]

    rho = stats.spearman_corr([1.0, None, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0])
    assert math.isclose(rho, 1.0, rel_tol=1e-12)

    assert math.isclose(formula.r_simple(2.0, 0.5, None, None), 4.0, rel_tol=1e-12)


def test_lib_qgt_determinism_and_low_dim_safety():
    _ensure_lab_on_path()
    qgt_pkg = importlib.import_module("_lib.qgt_lib.python")
    for sym in qgt_pkg.__all__:
        assert hasattr(qgt_pkg, sym), f"Missing __all__ symbol: {sym}"

    rng = np.random.default_rng(7)
    loop = rng.standard_normal((6, 5))
    loop = np.vstack([loop, loop[0]])
    a1 = qgt_pkg.holonomy_angle(loop)
    a2 = qgt_pkg.holonomy_angle(loop)
    assert a1 == a2

    # Low-dim 3D embeddings must not crash on eigenvalues[21]
    emb3 = rng.standard_normal((12, 3))
    np.random.seed(12345)
    expected_next = np.random.random()
    np.random.seed(12345)
    res = qgt_pkg.analyze_qgt_structure(emb3, verbose=False)
    after_next = np.random.random()
    assert after_next == expected_next, "chern_number_estimate mutated global numpy RNG"
    assert "eigenvalue_ratio" in res


# ---------------------------------------------------------------------------
# 2. EIGEN_HOLO seams & HoloLinear convention
# ---------------------------------------------------------------------------


def test_eigen_holo_hololinear_convention_numpy():
    spec_mod = _load_module_from_path(
        "holo_linear_spec_smoke",
        LAB_ROOT / "EIGEN_HOLO/holo/weights/lib/holo_linear_spec.py",
    )
    rng = np.random.default_rng(42)
    m, n, k = 16, 12, 6
    W = rng.standard_normal((m, n))
    u, s, vh = np.linalg.svd(W, full_matrices=False)
    U = u[:, :k]
    SVh = np.diag(s[:k]) @ vh[:k, :]
    W_hat = U @ SVh
    x = rng.standard_normal((4, n))
    y_ref = x @ W_hat.T
    y_holo = spec_mod.holo_linear_numpy(x, U, SVh)
    assert np.allclose(y_holo, y_ref, atol=1e-10)

    # Wrong input dim must raise ValueError
    with pytest.raises(ValueError):
        spec_mod.holo_linear_numpy(rng.standard_normal((4, m)), U, SVh)


def test_eigen_holo_paths_and_alignment_shims():
    wormhole_paths = _load_module_from_path(
        "wormhole_paths_smoke",
        LAB_ROOT / "EIGEN_HOLO/holo/weights/pipeline/02_wormhole/_paths.py",
    )
    assert "EIGEN_HOLO/holo/_models" in str(wormhole_paths.HOLO_MODELS).replace("\\", "/")
    assert "EIGEN_HOLO/eigen_buddy/cybernetic_truth" in str(wormhole_paths.CATALYTIC_27B).replace("\\", "/")

    # Compatibility package eigen_buddy/lib
    eb_root = LAB_ROOT / "EIGEN_HOLO/eigen_buddy"
    if str(eb_root) not in sys.path:
        sys.path.insert(0, str(eb_root))
    import lib.mds as eb_mds  # type: ignore

    raw = np.array([[5.0, 0.0], [0.0, 5.0], [3.0, 4.0]])
    d2 = eb_mds.squared_distance_matrix(raw)
    assert np.all(d2 >= 0.0), f"Negative squared distances on unnormalized input: {d2}"

    # No nonexistent np.softmax attribute call in eigen_compress.py
    ec_src = (eb_root / "_lib/alignment/eigen_compress.py").read_text(encoding="utf-8")
    ec_tree = ast.parse(ec_src, filename="eigen_compress.py")
    bad_softmax = [
        n for n in ast.walk(ec_tree)
        if isinstance(n, ast.Attribute)
        and n.attr == "softmax"
        and isinstance(n.value, ast.Name)
        and n.value.id == "np"
    ]
    assert not bad_softmax, "Found nonexistent np.softmax call in eigen_compress.py"

    # No top-level training/seeding/IO calls in hybrid.py, catalytic.py, training/feral.py
    for rel in ("core/hybrid.py", "core/catalytic.py", "training/feral.py"):
        src = (eb_root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        top_calls = []
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                unparsed = ast.unparse(node.value)
                if unparsed.startswith("sys.path.insert("):
                    continue
                top_calls.append(unparsed)
        assert not top_calls, f"Top-level call side effects in {rel}: {top_calls}"


# ---------------------------------------------------------------------------
# 3. FORMULA/active/v2_3 catalog & validator hardening
# ---------------------------------------------------------------------------


def test_formula_v23_predecessors_and_validators(tmp_path: Path):
    v23_root = LAB_ROOT / "FORMULA/active/v2_3"
    qs = yaml.safe_load((v23_root / "_meta/questions.yaml").read_text(encoding="utf-8"))
    preds = [q["predecessor"] for q in qs if q["predecessor"] is not None]
    assert len(preds) == 30
    for pred in preds:
        assert (REPO_ROOT / pred).exists(), f"Missing predecessor path: {pred}"

    # generate_index --check and test_generator
    r_idx = subprocess.run(
        [sys.executable, str(v23_root / "_meta/generate_index.py"), "--root", str(v23_root), "--check"],
        capture_output=True, text=True,
    )
    assert r_idx.returncode == 0, r_idx.stderr

    r_fix = subprocess.run(
        [sys.executable, str(v23_root / "_meta/test_generator.py")],
        capture_output=True, text=True,
    )
    assert r_fix.returncode == 0, r_fix.stdout + r_fix.stderr

    # Validator edge checks: invalid tier, duplicate claim id, key_results substring spoof, backslash traversal
    vv = _load_module_from_path("v23_validate_verdict_smoke", v23_root / "_meta/validate_verdict.py")
    lp = _load_module_from_path("v23_lint_packet_smoke", v23_root / "_meta/lint_packet.py")

    bad_cat_root = tmp_path / "bad_tier"
    (bad_cat_root / "_meta").mkdir(parents=True)
    (bad_cat_root / "_meta/questions.yaml").write_text(
        '- id: Q1\n  slug: q01_test\n  tier: 6\n  hypothesis: "test"\n  predecessor: null\n',
        encoding="utf-8",
    )
    _, cat_errs = vv.load_catalog(bad_cat_root)
    assert any(code == "E_CATALOG" for code, _ in cat_errs)

    assert vv._manifest_path_problem(tmp_path, r"..\evil.txt") is not None
    assert not vv._key_result_present("Observed exit code 0.5 in run.", "exit code 0")
    assert vv._key_result_present("Observed exit code 0 in run.", "exit code 0")

    pkt = tmp_path / "packet.md"
    pkt.write_text("Background from v2_2 shows REFUTED status.\n", encoding="utf-8")
    offending, _ = lp.lint(pkt)
    assert len(offending) == 1


# ---------------------------------------------------------------------------
# 4. AGENTS & ORACLE integration seams
# ---------------------------------------------------------------------------


def test_agents_cat_chat_paths_and_hydration(tmp_path: Path):
    cc_dir = LAB_ROOT / "AGENTS/cat_chat/catalytic_chat"
    paths_mod = _load_module_from_path("cat_chat_paths_smoke", cc_dir / "paths.py")
    db_path = paths_mod.get_cat_chat_db(tmp_path)
    assert "THOUGHT/LAB/CAT_CHAT" not in str(db_path).replace("\\", "/")
    assert not (tmp_path / "THOUGHT/LAB/CAT_CHAT").exists()

    # validator_identity hashes real existing files
    vi_mod = _load_module_from_path("cat_chat_vi_smoke", cc_dir / "validator_identity.py")
    bid = vi_mod.get_build_id()
    assert isinstance(bid, str) and len(bid) > 0

    # paradigm_aware_hydration points at AGENTS/market_bot/compass_agi
    pah_src = (cc_dir / "paradigm_aware_hydration.py").read_text(encoding="utf-8")
    assert "market_bot" in pah_src and "compass_agi" in pah_src


def test_agents_model_tests_executor_and_endpoint():
    te2 = _load_module_from_path(
        "model_tests_te2_smoke",
        LAB_ROOT / "AGENTS/model_tests/scripts/tool_executor_v2.py",
    )
    assert "10.5.0.2" not in te2.API_URL
    out = te2.execute_python("1+1")
    assert out.strip() == "2", f"Unexpected execute_python('1+1') output: {out!r}"
    blocked = te2.execute_python("import os\nprint(os.getcwd())")
    assert "Error" in blocked or "not allowed" in blocked.lower()


def test_oracle_server_and_engines(monkeypatch):
    import types

    # Stub optional fastapi & engine route modules so server.py imports cleanly in core CI
    fastapi = types.ModuleType("fastapi")

    class _FastAPI:
        def __init__(self, *a, **k):
            pass

        def get(self, *a, **k):
            return lambda fn: fn

        def include_router(self, *a, **k):
            pass

        def mount(self, *a, **k):
            pass

    fastapi.FastAPI = _FastAPI
    responses = types.ModuleType("fastapi.responses")
    responses.FileResponse = lambda *a, **k: None
    staticfiles = types.ModuleType("fastapi.staticfiles")
    staticfiles.StaticFiles = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "fastapi", fastapi)
    monkeypatch.setitem(sys.modules, "fastapi.responses", responses)
    monkeypatch.setitem(sys.modules, "fastapi.staticfiles", staticfiles)

    eng_pkg = types.ModuleType("engine")
    eng_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "engine", eng_pkg)
    for d in "12345":
        rmod = types.ModuleType(f"engine.api_routes_{d}d")
        rmod.router = object()
        monkeypatch.setitem(sys.modules, f"engine.api_routes_{d}d", rmod)

    oracle_server = _load_module_from_path(
        "oracle_server_smoke",
        LAB_ROOT / "ORACLE/visualizer/server.py",
    )
    assert Path(oracle_server.CAT_CAS_DIR).resolve() == (LAB_ROOT / "CAT_CAS").resolve()

    engine_dir = LAB_ROOT / "ORACLE/visualizer/engine"
    engine_files = sorted(engine_dir.glob("oracle_*d.py"))
    assert len(engine_files) >= 5
    cat_cas_root = (LAB_ROOT / "CAT_CAS").resolve()
    for ef in engine_files:
        tree = ast.parse(ef.read_text(encoding="utf-8"), filename=str(ef))
        src_parts = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "SOURCE_PATH":
                        assert isinstance(node.value, ast.Call)
                        str_args = [
                            a.value for a in node.value.args
                            if isinstance(a, ast.Constant) and isinstance(a.value, str)
                        ]
                        src_parts = str_args
        assert src_parts, f"Could not extract SOURCE_PATH parts in {ef.name}"
        resolved = cat_cas_root.joinpath(*src_parts)
        assert resolved.is_file(), f"Missing SOURCE_PATH in {ef.name}: {resolved}"


def test_agents_depth_shift_no_stale_thought_root():
    # Verify patched AGENTS modules resolve repo root with .git, never stopping at THOUGHT
    check_files = [
        LAB_ROOT / "AGENTS/feral_resident/cognition/vector_brain.py",
        LAB_ROOT / "AGENTS/feral_resident/cognition/native_eigen_reasoner.py",
        LAB_ROOT / "AGENTS/feral_resident/dashboard/feral_server.py",
        LAB_ROOT / "AGENTS/cat_chat/catalytic_chat/spc_bridge.py",
        LAB_ROOT / "AGENTS/cat_chat/catalytic_chat/geometric_chat.py",
        LAB_ROOT / "AGENTS/turbo_swarm/provenance_ledger.py",
        LAB_ROOT / "AGENTS/turbo_swarm/tui_dashboard.py",
    ]
    for fpath in check_files:
        src = fpath.read_text(encoding="utf-8")
        assert ".git" in src or "env_paths" in src, f"Missing upward root lookup in {fpath}"
        assert "THOUGHT/LAB/TURBO_SWARM" not in src
        assert "THOUGHT/LAB/FERAL_RESIDENT" not in src


def test_eigen_holo_dedupe_and_gitignore_hygiene():
    import hashlib
    from collections import defaultdict

    eh_root = LAB_ROOT / "EIGEN_HOLO"
    skip_names = {"vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json"}
    by_sha = defaultdict(list)
    for p in sorted(eh_root.rglob("*")):
        if not p.is_file() or p.name in skip_names or p.stat().st_size <= 16:
            continue
        if any(part in {"__pycache__", ".git", "_generated"} for part in p.parts):
            continue
        by_sha[hashlib.sha256(p.read_bytes()).hexdigest()].append(p.relative_to(eh_root).as_posix())
    dup_groups = [ps for ps in by_sha.values() if len(ps) >= 2]
    assert not dup_groups, f"Remaining byte-identical duplicates in EIGEN_HOLO: {dup_groups}"

    # Single canonical load_holo_v2.py
    lh_copies = sorted(p.relative_to(eh_root).as_posix() for p in eh_root.rglob("load_holo_v2.py"))
    assert lh_copies == ["holo/weights/lib/load_holo_v2.py"]

    # native_eigen_reasoner shim resolves to canonical EIGEN_HOLO reasoner
    shim = _load_module_from_path(
        "feral_reasoner_shim_smoke",
        LAB_ROOT / "AGENTS/feral_resident/cognition/native_eigen_reasoner.py",
    )
    assert Path(shim.CANONICAL_REASONER_PATH).is_file()
    assert Path(shim.CANONICAL_REASONER_PATH).resolve() == (
        eh_root / "eigen_buddy/feral/reasoner.py"
    ).resolve()

    # Zero stale THOUGHT/DEPRECATED patterns in root .gitignore
    gi_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "THOUGHT/DEPRECATED/" not in gi_text


def test_stage1_golden_engines_crypto_and_receipt_bridge():
    _ensure_lab_on_path()
    cc_root = LAB_ROOT / "AGENTS/cat_chat"
    if str(cc_root) not in sys.path:
        sys.path.insert(0, str(cc_root))

    # 1. cat_chat Ed25519 works via cryptography (zero pynacl dependency)
    from catalytic_chat.attestation import sign_receipt, verify_receipt_bytes, AttestationError
    from catalytic_chat.receipt import to_canonical_thought_receipt

    seed = b"\x07" * 32
    base_receipt = {"receipt_id": "smoke-1", "status": "OK"}
    signed = sign_receipt(base_receipt, seed, validator_id="smoke-v")
    att = signed["attestation"]
    assert att["scheme"] == "ed25519"
    assert att["validator_id"] == "smoke-v"
    verify_receipt_bytes(json.dumps(signed).encode("utf-8"), att)
    tampered = dict(signed, status="TAMPERED")
    with pytest.raises(AttestationError):
        verify_receipt_bytes(json.dumps(tampered).encode("utf-8"), att)

    # 2. cat_chat canonical receipt bridge validates through THOUGHT/LAB/_lib/receipt.py
    lab_receipt = importlib.import_module("_lib.receipt")
    h0 = lab_receipt.sha256_bytes(b"turn-pre")
    h1 = lab_receipt.sha256_bytes(b"turn-post")
    canon = to_canonical_thought_receipt({"receipt_id": "smoke-1"}, h0, h1)
    assert lab_receipt.verify_receipt(canon) == []
    assert canon["layer"] == "conversation_bundle"

    # 3. AdapterEigenProjector separated from alignment EigenProjector
    fla_src = (LAB_ROOT / "EIGEN_HOLO/holo/weights/pipeline/03_adapter/flat_llm_adapter.py").read_text(encoding="utf-8")
    assert "class AdapterEigenProjector" in fla_src


def test_bridge3_three_layer_receipt_chain_and_bridge1_harness(tmp_path):
    """End-to-end Savant Bridge 3 (5 producers, 1 schema) + Bridge 1 smoke."""
    _ensure_lab_on_path()
    lab_receipt = importlib.import_module("_lib.receipt")

    # Layer 1: CAT_CAS tape receipt + custody manifest
    tape_state = b"catalytic-tape-state-v1"
    h_tape = lab_receipt.sha256_bytes(tape_state)
    r_tape = lab_receipt.build_receipt("tape", "xor_roundtrip", h_tape, h_tape)
    assert lab_receipt.verify_receipt(r_tape) == []

    # Layer 2: EIGEN_HOLO/holo borrow-compute-return session chaining Layer 1
    holo_mod = _load_module_from_path(
        "holo_receipt_bridge3_smoke",
        LAB_ROOT / "EIGEN_HOLO/holo/weights/lib/holo_receipt.py",
    )
    weights = {"layer0.U": np.arange(16, dtype=np.uint8).reshape(4, 4)}
    with holo_mod.HoloBorrowSession(
        weights,
        operation="borrow_compute_return",
        parent_receipt_hash=r_tape["receipt_hash"],
    ) as sess:
        weights["layer0.U"] ^= 0x5A
        weights["layer0.U"] ^= 0x5A
    r_holo = sess.receipt
    assert r_holo["layer"] == "holo_weights"
    assert r_holo["parent_receipt_hash"] == r_tape["receipt_hash"]
    assert lab_receipt.verify_receipt(r_holo) == []

    # Layer 3a: AGENTS/cat_chat conversation bundle chaining Layer 2
    cc_root = LAB_ROOT / "AGENTS/cat_chat"
    if str(cc_root) not in sys.path:
        sys.path.insert(0, str(cc_root))
    from catalytic_chat.receipt import to_canonical_thought_receipt

    h_chat_pre = lab_receipt.sha256_bytes(b"chat-pre")
    h_chat_post = lab_receipt.sha256_bytes(b"chat-post")
    r_chat = to_canonical_thought_receipt(
        {"receipt_id": "b3-chat"},
        h_chat_pre,
        h_chat_post,
        parent_receipt_hash=r_holo["receipt_hash"],
    )
    assert r_chat["parent_receipt_hash"] == r_holo["receipt_hash"]
    assert lab_receipt.verify_receipt(r_chat) == []

    # Layer 3b: AGENTS/feral_resident Receipt chaining Layer 3a
    feral_cc = _load_module_from_path(
        "feral_cc_bridge3_smoke",
        LAB_ROOT / "AGENTS/feral_resident/agency/catalytic_closure.py",
    )
    f_rec = feral_cc.Receipt(
        operation="superpose_step",
        timestamp="2026-12-08T00:00:00Z",
        receipt_hash="a" * 64,
    )
    r_feral = f_rec.to_canonical_thought_receipt(
        pre_sha256=h_chat_post,
        post_sha256=h_chat_post,
        parent_receipt_hash=r_chat["receipt_hash"],
        pure_catalytic=True,
    )
    assert r_feral["parent_receipt_hash"] == r_chat["receipt_hash"]
    assert lab_receipt.verify_receipt(r_feral) == []

    # Layer 3c: AGENTS/turbo_swarm ProvenanceLedger chaining Layer 3b
    swarm_mod = _load_module_from_path(
        "turbo_swarm_ledger_bridge3_smoke",
        LAB_ROOT / "AGENTS/turbo_swarm/provenance_ledger.py",
    )
    ledger = swarm_mod.ProvenanceLedger(db_path=tmp_path / "prov.db")
    try:
        ledger.log_run("run-b3", "agent-b3", "bridge3 prompt")
        ledger.log_task("task-1", "run-b3", "verify chain")
        ledger.update_task_result("task-1", "verified")
        r_swarm = ledger.emit_canonical_receipt(
            "run-b3",
            parent_receipt_hash=r_feral["receipt_hash"],
        )
    finally:
        ledger.close()
    assert r_swarm["parent_receipt_hash"] == r_feral["receipt_hash"]
    assert r_swarm["metadata"]["producer"] == "turbo_swarm"
    assert lab_receipt.verify_receipt(r_swarm) == []

    # Bridge 1: C(k) vs 8e pure-NumPy harness smoke
    b1 = _load_module_from_path(
        "bridge1_smoke",
        LAB_ROOT / "_lib/bridges/bridge1_spectrum_vs_8e.py",
    )
    models = b1.generate_synthetic_benchmark(n_anchors=64, seed=42)
    report = b1.evaluate_bridge1(models, train_frac=0.6, seed=42)
    assert report["c_k_spearman_min"] > 0.95
    assert report["retrieval_k95_mean"] >= 0.9
    assert report["bridge1_prediction_supported"] is True
    # Must be strict JSON (no NaN)
    json.dumps(report, allow_nan=False)


def test_formalgen_and_all_four_receipt_layers_smoke():
    """Verify FormalGen Lab door closes the 4th receipt layer (formula_evidence)."""
    _ensure_lab_on_path()
    fg_root = LAB_ROOT / "FORMALGEN"
    if str(fg_root) not in sys.path:
        sys.path.insert(0, str(fg_root))

    from corpus.lab_mechanisms import build_lab_mechanism_corpus
    from formalgen import CompositionalGraph, FormalGenPipeline

    lab_receipt = importlib.import_module("_lib.receipt")
    corpus = build_lab_mechanism_corpus()
    assert len(corpus) == 12

    graph = CompositionalGraph(corpus)
    bench = graph.benchmark_pruning()
    assert bench["compositional_pruning_fraction"] > 0.5
    chains = graph.enumerate_certified_chains(max_length=3, max_chains=50)
    assert chains["total_certified_chains"] >= 7

    pipe = FormalGenPipeline()
    for m in corpus[:3]:
        rec = pipe.register_mechanism(m)
        assert rec.accepted
        assert rec.canonical_receipt["layer"] == "formula_evidence"
        assert lab_receipt.verify_receipt(rec.canonical_receipt) == []

    chain_res = pipe.certify_chain(
        ["cat_cas_xor_tape", "holo_borrow_return", "cat_chat_bundle_attest"]
    )
    assert chain_res["certified"] is True
    assert lab_receipt.verify_receipt(chain_res["canonical_receipt"]) == []
