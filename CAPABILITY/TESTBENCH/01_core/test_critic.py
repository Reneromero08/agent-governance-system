"""Unit tests for CAPABILITY/TOOLS/governance/critic.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CAPABILITY.TOOLS.governance import critic


def test_check_canon_changelog_flags_missing_changelog() -> None:
    violations = critic.check_canon_changelog(["LAW/CANON/CONSTITUTION/CONTRACT.md"])
    assert len(violations) == 1
    assert "CHANGELOG.md" in violations[0]


def test_check_canon_changelog_passes_when_changelog_updated() -> None:
    assert (
        critic.check_canon_changelog(
            ["LAW/CANON/CONSTITUTION/CONTRACT.md", "CHANGELOG.md"]
        )
        == []
    )
    assert critic.check_canon_changelog(["CAPABILITY/TOOLS/ags.py"]) == []


def test_is_critic_ignored_glob_and_dir_prefix() -> None:
    patterns = [
        "THOUGHT/LAB/CAT_CAS/foo/*.py",
        "THOUGHT/LAB/CAT_CAS/bar/**",
    ]
    assert critic._is_critic_ignored("THOUGHT/LAB/CAT_CAS/foo/exp.py", patterns)
    assert critic._is_critic_ignored(r"THOUGHT\LAB\CAT_CAS\foo\exp.py", patterns)
    assert critic._is_critic_ignored("THOUGHT/LAB/CAT_CAS/bar/sub/deep.py", patterns)
    assert not critic._is_critic_ignored("THOUGHT/LAB/CAT_CAS/other/exp.py", patterns)


def test_get_changed_files_rejects_unsafe_diff_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CRITIC_DIFF_RANGE", "HEAD~1; rm -rf /")
    with pytest.raises(ValueError):
        critic.get_changed_files()


def test_cat_cas_manifesto_helpers_detect_real_violations() -> None:
    # M-5: hardening gate without null/baseline
    bad_m5 = "print('HARDENING GATE 1: PASS')\n"
    good_m5 = "print('HARDENING GATE 1: PASS')\nassert score > shuffled_score\n"
    assert critic._missing_null_model_check(bad_m5, "exp.py")
    assert not critic._missing_null_model_check(good_m5, "exp.py")

    # M-8: ceremonial tape appending without XOR
    bad_m8 = (
        "class CatalyticTape:\n"
        "    def record_operation(self, op):\n"
        "        self.history_stack.append(op)\n"
    )
    good_m8 = (
        "class CatalyticTape:\n"
        "    def record_operation(self, idx, val):\n"
        "        self.history_stack.append(idx)\n"
        "        self.tape[idx] ^= val\n"
    )
    assert critic._ceremonial_record_check(bad_m8, "tape.py")
    assert not critic._ceremonial_record_check(good_m8, "tape.py")

    # M-4: NxN matrix claiming SAT
    bad_m4 = "def solve_3SAT(N):\n    H = np.zeros((N, N))\n"
    assert critic._nxn_compression_check(bad_m4, "sat.py")
    assert not critic._nxn_compression_check("H = np.zeros((N, N))\n", "linear.py")


_GATE_COUNT = 'summary = dict(gate=sum(row["passed"] for row in rows))'
_CIRCUIT_CHECK = 'assert run["errs"] == 0 and run["rest"] == 0, f"Gate failed: {run}"'


_ROUTING_NOTE = "# gate 1 sends the complement, 2 the current state, 3 all."


def test_m5_routing_comment_only() -> None:
    check = critic._missing_null_model_check
    assert not check(_ROUTING_NOTE, "exp.py")
    assert check(repr(_ROUTING_NOTE), "exp.py")
    assert check(_ROUTING_NOTE + " Gate 3 failed", "exp.py")
    assert check('print("Gate 2")  ' + _ROUTING_NOTE, "exp.py")
    assert check("# Gate 1 sends the score to the next stage", "exp.py")


@pytest.mark.parametrize("source", [
    '"delegate262.json verify.py CompassDisk.lean"',
    '"conjugate 2-i"',
    '"CONJUGATE 2-i"',
    '"8-gate 7-query reversible circuit"',
    'first_sample = n_gate - 100_000',
    _GATE_COUNT,
    'report = dict(live_gates_passed=[], active_candidates_promoted=[])',
    'label = "δ"; ' + _GATE_COUNT,
    _CIRCUIT_CHECK,
])
def test_m5_distinguishes_reporting_from_hardening(source: str) -> None:
    check = critic._missing_null_model_check
    assert not check(source, "exp.py")
    assert check(source + '\nprint("Gate failed")', "exp.py")
    assert check(source + '; print("GATE 2")', "exp.py")


@pytest.mark.parametrize("source", [
    'print("HARDENING GATE")',
    'print("8-gate 7-query circuit, GATE 2")',
    'gate_passed = score > 0.9',
    'dict(live_gates_passed=[score > 0.9])',
    'dict(live_gates_passed=[] if score < 0.9 else [1])',
    'dict(live_gates_passed=[], gate_failed=True)',
    'live_gates_passed = []',
    'dict(live_gates_passed=[]',
    'qualityGatePassed = score > 0.9',
    'print("GATE_3")',
    'gate = sum(row["passed"] for row in rows) > 5',
    'assert score > 0.9, "Gate failed"',
    'assert run["errs"] == 0 and run["rest"] < 1, "Gate failed"',
    'assert a["errs"] == 0 and b["rest"] == 0, f"Gate failed: {a}"',
    'assert a["errs"] == 0 and a["rest"] < 1, f"Gate failed: {a}"',
    'assert run["errs"] == 0 and run["rest"] == 0, "HARDENING GATE 1 failed"',
    _CIRCUIT_CHECK + '; print("Gate failed")',
    _GATE_COUNT + '; gate_failed = True',
    'print("Gate failed"',  # Incomplete source must still be checked.
])
def test_m5_preserves_gate_findings(source: str) -> None:
    assert critic._missing_null_model_check(source, "exp.py")


@pytest.mark.parametrize("call", ["print", "log_and_print"])
def test_m6_distinguishes_versions_from_measurements(call: str) -> None:
    check = critic._missing_statistics_check
    assert not check(f'{call}("Lean 4.35.0 Kernel Verification", flush=True)', "exp.py")
    for text in ("0.91", "Lean 4.35.0 score 0.91", "0.91 with v1.2.34"):
        source = f'{call}("{text}")'
        assert check(source, "exp.py")
        assert not check(source + '\nprint("p=0.02")', "exp.py")


def test_check_cat_cas_manifesto_is_diff_scoped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cat_cas = tmp_path / "THOUGHT" / "LAB" / "CAT_CAS"
    cat_cas.mkdir(parents=True)
    bad = cat_cas / "bad_exp.py"
    bad.write_text("print('HARDENING GATE 1: PASS')\n", encoding="utf-8")

    monkeypatch.setattr(critic, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(critic, "CAT_CAS_DIR", cat_cas)
    monkeypatch.setattr(critic, "CRITICIGNORE_PATTERNS", [])
    # pytest tmp_path contains 'test_' in parent path; bypass path-substring filter for synthetic root
    monkeypatch.setattr(critic, "_is_cat_cas_script", lambda p: p.suffix == ".py")
    monkeypatch.delenv("CRITIC_FULL_CAT_CAS", raising=False)

    # Unrelated changed file must not scan CAT_CAS
    assert critic.check_cat_cas_manifesto(["CAPABILITY/TOOLS/ags.py"]) == []
    # Changed CAT_CAS file must be flagged
    hits = critic.check_cat_cas_manifesto(["THOUGHT/LAB/CAT_CAS/bad_exp.py"])
    assert any("M-5" in h for h in hits)
    # Respects .criticignore
    monkeypatch.setattr(
        critic, "CRITICIGNORE_PATTERNS", ["THOUGHT/LAB/CAT_CAS/bad_exp.py"]
    )
    assert critic.check_cat_cas_manifesto(["THOUGHT/LAB/CAT_CAS/bad_exp.py"]) == []


def test_check_output_roots_blocks_disallowed_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disallowed_prefix = "BU" + "ILD/"
    bad = tmp_path / "writer_bad.py"
    bad.write_text(f'OUT = "{disallowed_prefix}system_artifact.json"\n', encoding="utf-8")
    good = tmp_path / "writer_ok.py"
    good.write_text('OUT = "LAW/CONTRACTS/_runs/artifact.json"\n', encoding="utf-8")

    monkeypatch.setattr(critic, "PROJECT_ROOT", tmp_path)
    assert critic.check_output_roots(["writer_ok.py"]) == []
    violations = critic.check_output_roots(["writer_bad.py"])
    assert len(violations) == 1
    assert disallowed_prefix in violations[0]


def test_check_testbench_source_blocks_theater_and_heavy_ml() -> None:
    empty_test = "def test_stub():\n    '''docstring'''\n    pass\n"
    assert any("empty test body" in v for v in critic.check_testbench_source(empty_test, "t.py"))

    tautology = "def test_fake():\n    assert False or True\n"
    assert any("tautological" in v for v in critic.check_testbench_source(tautology, "t.py"))

    swallowed = (
        "def test_swallow():\n"
        "    try:\n"
        "        assert False\n"
        "    except AssertionError:\n"
        "        pass\n"
    )
    assert any("swallows AssertionError" in v for v in critic.check_testbench_source(swallowed, "t.py"))

    zero_tests = "def helper():\n    return 1\n"
    assert any("zero test_* functions" in v for v in critic.check_testbench_source(zero_tests, "t.py"))

    heavy_ml = "import sentence_transformers\ndef test_ok():\n    assert 1 == 1\n"
    assert any("forbidden heavy ML import" in v for v in critic.check_testbench_source(heavy_ml, "t.py"))

    clean = "def test_real():\n    assert 2 + 2 == 4\n"
    assert critic.check_testbench_source(clean, "t.py") == []


def test_check_testbench_hygiene_skips_quarantined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tb = tmp_path / "CAPABILITY" / "TESTBENCH"
    q = tb / "_quarantined"
    q.mkdir(parents=True)
    (q / "test_old.py").write_text("import torch\ndef test_stub():\n    pass\n", encoding="utf-8")
    (tb / "test_live.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    monkeypatch.setattr(critic, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(critic, "TESTBENCH_DIR", tb)
    assert critic.check_testbench_hygiene() == []


def test_check_adr_uniqueness_blocks_decisions_archive_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = tmp_path / "LAW" / "CONTEXT"
    (ctx / "decisions").mkdir(parents=True)
    (ctx / "archive").mkdir(parents=True)
    adr_body = (
        '---\nid: "ADR-036"\ntitle: "Test"\nstatus: "Accepted"\n'
        'date: "2026-01-01"\nconfidence: "High"\nimpact: "Low"\ntags: ["test"]\n---\n# ADR-036: Test\n'
    )
    (ctx / "decisions" / "ADR-036-new.md").write_text(adr_body, encoding="utf-8")
    (ctx / "archive" / "ADR-036-old.md").write_text(adr_body, encoding="utf-8")

    monkeypatch.setattr(critic, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(critic, "CONTEXT_DIR", ctx)
    hits = critic.check_adr_uniqueness()
    assert len(hits) == 1
    assert "Duplicate ADR ID ADR-036" in hits[0]


def test_schema_validator_enforces_date_format_and_required_id(tmp_path: Path) -> None:
    from CAPABILITY.TOOLS.governance import schema_validator

    adr_schema = REPO_ROOT / "CAPABILITY" / "MCP" / "schemas" / "governance" / "adr.schema.json"
    bad_date = tmp_path / "ADR-991-bad-date.md"
    bad_date.write_text(
        '---\nid: "ADR-991"\ntitle: "Bad Date"\nstatus: "Proposed"\n'
        'date: "not-a-date"\nconfidence: "Low"\nimpact: "Low"\ntags: ["test"]\n---\n# ADR-991: Bad Date\n',
        encoding="utf-8",
    )
    errs = schema_validator.validate_file(str(bad_date), str(adr_schema))
    assert errs and any("not-a-date" in e for e in errs)


def test_check_terminal_spawning_blocks_create_new_console(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cap = tmp_path / "CAPABILITY" / "TOOLS"
    cap.mkdir(parents=True)
    (cap / "bad.py").write_text(
        "import subprocess\nsubprocess.Popen(['echo'], creationflags=subprocess.CREATE_NEW_CONSOLE)\n",
        encoding="utf-8",
    )
    (cap / "good.py").write_text(
        "# comment mentioning gnome-terminal is fine\nimport subprocess\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(critic, "PROJECT_ROOT", tmp_path)
    hits = critic.check_terminal_spawning()
    assert len(hits) == 1
    assert "bad.py" in hits[0]


def test_terminal_scan_prunes_transient_runs_before_descent(tmp_path, monkeypatch):
    contracts = tmp_path / "LAW" / "CONTRACTS"
    runs = contracts / "_runs"
    runs.mkdir(parents=True)
    source = contracts / "_runs_helper"
    source.mkdir()
    (source / "bad.py").write_text("flags = subprocess.CREATE_NEW_CONSOLE\n")
    monkeypatch.setattr(critic, "PROJECT_ROOT", tmp_path)
    scandir = critic.os.scandir

    def checked(path):
        assert str(path) != str(runs), "must not enumerate live fixture output"
        return scandir(path)

    monkeypatch.setattr(critic.os, "scandir", checked)
    hits = critic.check_terminal_spawning()
    assert len(hits) == 1 and "bad.py" in hits[0]


def test_token_receipt_deterministic_hash_and_jobspec_schema_validation() -> None:
    import json
    from jsonschema import Draft7Validator
    from CAPABILITY.PRIMITIVES.token_receipt import TokenReceipt, TokenizerInfo

    tok = TokenizerInfo(library="word-count-proxy", encoding="fallback", version="1.0")
    r1 = TokenReceipt(
        operation="scl_decode",
        tokens_in=5,
        tokens_out=2,
        baseline_equiv=100,
        tokenizer=tok,
        timestamp_utc="2026-12-06T00:00:01Z",
    )
    r2 = TokenReceipt(
        operation="scl_decode",
        tokens_in=5,
        tokens_out=2,
        baseline_equiv=100,
        tokenizer=tok,
        timestamp_utc="2026-12-06T00:05:09Z",
    )
    assert r1.receipt_hash == r2.receipt_hash

    jobspec_schema = json.loads((REPO_ROOT / "LAW" / "SCHEMAS" / "jobspec.schema.json").read_text(encoding="utf-8"))
    jobspec_ok = json.loads(
        (REPO_ROOT / "LAW" / "CONTRACTS" / "fixtures" / "catalytic" / "phase0" / "valid" / "jobspec_ok.json").read_text(
            encoding="utf-8"
        )
    )
    jobspec_ok["token_receipt"] = r1.to_dict()
    errors = list(Draft7Validator(jobspec_schema).iter_errors(jobspec_ok))
    assert errors == []


def test_elo_engine_salvaged_fixes(tmp_path: Path) -> None:
    from CAPABILITY.PRIMITIVES.elo_db import EloDatabase
    from CAPABILITY.PRIMITIVES.elo_engine import EloEngine

    db = EloDatabase(str(tmp_path / "elo.db"))
    try:
        engine = EloEngine(db, updates_log_path=str(tmp_path / "elo_updates.jsonl"))
        # Repeated losses reach VERY_LOW (< 800) instead of being clamped unreachable at 800
        score = 1000.0
        for _ in range(40):
            score = engine.update_elo("file", "stale.md", outcome=0.0, opponent_elo=600.0)
        assert 600.0 <= score < 800.0
        assert engine.get_tier(score) == "VERY_LOW"
        assert db.get_entity("file", "stale.md") is not None

        # Search log cursor prevents replaying the same entry twice
        search_log = tmp_path / "search_log.jsonl"
        search_log.write_text(
            '{"timestamp": "2026-12-06T01:00:00Z", "tool": "cortex_query", "results": [{"file_path": "AGENTS.md", "rank": 1}]}\n',
            encoding="utf-8",
        )
        assert engine.process_search_log(str(search_log)) == 1
        assert engine.process_search_log(str(search_log)) == 0
    finally:
        db.close()


@pytest.mark.parametrize("mention", [
    "# null baseline", "print('shuffle')", "baseline = 42", "subprocess.DEVNULL",
    "assert baseline == baseline", "assert baseline > 0", "shuffle(items)",
])
def test_hardening_requires_comparison_even_in_validation(mention):
    source = 'print("HARDENING GATE 1")\n' + mention
    assert critic._missing_null_model_check(source, "validation/exp.py")


def test_ambiguous_gate_is_reviewed(capsys):
    assert not critic._missing_null_model_check("# Gate 2: permutation", "circuit.py")
    assert "[REVIEW]" in capsys.readouterr().err
    assert critic._missing_statistics_check('step = 1\nprint("score 0.81")', "exp.py")


def test_regex_for_gate_labels_does_not_hide_adjacent_decisions():
    source = 're.search("HARDENING GATE", text)'
    assert not critic._missing_null_model_check(source, "lint.py")
    assert critic._missing_null_model_check(source + '; print("HARDENING GATE")', "exp.py")


def test_unresolvable_range_cannot_pass_as_empty(monkeypatch):
    monkeypatch.setenv("CRITIC_DIFF_RANGE", "deadbeef" * 5 + ".." + "a" * 40)
    with pytest.raises(ValueError):
        critic.get_changed_files()


# Active sources from the 33-advisory review of 3d3d4794f. Exercise the
# detectors without importing experiments, requiring Git history or running VMs.
REVIEW_CASES = [
    ("active/c_wall_2_multitape/catalytic_2026/geometry_causal/contract.py", "M-5", ""),
    ("active/c_wall_2_multitape/catalytic_2026/geometry_causal/admission.py", "M-5", ""),
    ("active/c_wall_2_multitape/catalytic_2026/geometry_climb/run.py", "M-5", ""),
    ("active/c_wall_2_multitape/catalytic_2026/wall2_williams/attack_3_catalytic_dag_eval.py", "M-6", ""),
    ("active/c_wall_2_multitape/catalytic_2026/wall3_f2_poly/f2_fourier_delsarte_lp.py", "M-6", ""),
    ("2_substrate_expansion/10_catalytic_kv_cache/run_gemma_experiment.py", "M-6", "throughput"),
    ("2_substrate_expansion/12_structured_tape_acceleration/eigenmode_caching.py", "M-6", "speedup"),
    ("active/birth_of_a_compass/studies/memory/adaptive_memory/audit_memory.py", "M-5", ""),
    ("active/birth_of_a_compass/studies/memory/adaptive_memory/forget.py", "M-5", ""),
    ("active/birth_of_a_compass/studies/memory/adaptive_memory/scorecard.py", "M-5", ""),
    ("active/birth_of_a_compass/studies/geometry/geometry_of_knowability/demo.py", "M-6", ""),
    ("active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_4law_capacity_bridge.py", "M-5", ""),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/band231_232_mpmath_audit.py", "M-6", ""),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/band235_236_zero_flint_and_fault_audit.py", "M-5", ""),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_primon250_3junta_and_or_cavity_audit.py", "M-6", ""),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_primon252_planck_l1_stencil_and_norm37_transfer.py", "M-6", "lower bound"),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader41_multilag_q8_adaptive.py", "M-5", ""),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader45_popper_observability_and_cp_em.py", "M-5", ""),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wall3_a5_constant_space_subquadratic.py", "M-6", ""),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wall3_m5_scaling.py", "M-5", ""),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/unite_4pillars_closed_loop_v2.py", "M-5", ""),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/unite_4pillars_grand_v13.py", "M-6", "speedup"),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/unite_4pillars_grand_v14.py", "M-5", ""),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/unite_4pillars_grand_v4.py", "M-6", ""),
    ("active/birth_of_a_compass/neon_compass_aids/knowability_bridge/unite_4pillars_grand_v9.py", "M-6", ""),
    ("active/birth_of_a_compass/studies/memory/rule_recall/audit_recall.py", "M-5", ""),
    ("active/birth_of_a_compass/studies/memory/rule_recall/scores.py", "M-5", ""),
    ("active/birth_of_a_compass/self_expanding_compass/buying_only_what_matters/induct52.py", "M-5", ""),
    ("active/birth_of_a_compass/self_expanding_compass/learning_which_change_to_make/control66.py", "M-5", ""),
    ("active/c_wall_2_multitape/catalytic_2026/algebraic_plane_probe.py", "M-5", ""),
    ("active/entropy_hardening/eh12_lieb_robinson_light_cone.py", "M-6", ""),
    ("active/entropy_hardening/eh14_critical_cft_and_lorentz_boost.py", "M-6", ""),
    ("active/entropy_hardening/eh15_memory_arrow_and_cost_dominance.py", "M-5", ""),
    ("active/small_wall_phase6/frontier_core/carrier_witness_closure/theory_gate_audit/verify_authority_stack.py", "M-5", ""),
    ("tools/lab_gate.py", "M-5", ""),
    ("tools/moonshot_lint.py", "M-6", ""),
    ("tools/replay_adaptive_memory.py", "M-5", ""),
    ("tools/replay_rule_recall.py", "M-5", ""),
]


@pytest.mark.parametrize("path,rule,reason", REVIEW_CASES)
def test_advisory_review(path, rule, reason, capsys):
    source = (REPO_ROOT / "THOUGHT/LAB/CAT_CAS" / path).read_text(encoding="utf-8")
    assert not critic._missing_null_model_check(source, path)
    assert not critic._missing_statistics_check(source, path)
    notices = capsys.readouterr().err.splitlines()
    if reason:
        assert len(notices) == 1 and rule in notices[0] and reason in notices[0]
    else:
        assert not notices
    # Each example must still expose a new unsupported decision.
    assert critic._missing_null_model_check(source + '\nprint("HARDENING GATE 9: PASS")', path)


@pytest.mark.parametrize("decision", [
    'print("Gate 2 failed")', 'gate_passed = score > limit',
    'print("gate_pass={count}/10, gate failed")',
])
def test_indirect_control_notice_survives_context(decision, capsys):
    source = '# shuffled circuit\n# Gate 1\n' + decision
    assert not critic._missing_null_model_check(source, "unseen.py")
    assert "[REVIEW]" in capsys.readouterr().err


@pytest.mark.parametrize("label", [
    "section 0.4", "p_0=0.145", "exact=1.0", "v1.4.0", "O(N^1.5)",
])
def test_decimal_review_is_token_scoped(label, capsys):
    source = f'step = 1\nprint("{label} observed 0.78")'
    assert not critic._missing_statistics_check(source, "unseen.py")
    assert "[REVIEW]" in capsys.readouterr().err
    assert critic._missing_statistics_check(source + '\nprint("score 0.78")', "unseen.py")


def test_formatting_and_circuit_counts_are_not_measurements(capsys):
    source = 'step = 1\nprint(f"{fraction:9.2%}  v4.35.0")'
    assert not critic._missing_statistics_check(source, "unseen.py")
    assert not capsys.readouterr().err


@pytest.mark.parametrize("label", [
    "--- 3. example (MMD+ tw(G) >= 0.45*sqrt(T)) ---",
    "Then mu(A) >= 0, total mass ||mu||_1 = 1/rho_m -> 2.71..., AND",
])
def test_printed_formula_never_excuses_other_measurements(label):
    check = critic._missing_statistics_check
    assert not check(f'print("{label}")', "unseen.py")
    for source in [f'print("{label} score 0.71")', f'print("{label}"); print("score 0.71")',
                   f'print("{label}", 0.71)', f'print("{label}")\nprint("loss 0.85")']:
        assert check(source, "unseen.py")


def test_gate_exceptions_are_local(capsys):
    check = critic._missing_null_model_check
    heading = '"""Prospective gates for calibration. Fail before timing.'
    assert check(heading + '\nGate failed."""', "unseen.py")
    assert check('print("Prospective gates for calibration. Fail before timing.")', "unseen.py")
    exact = 'require(p.returncode==1 and not p.stderr and p.stdout==SWEEP,"gate sweep failed")'
    assert not check(exact, "unseen.py")
    assert check(exact.replace("p.stdout==SWEEP", "score>threshold"), "unseen.py")
    assert check(exact + '; print("gate failed")', "unseen.py")
    check('# baseline\n# altering an ancestor gate must fail even with 100% visible flips.\n'
          'print("gate failed")', "unseen.py")
    assert "[REVIEW]" in capsys.readouterr().err


@pytest.mark.parametrize("path", [
    "birth_of_a_compass/knowability_reports/register_chart.py",
    "birth_of_a_compass/knowability_reports/section_evidence.py",
    "birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v442_four_walls_cross_lab_suite.py",
    "c_wall_2_multitape/catalytic_2026/global_stream.py",
])
def test_m5_report_sources_without_importing_experiments(path):
    source = (REPO_ROOT / "THOUGHT/LAB/CAT_CAS/active" / path).read_text(encoding="utf-8")
    assert not critic._has_hardening_gate(source)
    for decision in ('print("Gate 21")', 'gate_passed = score > limit', 'print("HARDENING GATE")'):
        assert critic._has_hardening_gate(source + "\n" + decision)


_FIGURE = "fig = plt.figure()\ntext = fig.text\n"
_CAPTION = 'text(.2, .5, "Gain over Gate 8 by model")'
_TICKS = ('for x, label in zip([.1, .3], ["Gate 8", "Private"]):\n'
          '    text(x, .5, label)')
_COUNT = '{"research_gate": "diagnostic run (0/32 fails, 32 calls)"}'
_FILTER = '"""Audit.\nResearch-Gate: diagnostic single-pass filters\n"""'


@pytest.mark.parametrize("source", [
    _FIGURE + 'unit = "μ"; ' + _CAPTION, _FIGURE + _TICKS, 'unit = "μ"; ' + _COUNT, _FILTER,
])
def test_m5_masks_only_the_display_or_diagnostic(source):
    check = critic._missing_null_model_check
    assert not check(source, "unseen.py")
    for suffix in ('; print("Gate 7")', '; gate_failed = True', '; print("hardening gate")'):
        assert check(source + suffix, "unseen.py")


@pytest.mark.parametrize("source", [
    _CAPTION, 'print("Gain over Gate 8 by model")',
    _FIGURE + 'text(.2, .5, "Gate 8: score > 90")',
    _FIGURE + 'text(.2, .5, f"Gate 8: {score}")',
    _FIGURE + 'text(.2, .5, "Gate 8 failed")',
    _FIGURE + 'text = decide\n' + _CAPTION,
    _FIGURE + 'text(.2, .5, "HARDENING GATE 8")',
    _FIGURE + _CAPTION + '; print("Gate 8 failed")',
    _FIGURE + _TICKS.replace("text(x, .5, label)", "decide(label)"),
    _FIGURE + _CAPTION + "; invalid(",
    _COUNT.replace("diagnostic", "reject if"),
    _COUNT.replace("run", "reject if"),
    _COUNT.replace("research_gate", "quality_gate"),
    _COUNT.replace("0/32", "1/0"),
    _COUNT.replace("32 calls", "32 calls, gate failed"),
    _COUNT.replace("0/32 fails", "pass only if 0/32 fails"),
    _COUNT.replace("0/32 fails", "fail if 1/32 fails"),
    _FILTER.replace("filters", "filters fail"),
    'print("Research-Gate: diagnostic single-pass filters")',
])
def test_m5_keeps_decisions_and_unrecognized_contexts(source):
    assert critic._missing_null_model_check(source, "unseen.py")
