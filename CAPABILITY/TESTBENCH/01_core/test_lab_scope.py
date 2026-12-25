import re
from pathlib import Path

import pytest

from CAPABILITY.TOOLS.utilities.ags_lab import opencode_inline_policy
from CAPABILITY.TOOLS.utilities import lab_checks, lab_scope
from CAPABILITY.TOOLS.utilities.lab_scope import (
    ZERO_SHA,
    PathClass,
    PushRef,
    ScopeViolation,
    canonical_runtime_path,
    classify_path,
    classify_paths,
    introduced_commits,
    normalize_git_path,
    parse_name_status_z,
    parse_push_refs,
)


def test_three_path_classes_are_immutable_and_marker_does_not_authorize_scope():
    assert classify_path("THOUGHT/LAB/experiment/result.py") == PathClass.LAB_PAYLOAD
    assert classify_path("THOUGHT/LAB/.agent-root") == PathClass.LAB_BOUNDARY_CONTROL
    assert classify_path("THOUGHT/LAB/.codex/rules.toml") == PathClass.LAB_BOUNDARY_CONTROL
    assert classify_path("CAPABILITY/experiment/.agent-root") == PathClass.MAIN
    assert classify_path("AGENTS.md") == PathClass.MAIN


@pytest.mark.parametrize(
    "path",
    ("", "/absolute", "../escape", "THOUGHT/LAB/../CAPABILITY/x", "a\\b"),
)
def test_git_paths_must_be_canonical_repository_relative(path: str):
    with pytest.raises(ScopeViolation):
        normalize_git_path(path)


def test_payload_cannot_mix_with_main_or_boundary_control():
    with pytest.raises(ScopeViolation, match="LAB SCOPE VIOLATION"):
        classify_paths(("THOUGHT/LAB/x.py", "CHANGELOG.md"))
    with pytest.raises(ScopeViolation, match="LAB_BOUNDARY_CONTROL"):
        classify_paths(("THOUGHT/LAB/x.py", "THOUGHT/LAB/AGENTS.md"))


def test_boundary_maintenance_may_include_main_enforcement_but_not_payload():
    result = classify_paths(("THOUGHT/LAB/.agent-root", ".githooks/pre-commit"))
    assert result.route == PathClass.LAB_BOUNDARY_CONTROL


def test_name_status_parser_keeps_both_rename_endpoints_and_odd_filenames():
    payload = (
        b"R100\x00THOUGHT/LAB/old name.py\x00CAPABILITY/new\nname.py\x00"
        b"M\x00THOUGHT/LAB/ok.py\x00"
    )
    assert parse_name_status_z(payload) == (
        "THOUGHT/LAB/old name.py",
        "CAPABILITY/new\nname.py",
        "THOUGHT/LAB/ok.py",
    )


def test_push_ref_parser_accepts_git_format_and_rejects_malformed_sha():
    text = f"refs/heads/lab {'a' * 40} refs/heads/lab {ZERO_SHA}\n"
    assert parse_push_refs(text) == (
        PushRef("refs/heads/lab", "a" * 40, "refs/heads/lab", ZERO_SHA),
    )
    with pytest.raises(ScopeViolation, match="malformed SHA"):
        parse_push_refs("refs/heads/lab nope refs/heads/lab " + ZERO_SHA)


def test_new_branch_excludes_remote_baselines(monkeypatch):
    calls: list[list[str]] = []

    def fake_git(args, **_kwargs):
        calls.append(list(args))
        return "c" * 40

    monkeypatch.setattr(lab_scope, "_git", fake_git)
    refs = (PushRef("refs/heads/lab", "a" * 40, "refs/heads/lab", ZERO_SHA),)
    assert introduced_commits(refs, "origin") == ("c" * 40,)
    assert calls == [["rev-list", "--reverse", "a" * 40, "--not", "--remotes=origin"]]


def test_existing_branch_uses_remote_to_local_range(monkeypatch):
    calls: list[list[str]] = []

    def fake_git(args, **_kwargs):
        calls.append(list(args))
        return ""

    monkeypatch.setattr(lab_scope, "_git", fake_git)
    monkeypatch.setattr(lab_scope, "_git_is_ancestor", lambda _remote, _local: True)
    refs = (PushRef("refs/heads/lab", "a" * 40, "refs/heads/lab", "b" * 40),)
    assert introduced_commits(refs, "origin") == ()
    assert calls == [["rev-list", "--reverse", f"{'b' * 40}..{'a' * 40}"]]


def test_rebased_existing_branch_excludes_remote_baselines(monkeypatch):
    calls: list[list[str]] = []

    def fake_git(args, **_kwargs):
        calls.append(list(args))
        return "c" * 40

    monkeypatch.setattr(lab_scope, "_git", fake_git)
    monkeypatch.setattr(lab_scope, "_git_is_ancestor", lambda _remote, _local: False)
    refs = (PushRef("refs/heads/lab", "a" * 40, "refs/heads/lab", "b" * 40),)
    assert introduced_commits(refs, "origin") == ("c" * 40,)
    assert calls == [["rev-list", "--reverse", "a" * 40, "--not", "--remotes=origin"]]


def test_merge_commit_is_rejected_before_path_classification(monkeypatch):
    monkeypatch.setattr(
        lab_scope,
        "_git",
        lambda args, **_kwargs: f"{'a' * 40} {'b' * 40} {'c' * 40}"
        if args[:2] == ["rev-list", "--parents"]
        else b"",
    )
    with pytest.raises(ScopeViolation, match="merge commit"):
        lab_scope.commit_paths("a" * 40)


def test_runtime_paths_reject_symlink_or_parent_escape(tmp_path: Path):
    lab = tmp_path / "lab"
    lab.mkdir()
    inside = lab / "inside"
    assert canonical_runtime_path(inside, beneath=lab) == inside
    with pytest.raises(ScopeViolation, match="escapes"):
        canonical_runtime_path(lab / ".." / "main", beneath=lab)


def test_opencode_keeps_normal_file_access_and_blocks_git_bypasses():
    policy = opencode_inline_policy()
    permission = policy["permission"]
    assert permission["external_directory"] == {"*": "allow"}
    assert permission["read"] == {"*": "allow"}
    assert permission["edit"] == {"*": "allow"}
    assert permission["bash"]["git *--no-verify*"] == "deny"


@pytest.mark.parametrize(
    "command",
    (
        "printf data > result.txt",
        "sed -i s/a/b/ result.txt",
        "cp input output",
        "mv input output",
        "rm result.txt",
        "install input output",
        "perl -pi -e s/a/b/ result.txt",
        "python -c open('result.txt','w').write('x')",
        "node -e fs.writeFileSync('result.txt','x')",
        "tar -xf payload.tar",
        "ln -s target link",
    ),
)
def test_opencode_does_not_choke_normal_lab_shell_mutations(command: str):
    assert command
    permission = opencode_inline_policy()["permission"]["bash"]
    assert permission["*"] == "allow"
    assert set(permission) == {"*", "git *--no-verify*", "git -c core.hooksPath=*"}


def test_classify_commits_allows_separate_lab_and_main_commits_and_routes_strictest(monkeypatch):
    c_lab = "1" * 40
    c_main = "2" * 40
    c_boundary = "3" * 40
    mapping = {
        c_lab: ("THOUGHT/LAB/CAT_CAS/active/exp.py",),
        c_main: ("CHANGELOG.md", "CAPABILITY/TOOLS/utilities/lab_scope.py"),
        c_boundary: ("THOUGHT/LAB/LAB_CONTRACT.md",),
    }
    monkeypatch.setattr(lab_scope, "commit_paths", lambda sha: mapping[sha])

    pure_lab = lab_scope.classify_commits((c_lab,))
    assert pure_lab.route == PathClass.LAB_PAYLOAD

    lab_plus_main = lab_scope.classify_commits((c_lab, c_main))
    assert lab_plus_main.route == PathClass.MAIN
    assert lab_plus_main.paths[PathClass.LAB_PAYLOAD] == ("THOUGHT/LAB/CAT_CAS/active/exp.py",)
    assert "CHANGELOG.md" in lab_plus_main.paths[PathClass.MAIN]

    lab_plus_boundary = lab_scope.classify_commits((c_lab, c_boundary))
    assert lab_plus_boundary.route == PathClass.LAB_BOUNDARY_CONTROL

    all_three = lab_scope.classify_commits((c_lab, c_main, c_boundary))
    assert all_three.route == PathClass.LAB_BOUNDARY_CONTROL

    empty = lab_scope.classify_commits(())
    assert empty.route is None


def test_classify_commits_still_rejects_single_mixed_commit_fail_closed(monkeypatch):
    c_clean = "1" * 40
    c_mixed = "4" * 40
    mapping = {
        c_clean: ("THOUGHT/LAB/CAT_CAS/active/exp.py",),
        c_mixed: ("THOUGHT/LAB/CAT_CAS/active/exp.py", "CHANGELOG.md"),
    }
    monkeypatch.setattr(lab_scope, "commit_paths", lambda sha: mapping[sha])

    with pytest.raises(ScopeViolation, match=f"offending_commit: {c_mixed}"):
        lab_scope.classify_commits((c_clean, c_mixed))


def test_lab_checks_target_python_version_matches_contracts_workflow():
    repo_root = Path(__file__).resolve().parents[3]
    workflow = (repo_root / ".github" / "workflows" / "contracts.yml").read_text(encoding="utf-8")
    match = re.search(r"python-version:\s*['\"]?(\d+)\.(\d+)['\"]?", workflow)
    assert match is not None, "contracts.yml must declare python-version"
    assert (int(match.group(1)), int(match.group(2))) == lab_checks.TARGET_PYTHON_VERSION


@pytest.mark.parametrize(
    "source",
    [
        # PEP 701 backslashes in f-string expressions (rejected in Python 3.11)
        "x = f'{\"a\\nb\"}'\n",
        'x = f"""{",\\n  ".join(["a", "b"])}"""\n',
        'x = rf"{\'\\n\'}"\n',
        "x = f\"{1 + \\\n 2}\"\n",
        'x = f"{f\'a\\nb\'}"\n',
        'x = f"{x:{\'\\n\'}}"\n',
        # PEP 701 reused outer quote delimiters
        'x = f"{ "a" }"\n',
        'x = f"{f"a"}"\n',
        'x = f"""{"""a"""}"""\n',
        'x = f"{f\'{ "a" }\'}"\n',
        # PEP 701 comments and single-quoted multiline expressions
        'x = f"{1 # comment\n}"\n',
        'x = f"""{(1 # comment\n)}"""\n',
        'x = f"{(1\n)}"\n',
        # PEP 695 (Python 3.12+)
        "type Alias = int\n",
        "def ident[T](x: T) -> T:\n    return x\n",
    ],
)
def test_lab_checks_rejects_post_311_python_constructs(source: str):
    with pytest.raises(SyntaxError):
        lab_checks.check_python_syntax(source, filename="THOUGHT/LAB/sample.py")


@pytest.mark.parametrize(
    "source",
    [
        "x = f\"{'a'}\"\n",
        'x = f\'{"a"}\'\n',
        'x = f"""{"a"}"""\n',
        'x = f"""{f"a"}"""\n',
        'x = f"{1:\\n}"\n',
        "x = f\"{d['a:b']:>10}\"\n",
        'x = f"{(lambda v: v)(1)}"\n',
        'x = f"{a[1:2]}"\n',
        'x = rf"\\n{1}"\n',
        'x = f"""{(\n1 + 2\n)}"""\n',
        'x = f"{a = :.2f}"\n',
        'x = f"{a!r:>10}"\n',
        'x = f"{x:{w}}"\n',
        "x = f\"{ {'a': 1} }\"\n",
        'x = f"{(y := 1):>3}"\n',
        'x = f"{{\'\\n\'}}"\n',
    ],
)
def test_lab_checks_accepts_valid_python_311_fstrings(source: str):
    lab_checks.check_python_syntax(source, filename="THOUGHT/LAB/sample.py")


def test_lab_checks_reports_python_311_fstring_error(monkeypatch):
    bad = b'x = f"""{",\\n".join(["a"])}"""\n'
    monkeypatch.setattr(lab_checks, "git_blob", lambda path, rev=None: bad)
    errors = lab_checks.check(("THOUGHT/LAB/example.py",))
    assert len(errors) == 1
    assert "THOUGHT/LAB/example.py" in errors[0]
    assert "backslash" in errors[0]
