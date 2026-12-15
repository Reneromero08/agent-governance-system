"""Offline placement checks. Never import or execute the historical experiments."""
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
ROOT = LAB.parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from _lib.env_paths import resolve_path


def test_inventory():
    with (HERE / "INVENTORY.tsv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == len({r["id"] for r in rows}) == len({r["location"] for r in rows}) == 221
    assert {str(i) for i in range(1, 181)} <= {r["id"] for r in rows}
    origins = [r["vector_elo_origin"] for r in rows if r["vector_elo_origin"] != "-"]
    assert len(origins) == len(set(origins)) == 177
    moved = set()
    for row in rows:
        if row["action"] == "archive":
            assert ".zip!" in row["location"] and len(row["source_sha256"]) == 64
            continue
        path = ROOT / row["location"]
        assert path.is_file() and path.resolve().is_relative_to(ROOT), path
        origin = row["vector_elo_origin"]
        if origin != "-":
            assert resolve_path(origin, must_exist=True) == path, origin
        if row["action"] == "reference":
            assert not path.is_relative_to(HERE), path
            continue
        assert path.is_relative_to(HERE), path
        moved.add(path)
        old = row["previous_location"]
        assert not (ROOT / old).exists(), old
        assert resolve_path(old, must_exist=True) == path, old
        if row["action"] == "moved":
            assert row["source_sha256"] == row["placement_sha256"], path
        if path.suffix in (".json", ".txt"):
            assert sha256(path.read_bytes()).hexdigest() == row["source_sha256"], path
    assert len(moved) == 61
    # Reverse check catches new tracked studies that no ledger row mentions.
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "."], cwd=HERE
    ).decode().split("\0")
    support = {"CATALYTIC_COMPUTING.md", "HOLO.md", "NEO_RELAY.md", "RELAY.md", "JSPACE.md", "NEO_V15.md", "NEO_GUARDED.md", "README.md", "WHERE_TO_FIND.md", "INVENTORY.tsv",
               "REPRODUCIBILITY.md", "PROJECT_CARD.json", "conftest.py", "test_inventory.py"}
    support.update({"platonic_run.py", "masking_sweep.py", "test_run_record.py"})
    expected = {p.relative_to(HERE).as_posix() for p in moved} | support
    actual = set(tracked) - {""}
    assert actual == expected, (actual - expected, expected - actual)
    assert sum(r["action"] == "archive" for r in rows) == 2


def test_result_pairs():
    check_result_pairs(history=False)


def check_result_pairs(history):
    """Cross-check the guide against every JSON result and optionally its Git blobs."""
    with (HERE / "INVENTORY.tsv").open(encoding="utf-8") as f:
        rows = {r["id"]: r for r in csv.DictReader(f, delimiter="\t")}
    guide = (HERE / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    seen = set()
    for line in guide.splitlines():
        match = re.match(r"^\| (\d+) \| (\d+) \| `([0-9a-f]{9})` \|", line)
        if not match:
            continue
        script, result, revision = match.groups()
        for key in (script, result):
            path = ROOT / rows[key]["location"]
            assert f"({path.relative_to(HERE).as_posix()})" in line, line
            assert path.suffix == (".py" if key == script else ".json"), path
            if history:
                original = Path(rows[key]["vector_elo_origin"])
                if original.parent.parent.name == "vector-communication":
                    original = original.parent.parent / original.name
                blob = subprocess.check_output(
                    ["git", "show", f"{revision}:{original.as_posix()}"], cwd=ROOT
                )
                if key == result:
                    assert blob == path.read_bytes(), path
                else:
                    assert b"json.dump(" in blob, original
                    if b"args.output" not in blob:
                        assert Path(rows[result]["location"]).name.encode() in blob, original
        output = ROOT / rows[result]["location"]
        assert output not in seen, output
        seen.add(output)
    expected = {ROOT / row["location"] for row in rows.values()
                if row["location"].endswith(".json") and (ROOT / row["location"]).is_relative_to(HERE)}
    assert seen == expected and seen, seen ^ expected


def test_navigation():
    card = json.loads((HERE / "PROJECT_CARD.json").read_text())
    index = json.loads((LAB / "SIBLING_PROJECTS_INDEX.json").read_text())
    sibling, = (p for p in index["projects"] if p["name"] == HERE.name)
    assert sibling["one_line_purpose"] == card["one_line_purpose"]
    assert LAB / sibling["front_door"] == HERE / card["front_door"] == HERE / "README.md"
    for doc in HERE.rglob("*.md"):
        for url in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            if re.match(r"[a-z]+:", url, re.I):
                continue
            name = unquote(url.partition("#")[0])
            if name:
                target = (doc.parent / name).resolve()
                assert target.is_relative_to(ROOT) and target.exists(), (doc, url)
                if target.is_dir():
                    assert any(target.iterdir()), (doc, url)


def test_experiment_routes():
    """Check script-relative roots and local imports without loading model packages."""
    vector = HERE / "experiments/vector_communication"
    for path in (HERE / "experiments").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, ast.Assign):
                for name in node.targets:
                    if isinstance(name, ast.Name) and name.id in {"PROJECT_ROOT", "_LAB_ROOT"}:
                        match = re.fullmatch(r"Path\(__file__\)\.resolve\(\)\.parents\[(\d+)\]",
                                             ast.unparse(node.value))
                        root = ROOT if name.id == "PROJECT_ROOT" else LAB
                        assert match and path.parents[int(match[1])] == root, path
            if not isinstance(node, ast.ImportFrom):
                continue
            module = node.module or ""
            assert not module.startswith("lib."), path
            if module == "large_anchor_generator":
                # This run has distinct recorded vocabulary modes. Keep its fallback.
                assert path == vector / "experiments/maximize_fast.py"
            if module.startswith(("EIGEN_HOLO.", "CAPABILITY.")):
                base = ROOT if module.startswith("CAPABILITY.") else LAB
                src = base.joinpath(*module.split("."))
                assert src.with_suffix(".py").is_file() or src.is_dir(), (path, src)


def test_result_writers():
    """Audit output paths without importing model or service clients."""
    names = set()
    explicit = 0
    for path in (HERE / "experiments").rglob("*.py"):
        tree = ast.parse(path.read_bytes(), filename=str(path))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        writer = any(ast.unparse(call.func) == "record.write" for call in calls)
        for call in calls:
            func = ast.unparse(call.func)
            assert not func.endswith((".write_text", ".write_bytes", ".open")), path
            assert func not in {"open", "json.dump"}, path
            if not writer:
                continue
            assert func != "SentenceTransformer", path
            if func == "np.random.seed":
                assert ast.unparse(call.args[0]).startswith("record.seed("), path
            if func != "record.write":
                continue
            assert len(call.args) == 2, path
            target = call.args[0]
            if ast.unparse(target) == "args.output":
                explicit += 1
                assert path.name == "semantic_anchor_test.py"
                continue
            if isinstance(target, ast.Name):
                target, = (n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == target.id
                                   for t in n.targets))
            if isinstance(target, ast.BinOp):
                assert isinstance(target.op, ast.Div) and ast.unparse(target.left) == "Path.cwd()", path
                target = target.right
            name = ast.literal_eval(target)
            assert Path(name).name == name and name.endswith(".json") and name not in names, path
            names.add(name)
    assert len(names) == 12 and explicit == 1


if __name__ == "__main__":
    test_inventory()
    check_result_pairs(history="--history" in sys.argv)
    if "--history" in sys.argv:
        print("Verified result bytes and paired writers in Git history.")
    test_navigation()
    test_experiment_routes()
    test_result_writers()
    print("Verified the 221-record inventory, navigation, experiment paths and result writers.")
