"""Offline guide checks. No worker imports, external mounts or Git history required."""
import csv
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from urllib.parse import parse_qs, urlsplit


HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
ROOT = LAB.parents[1]
GUIDE = {"README.md", "WHERE_TO_FIND.md", "INVENTORY.tsv", "HISTORY.tsv", Path(__file__).name}


def records(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    indexed = {(r["source"], r["path"]): r for r in rows}
    assert rows and len(indexed) == len(rows)
    for (source, path), row in indexed.items():
        assert source in {"ags", "legacy", "vault"}
        assert path and not PurePosixPath(path).is_absolute() and ".." not in PurePosixPath(path).parts
        assert row["family"] and all(row.values()) and None not in row
        if row.get("kind") == "local":
            assert row["git_blob"] == "-"
        else:
            assert re.fullmatch("[a-f0-9]{40}", row["git_blob"])
    return indexed


def test_swarm_coverage():
    current = records("INVENTORY.tsv")
    prefix = HERE.relative_to(ROOT).as_posix() + "/"
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "."], cwd=HERE)
    files = {p for p in tracked.decode().split("\0") if p} - GUIDE
    catalog = {path[len(prefix):] for source, path in current if source == "ags" and path.startswith(prefix)}
    assert files == catalog
    for (source, path), row in current.items():
        assert row["kind"] in {"tracked", "empty", "locator", "local"}
        if source == "ags" and row["kind"] != "local":
            assert (ROOT / path).is_file(), path
        if row["kind"] == "locator":
            assert source == "vault" and path.startswith("AGI/AGS/AI Chats/")


def test_swarm_history():
    current = records("INVENTORY.tsv")
    old = records("HISTORY.tsv")
    for (source, path), row in old.items():
        assert source in {"ags", "legacy"}
        assert re.fullmatch("[a-f0-9]{40}", row["commit"])
        assert int(row["bytes"]) >= 0
        if (source, path) in current:
            assert current[source, path]["kind"] == "local"
        if row["same_blob_path"] != "-":
            target = current[source, row["same_blob_path"]]
            assert target["kind"] == "tracked" and target["git_blob"] == row["git_blob"]
    coordinator = "THOUGHT/LAB/AGENTS/turbo_swarm/models_1/Coordinator/swarm_orchestrator.py"
    for prefix in ("CAPABILITY/TOOLS/swarm", "THOUGHT/LAB/TURBO_SWARM/models_1/Coordinator"):
        assert old["ags", prefix + "/swarm_orchestrator.py"]["same_blob_path"] == coordinator


def test_swarm_routes():
    card = json.loads((HERE / "PROJECT_CARD.json").read_text(encoding="utf-8"))
    projects = json.loads((LAB / "SIBLING_PROJECTS_INDEX.json").read_text(encoding="utf-8"))["projects"]
    route = next(p["front_door"] for p in projects if p["name"] == card["path"])
    assert LAB / route == HERE / card["front_door"] == HERE / "README.md"
    assert f"]({route})" in (LAB / "LAB_INDEX.md").read_text(encoding="utf-8")
    current = records("INVENTORY.tsv")
    for doc in ("README.md", "WHERE_TO_FIND.md"):
        for href in re.findall(r"\]\(([^)]+)\)", (HERE / doc).read_text(encoding="utf-8")):
            if href.startswith("obsidian:"):
                query = parse_qs(urlsplit(href).query)
                note = query["file"][0].partition("#")[0]
                assert query["vault"] == ["Shizzle"] and current["vault", note]["kind"] == "tracked"
            else:
                path, _, anchor = href.partition("#")
                target = (HERE / (path or doc)).resolve()
                assert target.is_relative_to(ROOT) and target.exists(), href
                if anchor:
                    assert "# " + anchor.replace("-", " ") in target.read_text(encoding="utf-8").lower()
