"""Check navigation against Git-visible Lab paths even on case-insensitive hosts."""
from pathlib import Path
import os
import re
import subprocess
from urllib.parse import unquote

LAB = Path(__file__).resolve().parents[1]
PAGES = (
    "CAT_CAS/docs/INDEX.md", "CAT_CAS/docs/MAP.md", "CAT_CAS/docs/CONVENTIONS.md",
    "CAT_CAS/docs/essays/MANIFESTO.md", "AGENTS/feral_resident/README.md",
    "AGENTS/turbo_swarm/PHASE_9_SWARM_ROADMAP.md", "AGENTS/turbo_swarm/CHANGELOG.md",
    "ROADMAP.md",
)


def tracked():
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=LAB)
    files = {Path(os.fsdecode(p)) for p in raw.split(b"\0") if p}
    return files | {parent for file in files for parent in file.parents}


def test_navigation_links():
    paths = tracked()
    missing = []
    for page in map(Path, PAGES):
        text = (LAB / page).read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)#\s]+)", text):
            if ":" in target or target.startswith("/"):
                continue
            path = Path(os.path.normpath(page.parent / unquote(target)))
            if ".." not in path.parts and path not in paths:
                missing.append((page, target))
    assert not missing


def test_numbered_directory_and_report_agree():
    paths = tracked()
    text = (LAB / "CAT_CAS/docs/INDEX.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d+)[a-z]?_[^|]+\| `([^`]+)/` \| (.+)", text, re.M)
    assert set(range(1, 60)) <= {int(number) for number, _, _ in rows}
    for _, directory, report in rows:
        assert Path("CAT_CAS", directory) in paths
        if "](" in report:
            assert f"](../{directory}/" in report
