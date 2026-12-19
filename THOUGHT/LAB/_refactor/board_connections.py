"""On-demand navigation. A code mention or historical hash never grants verification."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import quote

LAB = Path(__file__).resolve().parents[1]
GROUPS = {
    "independent": "KBQA · independent audits in the private archive",
    "audit": "KBQA · Compass controls and DeepSeek replies",
    "corrections": "KBQA · seven audits paired with follow-ups",
    "local": "KBQA · audit replies, archived benchmarks and the B5 thread",
    "neo": "NEO · inference leads, fixtures and external records",
    "compass": "Compass and PRIMON · related studies and controls",
}
EXCLUDE = ("_refactor/handoffs/", "_refactor/board_history/", "_refactor/board_pins_",
           "_refactor/reviewed_citations.tsv")
MARKER = "\n\n<!-- Board review · 2026-12-19 -->\nResearch-Gate: diagnostic "


def original(body, record):
    """Verify the exact archived prefix, independently of the current body hash."""
    prefix, marker, reason = body.rpartition(MARKER)
    if not marker or not reason.strip() or "\n" in reason:
        return False
    return (hashlib.sha256(prefix.encode()).hexdigest() == record["original_sha256"]
            and hashlib.sha256(prefix.strip().encode()).hexdigest() == record["original_version"])


def records(messages, folder=LAB / "_refactor/board_history", missing=None):
    result = {}
    for group in GROUPS:
        path = folder / (group + ".json")
        if folder.is_symlink() or path.is_symlink():
            raise ValueError("Unexpected board history symlink")
        for tag, record in json.loads(path.read_text(encoding="utf-8")).items():
            msg = messages.get(tag)
            if not msg and missing is not None:
                missing[tag] = group
            if not msg or msg.version != record["version"]:
                continue  # Later edits must surface as new work.
            if tag in result:
                raise ValueError("Duplicate history entry")
            if record["original_version"] != msg.version and not original(msg.body, record):
                raise ValueError("Unrecognized historical version")
            result[tag] = (group, record)
    return result


class References:
    """Scan committed Lab text once, then only files changed since the last refresh."""

    def __init__(self):
        self.head = None
        self.by_path = {}

    def scan(self, head, paths):
        if not paths:
            return {}
        proc = subprocess.run(
            ["git", "--literal-pathspecs", "grep", "-z", "-I", "-o", "-w", "-E",
             "-e", "[A-Z][A-Z0-9]*-[0-9]+", head, "--", *paths],
            cwd=LAB, stdout=subprocess.PIPE)
        if proc.returncode not in (0, 1):
            raise RuntimeError("Cannot read committed Lab references")
        found = defaultdict(set)
        for item in proc.stdout.split(b"\n"):
            if not item:
                continue
            name, tag = item.split(b"\0", 1)
            path = os.fsdecode(name).removeprefix(head + ":")
            if path != "HORMIGUA_MESSAGE_BOARD.md" and not path.startswith(EXCLUDE):
                found[path].add(tag.decode("ascii"))
        return found

    def read(self, head, messages):
        if self.head is None:
            updated = self.scan(head, ["."])
        elif head != self.head:
            raw = subprocess.check_output(
                ["git", "diff", "--no-ext-diff", "--no-renames", "--relative", "--name-only",
                 "-z", self.head, head, "--", "."], cwd=LAB)
            paths = [os.fsdecode(p) for p in raw.split(b"\0") if p]
            updated = dict(self.by_path)
            for path in paths:
                updated.pop(path, None)
            for start in range(0, len(paths), 128):
                updated.update(self.scan(head, paths[start:start + 128]))
        else:
            updated = self.by_path
        self.head, self.by_path = head, updated
        return sorted((tag, name) for name, tags in updated.items() for tag in tags if tag in messages)


def append_views(views, messages, rows, records_by_tag, references, missing=None):
    links = views["RELATIONS.md"]
    threads = views["THREADS.md"]
    links.append("\n## Committed Lab mentions\n\nThese files mention a card ID. Check the surrounding text before inferring reliance.")
    for tag, path in references:
        links.append(f"- {rows[tag].split(' · ', 1)[0]} ← mentioned in [{path}](../../{quote(path)})")

    for tag, group in sorted((missing or {}).items()):
        links.append(f"- {tag} · unavailable here · [historical record](../board_history/{group}.json)"
                     " · [Seagate recovery](../handoffs/README.md#finding-related-work)")
    threads.append("\n## December 19 handoffs\n")
    for group, title in GROUPS.items():
        tags = sorted(t for t, (key, _) in records_by_tag.items() if key == group)
        if not tags:
            continue
        threads.append(f"\n### {title}\n")
        grouped = set()
        for tag in tags:
            msg = messages[tag]
            if group == "corrections" and msg.parent in tags:
                continue
            if group == "local" and tag in grouped:
                continue
            line = "- " + rows[tag]
            if group == "local":
                root = tag
                seen = {root}
                while True:
                    children = [key for key in tags if key not in seen
                                and messages[key].conversation_parent(messages) == root]
                    if len(children) != 1:
                        break
                    root = children[0]
                    seen.add(root)
                    grouped.add(root)
                    line += " → " + rows[root].split(" · ", 1)[0]
                if len(seen) > 1:
                    line += f" · [Full thread](HISTORY.md#{tag.lower()})"
            if group == "corrections":
                for child in tags:
                    if messages[child].parent == tag:
                        line += " → " + rows[child]
            threads.append(line)
        for tag in tags:
            rec = records_by_tag[tag][1]
            ref = rows[tag].split(" · ", 1)[0]
            links.append(f"- {ref} → [source record](../board_history/{group}.json) · "
                         + rec.get("role", "historical handoff"))
            if rec["original_version"] != rec["version"]:
                links.append(f"- {ref} · original version `{rec['original_version']}` before the "
                             "review note. Review the original before relying on a historical pin.")
            for src in rec.get("sources", []):
                revision = src.get("commit", src.get("sha256", "private snapshot"))
                links.append(f"- {ref} → {src['repo']} `{src['path']}` at `{revision}`")
