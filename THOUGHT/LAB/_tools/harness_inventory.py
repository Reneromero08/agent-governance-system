"""Find repeated Python harness bodies in the existing graph, including within a lane."""
from collections import defaultdict
from pathlib import Path
import re

from _refactor.paired_replay import COMPASS_PAIRS, GROUPS

LAB = "THOUGHT/LAB/"
PAIRED = {f"CAT_CAS/active/birth_of_a_compass/{lane}/verify.py"
          for lane in [*(name for group in GROUPS for name in group), *COMPASS_PAIRS]}
HELPER = re.compile(r"^(?:run|replay|verify|check|audit|validate|assert|compile|"
                    r"write|load|save|copy|read|test)(?:_|$)")


def inventory(db):
    """Group by the graph's full AST signature, never by function name alone."""
    found = defaultdict(list)
    for source, signal, line, digest in db.execute("""
        SELECT s.path,s.name,s.line,f.sha FROM signals s JOIN files f ON f.path=s.path
        WHERE f.tracked=1 AND instr(s.path,?)=1 AND s.path GLOB '*.py'
        AND s.name GLOB 'function:*:*' ORDER BY s.path,s.line""", (LAB,)):
        path = source[len(LAB):]
        _, signature, name = signal.split(":", 2)
        if not re.fullmatch("[0-9a-f]{64}", signature):
            continue
        entry = name == "main" and Path(path).stem.startswith(("verify", "replay", "audit", "check"))
        if not (entry or HELPER.match(name) or name in {"to_builtin", "runtime_command"}):
            continue
        found[name, signature].append(dict(path=path, line=line, sha256=digest,
                                            paired_driver=path in PAIRED and name == "main"))
    groups = []
    for (name, signature), hits in found.items():
        if len(hits) < 2:
            continue
        groups.append(dict(name=name, signature=signature, occurrences=len(hits),
                           file_versions=len({hit["sha256"] for hit in hits}),
                           paired=sum(hit["paired_driver"] for hit in hits), sites=hits))
    groups.sort(key=lambda entry: (-entry["occurrences"], entry["name"], entry["signature"]))
    return dict(head=dict(db.execute("SELECT * FROM meta")).get("head"), groups=len(groups),
                inventory=groups)


def display(report, limit):
    yield f"Lab | {report['groups']} repeated harness groups at graph head {report['head']}"
    yield "Matching syntax alone cannot establish shared behavior. Use --json for paths and lines."
    for group in report["inventory"][:limit]:
        site = group["sites"][0]
        paired = f" | {group['paired']} registered for paired replay" if group["paired"] else ""
        yield (f"{group['name']} | {group['occurrences']} files, {group['file_versions']} distinct "
               f"file hashes{paired} | {site['path']}:{site['line']}")
