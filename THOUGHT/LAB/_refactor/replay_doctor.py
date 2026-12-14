"""Read-only replay diagnostics. Verify saved pins, distinguish drift and check HOLO routing."""
from collections import Counter, defaultdict
from pathlib import Path
import subprocess

if __package__:
    from . import holo_replay as holo, replay_audit as audit
else:
    import holo_replay as holo
    import replay_audit as audit


def comparisons(names, full):
    old, current = {}, {}
    live = audit.live() if full else None
    for name in names:
        case = audit.CASES[name]
        row = dict(case=name, entry=str(case.entry), revision=case.revision, checks=case.checks)
        try:
            saved = audit.read_manifest(name)
            row["verified"] = audit.verify_history(case, saved, old)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.CalledProcessError) as exc:
            yield dict(row, error=str(exc))
            continue
        differences = []
        for kind in audit.graph.REPLAY_GROUPS:
            for path, expected in saved[kind].items():
                if path not in current:
                    p = audit.LAB / path
                    current[path] = audit.graph.digest(p) if audit.graph.regular(p) else None
                if expected != current[path]:
                    differences.append(dict(path=path, kind=kind, expected=expected,
                                            current=current[path]))
        row["differences"] = differences
        if full:
            try:
                row["coverage"] = list(audit.changes(live, case, saved))
            except (ValueError, OSError) as exc:
                row["coverage"] = [str(exc)]
        yield row


def indexed_imports(db):
    return {src for src, in db.execute(
        "SELECT DISTINCT src FROM edges WHERE dst=? AND kind='imports' AND basis!='ambiguous'",
        (str(audit.LAB / holo.CORE),))}


def difference_groups(cases):
    """Fold only paths with identical affected cases, role, status and parent."""
    affected = defaultdict(list)
    for row in cases:
        for diff in row.get("differences", ()):
            status = "changed" if diff["current"] is not None else "absent_or_linked"
            affected[diff["path"], diff["kind"], status].append(row["case"])

    grouped = defaultdict(list)
    for (path, kind, status), names in affected.items():
        grouped[Path(path).parent, kind, status, tuple(names)].append(path)
    groups = [
        dict(kind=kind, status=status, paths=sorted(paths), cases=list(names),
             pins=len(paths) * len(names))
        for (_, kind, status, names), paths in grouped.items()
    ]
    # Surface missing inputs and original evidence before shared implementation changes.
    return sorted(groups, key=lambda g: (g["status"] == "changed", g["kind"] != "recorded",
                                         -g["pins"], g["paths"], g["kind"]))


def build(indexed, term=None, full=False):
    report = {}
    if term is None or term in audit.CASES:
        report["cases"] = list(comparisons([term] if term else audit.CASES, full))
        report["difference_groups"] = difference_groups(report["cases"])
    if term is None or term not in audit.CASES:
        path = None if term in (None, "holo") else Path(term)
        if path and path.is_relative_to(audit.LAB):
            path = path.relative_to(audit.LAB)
        if term and full:
            raise ValueError("--full checks registered replay coverage. Supply a case or omit the term.")
        rows = list(holo.inspect(path))
        for row in rows:
            row["indexed_import"] = str(audit.LAB / row["path"]) in indexed
        report.update(holo=rows, lab_git_marker=(holo.LAB / ".git").exists())
    return report


def display(report, limit):
    if report.get("cases"):
        cases = report["cases"]
        valid = [c for c in cases if "verified" in c]
        pins = sum(c["verified"] for c in valid)
        label = cases[0]["case"] if len(cases) == 1 else "Replays"
        yield f"{label} | Git verified {len(valid)}/{len(cases)} · {pins} SHA-256 pins"
        for case in cases:
            if "error" in case:
                yield f"  {case['case']} | unverified · {case['error']}"
        yield from current_summary(valid, report["difference_groups"], limit)
    if "holo" in report:
        rows = report["holo"]
        absent = [r for r in rows if r.get("absent_local")]
        errors = [r for r in rows if "error" in r]
        indexed = sum(r["indexed_import"] for r in rows)
        yield (f"HOLO | {len(rows)-len(errors)}/{len(rows)} static checks passed"
               f" · {indexed} indexed imports · {len(absent)} scripts with absent local inputs")
        if report["lab_git_marker"]:
            yield "  Lab .git shadows the checkout | use _refactor/holo_replay.py --check"
        for row in errors[:limit]:
            yield "  " + row["error"]
        if "cases" not in report:
            for path in sorted({p for r in absent for p in r["absent_local"]})[:limit]:
                yield "  Absent locally | " + path


def current_summary(valid, groups, limit):
    if valid:
        mismatches = [d for c in valid for d in c["differences"]]
        changed = {d["path"] for d in mismatches if d["current"]}
        missing = {d["path"] for d in mismatches if not d["current"]}
        matched = [c["case"] for c in valid if not c["differences"]]
        yield (f"Current cases | {len(matched)}/{len(valid)} match · {len(changed)} changed paths"
               f" · {len(missing)} absent or linked")
        if mismatches:
            kinds = Counter(d["kind"] for d in mismatches)
            counts = " · ".join(f"{k} {kinds[k]}" for k in audit.graph.REPLAY_GROUPS)
            yield f"  Differences | {len(mismatches)} pins · {counts}"
        if matched and len(valid) > 1:
            yield "  Match | " + ", ".join(matched)
        for group in groups[:limit]:
            paths = group["paths"]
            label = paths[0] if len(paths) == 1 else f"{Path(paths[0]).parent}/ ({len(paths)} files)"
            state = "Changed" if group["status"] == "changed" else "Absent or linked"
            count = len(group["cases"])
            cases = "1 case" if count == 1 else f"{count} cases"
            total = f" · {group['pins']} pins" if len(paths) > 1 else ""
            yield f"  {state} | {label} · {group['kind']} · {cases}{total}"
        if len(groups) > limit:
            yield f"  {len(groups) - limit} more groups · see --json for all paths and cases"
        if "coverage" in valid[0]:
            exact = sum(not c["coverage"] for c in valid)
            yield f"Full coverage | {exact}/{len(valid)} match · see --json for details"
        else:
            yield "  Add --full to scan for new dependencies and unresolved loaders."
