"""Select and verify contiguous implementation evidence for a committed Birdseye map."""
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
import math
import sqlite3

import graph_rank
import pack

CBM = Path.home() / ".local/share/ags-graph/cbm/db/ags.db"
FORMAT = "line-ranges-v1"


@dataclass
class Unit:
    start: int
    end: int
    symbol: str
    callers: set = field(default_factory=set)
    external: set = field(default_factory=set)


def read_units(rows, scope, edges, source=None):
    """Join only the same project, content and indexed caller pairs as the file graph."""
    prefix = "THOUGHT/LAB/" if scope == "lab" else ""
    allowed = {prefix + n: n for n, r in rows.items()
               if r.digest and r.lines and r.kind in ("code", "test")}
    pairs = {(a, b) for a, b, k, basis in edges if k == "calls" and basis == "indexed"}
    by_id = {}
    with closing(sqlite3.connect((source or CBM).resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        projects = db.execute("SELECT name FROM projects WHERE root_path=?", (str(pack.REPO),)).fetchall()
        pack.require(len(projects) == 1, "Check the Codebase Memory project for this repository")
        project = projects[0]
        matches = {p: allowed[p] for p, h in db.execute(
            "SELECT rel_path,sha256 FROM file_hashes WHERE project=?", project)
                   if p in allowed and rows[allowed[p]].digest == h}
        for node, path, start, end, name in db.execute(
                "SELECT id,file_path,start_line,end_line,name FROM nodes "
                "WHERE project=? AND label IN ('Function','Method')", project):
            if path not in matches or not start or not end:
                continue
            n = matches[path]
            row = rows[n]
            if not (1 <= start <= end <= len(row.lines)) or not name:
                continue
            if name not in " ".join(row.lines[start-1:min(end, start+4)]):
                continue
            key = start, end
            unit = row.units.setdefault(key, Unit(start, end, name))
            by_id[node] = (n, unit)
        for path, target, candidates, strategy in db.execute("""
            SELECT a.file_path, e.target_id, json_extract(e.properties,'$.candidates'),
                   json_extract(e.properties,'$.strategy')
            FROM edges e JOIN nodes a ON a.id=e.source_id
            WHERE e.project=? AND e.type='CALLS'""", project):
            if path not in matches or target not in by_id or candidates != 1 or not strategy:
                continue
            if strategy in ("suffix_match", "unique_name"):
                continue
            src = matches[path]
            dst, unit = by_id[target]
            if (src, dst) not in pairs:
                continue
            unit.callers.add(src)
            if graph_rank.area(src) != graph_rank.area(dst):
                unit.external.add(src)
    pack.require(by_id and any(u.callers for _, u in by_id.values()),
                 "No matching Codebase Memory implementations. Check ags-graph status.")
    return len(matches)


def spans(numbers):
    for _, grouped in groupby(enumerate(sorted(numbers)), lambda p: p[1] - p[0]):
        group = [n for _, n in grouped]
        yield group[0], group[-1]


def block(lines, numbers):
    """One range marker instead of a repeated source line number on every line."""
    return "".join(f":{a}+{b-a+1}\n" + "\n".join(lines[a-1:b]) + "\n" for a, b in spans(numbers))


def complete(unit, selected, lines):
    return all(i in selected or not lines[i-1].strip() for i in range(unit.start, unit.end+1))


def decisions(rows, strategy):
    """Cover areas and cross-area dependencies, then maximize distinct callers per source character."""
    choices, leads = [], {}
    represented = {graph_rank.area(n) for n, r in rows.items() if r.whole and
                   any(u.end > u.start and complete(u, r.quoted, r.lines) for u in r.units.values())}
    for n, r in rows.items():
        if r.whole or r.alias or not r.units:
            continue
        area = graph_rank.area(n)
        support = r.signals.score()
        for key, unit in r.units.items():
            if any(unit.start <= i <= unit.end for i in r.withheld):
                continue
            if unit.end == unit.start and not unit.callers:
                continue
            size = sum(len(l) + 1 for l in r.lines[unit.start-1:unit.end])
            # Do not award repeated calls from the same file extra credit.
            benefit = len(unit.callers) + len(unit.external)
            if strategy == "connections":
                benefit = len(unit.callers)
            if strategy == "breadth":
                benefit = math.log2(1 + benefit)
            divisor = math.sqrt(size) if strategy == "breadth" else size
            score = (benefit or 1) / divisor
            item = (not bool(unit.callers), -score, -support, n, key)
            choices.append(item)
            if strategy == "connections" and area not in represented and unit.start < unit.end:
                leads[area] = min(item, leads.get(area, item))
    ordered = sorted(choices)
    if strategy != "connections":
        return ordered
    # Include each representative and bridge once, and break ties by the file graph.
    first = set(leads.values())
    return sorted(ordered, key=lambda x: (x not in first, not rows[x[3]].units[x[4]].external))


def choose(rows, ids, budget, count, focus, strategy):
    """Spend available space on full files where possible, otherwise on whole definitions."""
    pack.require(strategy in {"density", "breadth", "connections"}, "Unknown allocation strategy")
    for n in focus:
        pack.require(n in ids and rows[n].kind in ("code", "test") and rows[n].lines,
                     f"Requested source is outside the eligible map: {n}")
    unique, leaders = {}, {}
    counts = Counter()
    order = sorted((n for n in ids if rows[n].lines),
                   key=lambda n: (n not in focus, -rows[n].signals.score(), n))
    for n in order:
        r = rows[n]
        r.quoted, r.whole, r.alias, r.reason = set(), False, "", ""
        r.snippet, r.depth = "", 0
        r.form = "locator" if r.hint else "path"
        canonical = unique.setdefault(r.oid, n)
        if canonical != n and n not in focus:
            r.alias = canonical
            r.reason = "identical to " + canonical
            continue
        group = (str(Path(n).parent), r.kind)
        counts[group] += 1
        r.position = counts[group]
        leaders.setdefault(group, n)
        if r.position == 1 or r.signals.peers or r.signals.inferred:
            r.quoted.update(r.intro)
            r.reason = "directory representative" if r.position == 1 else "linked evidence"
        if n in focus:
            r.quoted = set(range(1, len(r.lines)+1)) - r.withheld
            r.reason = "requested topic"
            r.whole = True
    # Check if all eligible code and tests fit, before prioritizing any subset.
    # Count only the incremental cost beyond the existing orientation lines.
    total = sum(count(block(rows[n].lines, rows[n].quoted)) for n in order if rows[n].quoted)
    pack.require(total < budget, "Required evidence and focus files exceed budget. Nothing published.")
    remaining = budget - total
    entire, costs = [], 0
    for n in order:
        r = rows[n]
        if r.kind not in ("code", "test") or r.whole or r.alias:
            continue
        cost = count("\n".join(r.lines)) + 10 + 10 * len(r.withheld) - count(block(r.lines, r.quoted))
        costs += cost
        if costs >= remaining:
            break
        entire.append(n)
    else:
        for n in entire:
            r = rows[n]
            r.quoted = set(range(1, len(r.lines)+1)) - r.withheld
            r.reason, r.whole = "all eligible code fits", True
        remaining -= costs

    # Reserve a separator margin. The final joined Markdown is always recounted.
    candidates = decisions(rows, strategy)
    for _, _, _, n, key in candidates:
        if remaining < 30:
            break
        r = rows[n]
        unit = r.units[key]
        if complete(unit, r.quoted, r.lines):
            continue
        include = set(range(unit.start, unit.end+1)) - r.quoted
        if not include:
            continue
        if len(include) > remaining:
            continue
        cost = count(block(r.lines, include))
        if cost > remaining:
            continue
        r.quoted.update(include)
        r.reason = "called implementation" if unit.callers else r.reason or "implementation"
        remaining -= cost

    for n in order:
        r = rows[n]
        if r.quoted:
            r.snippet = block(r.lines, r.quoted)
            r.form = "excerpt"
            r.depth = sum(u.end > u.start and not u.symbol.startswith("<") and complete(u, r.quoted, r.lines)
                          for u in r.units.values())
        elif not r.reason:
            r.reason = "locator only"
    return len(leaders)


def metrics(rows, lines_by_name=None):
    """Count definition ranges, distinct caller coverage and complete implementation files."""
    out = Counter()
    areas, eligible_areas = set(), set()
    for name, r in rows.items():
        if not r.lines or r.kind not in ("code", "test"):
            continue
        chosen = lines_by_name.get(name, set()) if lines_by_name is not None else r.quoted
        out["source_files"] += 1
        if chosen and all(not l.strip() or i in chosen for i, l in enumerate(r.lines, 1)):
            out["complete_files"] += 1
        for u in r.units.values():
            if u.end <= u.start or u.symbol.startswith("<"):
                continue
            eligible_areas.add(graph_rank.area(name))
            found = complete(u, chosen, r.lines)
            out["units"] += 1
            out["covered"] += found
            if found:
                areas.add(graph_rank.area(name))
            if u.callers:
                out["called"] += 1
                out["called_covered"] += found
                out["pairs"] += len(u.callers)
                out["pairs_covered"] += len(u.callers) * found
            if u.external:
                out["bridge"] += 1
                out["bridge_covered"] += found
    out["areas"] = len(areas)
    out["eligible_areas"] = len(eligible_areas)
    return dict(out)
