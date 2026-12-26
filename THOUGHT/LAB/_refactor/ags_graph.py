"""Compact, read-only entry point for the whole AGS knowledge graph."""
import argparse
import hashlib
import json
from collections import Counter
from functools import lru_cache
from itertools import islice
from contextlib import ExitStack, closing
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time

if __package__:
    from . import install_graph, live_graph as live, graph_search as engines, research, graph_audit
    from .lab_routes import indexed as _indexed
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import install_graph
    import live_graph as live
    import graph_search as engines
    import research
    import graph_audit
    from lab_routes import indexed as _indexed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib.env_paths import PathAliases, lab_relative

graph = live.graph


def area(name):
    path = Path(name)
    parts = path.relative_to(graph.LAB).parts if path.is_relative_to(graph.LAB) else path.parts
    return parts[0] if len(parts) > 1 else "root"


def worker_health(running=None):
    """Inspect the installed guard without running or renewing it."""
    try:
        guard = install_graph.BASE / "tools/check.py"
        if guard.is_symlink() or guard.read_text() != install_graph.runner_check():
            return "Worker pins differ. Review worker changes before install_graph.py --renew."
    except (OSError, ValueError):
        return "Worker pins unavailable. Check the graph installation."
    services = ["ags-graph.service", *(t.replace(".timer", ".service") for t in install_graph.TIMERS)]
    units = services + install_graph.TIMERS
    try:
        raw = subprocess.check_output(
            ["systemctl", "--user", "show", "-p", "Id,ActiveState", *units],
            timeout=3, text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return "Worker state unavailable. Index freshness alone cannot confirm scheduling."
    states = {}
    for block in raw.strip().split("\n\n"):
        row = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        states[row.get("Id")] = row.get("ActiveState")
    if running is not None:
        running.update(unit for unit in services if states.get(unit) in {"active", "activating"})
    issues = []
    for unit in units:
        allowed = {"active", "activating"}
        if unit.startswith("ags-graph-index@") and unit.endswith(".service"):
            allowed.add("inactive")  # successful oneshot waiting for the timer
        if states.get(unit) not in allowed:
            issues.append(f"{unit} {states.get(unit, 'unknown')}")
    return ", ".join(issues)


def index_status(name, state, generation, running, warning, now):
    """Separate the current timer run from the last attempt and publication."""
    if engines.index_current(name, state, generation):
        return "synced"
    active = f"ags-graph-index@{name}.service" in running
    parts = ["refresh running" if active else "refresh pending"]
    if state.get("updated"):
        age = max(0, int(now - state["updated"]))
        parts.append(f"published {age // 60}m ago" if age >= 60 else f"published {age}s ago")
    if state.get("deferred"):
        if state.get("pressure"):
            reason = state["pressure"]
            if reason == "active memory stalls":
                reason = "memory stalls"
            parts.append(f"last delay: {reason}")
        if name == "calls" and state.get("retries"):
            parts.append(f"prior index retained {state['retries']} times")
        if not active and not warning and state.get("recheck_at", 0) <= now:
            parts.append("retry scheduled")
    if name in engines.RECHECK_DELAYS and not active and not warning and state.get("recheck_at", 0) > now:
        parts.append(f"source recheck in {int(state['recheck_at'] - now)}s")
    return " · ".join(parts)


def status(db):
    info = dict(db.execute("SELECT * FROM meta"))
    rows = db.execute("SELECT path,tracked,cbm FROM files").fetchall()
    areas = Counter(area(p) for p, _, _ in rows)
    current = graph.git("rev-parse", "--short=8", "HEAD").decode().strip()
    links, ambiguous = db.execute("SELECT count(*),sum(basis='ambiguous') FROM edges").fetchone()
    yield f"AGS {info['head'][:8]} (checkout {current}) | {len(rows)} files, {sum(not t for _,t,_ in rows)} drafts | {links} links, {ambiguous} ambiguous"
    yield " · ".join(f"{name} {n}" for name, n in areas.most_common(10))
    running = set()
    warning = worker_health(running)
    if warning:
        yield "Graph refresh warning · " + warning
    indexed = engines.read_state()
    files = dict(db.execute("SELECT path,sha FROM files"))
    for name, title in (("calls", "Codebase Memory"), ("semantic", "Semble"), ("docs", "XERJ")):
        state = indexed.get(name, {})
        generation = info["generation"]
        if name == "calls":
            generation = engines.call_key(live, files, dict(db.execute("SELECT * FROM gitlinks")))
            count = sum(c for _, _, c in rows)
        else:
            if name == "semantic":
                generation = engines.semantic_generation(files, state, generation)
            else:
                generation = engines.document_generation(files)
            count = state.get("files_indexed", 0)
        condition = index_status(name, state, generation, running, warning, time.time())
        yield f"{title} · {count} files · {condition}"
    heartbeat = live.STATE / "heartbeat"
    age = int(time.time() - heartbeat.stat().st_mtime) if heartbeat.is_file() else None
    yield f"Last poll {age}s ago" if age is not None else "Watcher has not checked in"


def valid(db, name, expected=None):
    row = db.execute("SELECT sha FROM files WHERE path=?", (name,)).fetchone()
    if not row or (expected and row[0] != expected):
        return False
    p = Path(name)
    return graph.regular(p) and row[0] == graph.digest(p)


def question_hits(db, number, *, related=True):
    """The generated active index owns status. The crosswalk is historical."""
    formula = graph.LAB / "FORMULA"
    active = formula / "active/v2_3"
    index = active / "INDEX.md"
    if not valid(db, str(index)):
        yield "Current Formula index unavailable. Check ags-graph status."
        return
    for line, row in enumerate((graph.ROOT / index).read_text().splitlines(), 1):
        if not row.startswith(f"| Q{number} |"):
            continue
        fields = row.strip("|").rsplit("|", 6)
        if len(fields) != 7:
            return
        status, slug = fields[1].strip(), fields[-1].strip()
        if not re.fullmatch(rf"q{number:02d}_\w+", slug):
            return
        yield f"{index}:{line} \u00b7 Q{number} {status}"
        verdict = active / slug / "VERDICT.md"
        if valid(db, str(verdict)):
            yield str(verdict)
        if not related:
            return
        rows = research.targets(db, f"Q{number}", valid)
        if rows:
            yield (f"{research.counts(rows)} · {research.target_line(rows[0])}"
                   f" · ags-graph research Q{number}")
        memory = research.read_registry(research.MEMORY)
        if any(number in item["questions"] for item in memory["findings"]):
            pairs = research.reviews(db, valid, memory)
            first = next(research.cards(db, f"Q{number}", valid, memory, pairs), None)
            if first:
                yield first
        for path in (formula / "baselines/v2_2" / slug / "VERDICT.md",
                     active / "V2_2_RECONCILIATION.md"):
            if valid(db, str(path)):
                yield str(path)
        return


def metadata(db, path):
    """Skip missing or malformed metadata without disabling general search."""
    if valid(db, str(path)):
        try:
            value = json.loads((graph.ROOT / path).read_text())
        except (OSError, ValueError):
            return {}
        if isinstance(value, dict):
            return value
    return {}


@lru_cache(maxsize=4)
def _compile_moves(*sources):
    """Cache parsed tables by their verified bytes, never by a mutable filename."""
    tables = []
    for source in sources:
        table = json.loads(source)
        if not isinstance(table, dict):
            raise ValueError("Invalid move ledger")
        tables.append(table)
    return PathAliases(*tables, ignore_case=True)


def _moves(db, *paths):
    sources = []
    for path in paths:
        row = db.execute("SELECT sha FROM files WHERE path=?", (str(path),)).fetchone()
        if not row or not graph.regular(path):
            continue
        data = (graph.ROOT / path).read_bytes()
        if hashlib.sha256(data).hexdigest() == row[0]:
            sources.append(data)
    return _compile_moves(*sources)


def moved_path(db, path):
    """Look up old names without executing experiments or changing the writers."""
    local = lab_relative(path)
    if not local.parts or local.is_absolute() or ".." in local.parts:
        return None

    def present(p):
        # A changed file at an old name must also block redirects to its archive.
        # Navigation and trace verify the destination hash before displaying it.
        return _indexed(db, p) or graph.regular(p)

    try:
        if local.parts[0].casefold() == "cat_cas":
            local = Path(*local.parts[1:])
        else:
            lab = _moves(db, graph.LAB / "_refactor/path_aliases.json")
            # A retired directory may still have a sibling guide. Its final
            # file or guide must pass the normal snapshot check in navigation.
            target = lab.resolve(local, lambda p: present(graph.LAB / p), allow_missing=True)
            if target:
                return graph.LAB / target
            # A bare CAT_CAS alias is valid shorthand. Arbitrary names
            # without a matching ledger entry remain ordinary searches.
            if path != local or present(graph.CAT / local):
                return None
        cat = _moves(db, graph.CAT / "control/path_aliases.json",
                     graph.CAT / "_lib/family10h_schedule_aliases.json")
        target = cat.resolve(local, lambda p: present(graph.CAT / p))
        if target:
            return graph.CAT / target
    except (OSError, ValueError):
        return None
    return None


def query_path(db, term):
    """Normalize path arguments while preserving existing repository and vault scopes."""
    if not term:
        return term
    path = Path(term.replace("\\", "/"))
    if _indexed(db, path):
        return str(path)
    if _indexed(db, graph.LAB / path):
        return str(graph.LAB / path)
    return str(moved_path(db, path) or path)


def navigation(db, term, docs=False):
    """Use existing maps for exact names before invoking a search engine."""
    question = re.fullmatch(r"(?:formula[ /]+)?q0?(\d{1,2})", term.strip(), re.I)
    if question:
        yield from question_hits(db, int(question[1]))
        return
    path = Path(term.strip().replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts or path == graph.PROTECTED:
        return
    for candidate in (path, graph.LAB / path):
        if (not docs or candidate.suffix.lower() == ".md") and valid(db, str(candidate)):
            yield str(candidate)
            return
    token = str(path).removeprefix("THOUGHT/LAB/").casefold()
    if "/" not in token:
        token = token.replace(" ", "_").replace("-", "_")
    moved = moved_path(db, path if "/" in str(path) else Path(token))
    if moved:
        if (not docs or moved.suffix.lower() == ".md") and valid(db, str(moved)):
            yield str(moved)
            return
        token = str(moved.relative_to(graph.LAB)).casefold()

    # Prefer project cards over arbitrary READMEs inside a project's history.
    sql = """SELECT path FROM files WHERE tracked=1 AND
             (path GLOB 'THOUGHT/LAB/*/PROJECT_CARD.json' OR
              path GLOB 'THOUGHT/LAB/*/active/*/README.md' OR
              (path GLOB 'THOUGHT/LAB/_lib/*/README.md' AND
               path NOT GLOB 'THOUGHT/LAB/_lib/*/*/README.md') OR
              (path GLOB '*/*/README.md' AND path NOT GLOB '*/*/*/README.md'))
              ORDER BY path"""
    matched = False
    family_checked = False
    for (item,) in db.execute(sql):
        p = Path(item)
        folder = str(p.parent).removeprefix("THOUGHT/LAB/").casefold()
        name = p.parent.name.casefold()
        # Require exact case for broad repo names such as LAW/CONTEXT.
        if not p.is_relative_to(graph.LAB) and str(path) not in (str(p.parent), p.parent.name):
            continue
        # A family like EIGEN_HOLO has several guides. Omit the cards here.
        group = p.name == "PROJECT_CARD.json" and folder.startswith(token + "/")
        if not group and token not in (folder, name, name.removeprefix("birth_of_a_"), name.removesuffix("_lib")):
            continue
        if p.name == "PROJECT_CARD.json":
            if group and not family_checked:
                family_checked = True
                # Use the spelling from the indexed path on case-sensitive disks.
                depth = len(graph.LAB.parts) + len(Path(token).parts)
                overview = Path(*p.parts[:depth]) / "README.md"
                if valid(db, str(overview)):
                    yield str(overview)
            guide = metadata(db, p).get("front_door")
            if not isinstance(guide, str) or not guide:
                continue
            door = p.parent / guide
            if valid(db, str(door)) and (not docs or door.suffix.lower() == ".md"):
                yield str(door)
            if not docs and not group:
                yield item
        elif valid(db, item):
            yield item
        else:
            continue
        matched = True

    if moved and not matched:
        for guide in (moved / "README.md", moved / "docs/README.md",
                      moved.parent / "docs" / (moved.name.upper() + "_README.md")):
            if valid(db, str(guide)):
                yield str(guide)
                return
        if not docs:
            # SQLite LIKE treats underscores in project names as wildcards.
            prefix = str(moved) + "/"
            rows = db.execute("SELECT path FROM files WHERE tracked=1 AND instr(path,?)=1", (prefix,))
            if any(valid(db, name) for name, in rows):
                yield prefix


def search(db, mode, query, limit):
    routes = list(islice(navigation(db, query, docs=mode == "docs"), limit))
    if routes:
        yield from routes[:limit]
        return
    if mode == "find":
        slot = engines.read_state().get("semantic", {}).get("slot")
        if slot is None:
            raise ValueError("Semble has not published its first snapshot")
        hits = engines.sem_run(dict(query=query, slot=slot))
    else:
        try:
            docs = engines.docs_run(dict(query=query))
        except (OSError, subprocess.SubprocessError):
            print("XERJ unavailable here. Using the local text index.", file=sys.stderr)
            docs = engines.lexical(query)
        hits = [(name, None, sha) for name, sha in docs]
    seen = set()
    for name, mark, sha in hits:
        if name in seen or not valid(db, name, sha):
            continue
        seen.add(name)
        yield f"{name}:{mark}" if mode == "find" else name
        if len(seen) == limit:
            return


def overview(db, limit):
    """Rank distinct consumers across the whole checkout, counting each pair once."""
    callers = {}
    sql = """SELECT DISTINCT src,dst FROM edges WHERE basis!='ambiguous' AND
             kind IN ('calls','imports','loads','depends_on','spawns','invokes','tests','inherits')"""
    for a, b in db.execute(sql):
        if area(a) != area(b):
            callers.setdefault(b, []).append(a)
    for b in sorted(callers, key=lambda p: (-len(callers[p]), p)):
        if not valid(db, b):
            continue
        groups = Counter(area(a) for a in callers[b] if valid(db, a))
        if groups:
            yield f"{b} <- " + ", ".join(f"{k} ({v})" for k, v in groups.most_common(4))
            limit -= 1
            if not limit:
                return


def calls(db, name, limit, include_ambiguous=False):
    if not live.CBM.is_file():
        raise ValueError("Codebase Memory is still indexing")
    builtins = {}
    standalone = {}
    reviewed = graph.impact.reviewed_calls()
    with closing(graph.readonly(live.CBM)) as cbm:
        sql = """SELECT DISTINCT a.file_path,coalesce(json_extract(e.properties,'$.line'),a.start_line),
                 b.file_path,coalesce(json_extract(e.properties,'$.candidates'),1),x.sha256,y.sha256,
                 json_extract(e.properties,'$.strategy')
                 FROM nodes b JOIN edges e ON e.target_id=b.id AND e.project=b.project
                 JOIN nodes a ON a.id=e.source_id AND a.project=b.project
                 JOIN file_hashes x ON x.project=a.project AND x.rel_path=a.file_path
                 JOIN file_hashes y ON y.project=b.project AND y.rel_path=b.file_path
                 WHERE b.name=? AND b.project='ags' AND e.type='CALLS' AND a.file_path!=b.file_path
                 ORDER BY 4,1,2"""
        for a, line, b, candidates, x, y, strategy in cbm.execute(sql, (name,)):
            uncertain = graph.impact.uncertain_call(candidates, strategy)
            if uncertain and not include_ambiguous:
                continue
            if valid(db, a, x) and valid(db, b, y):
                if uncertain and ((a, b, name, x, y) in reviewed
                                  or graph.impact.builtin_collision(graph.ROOT, Path(a), x, name, builtins)):
                    continue
                if uncertain and b.endswith(".lean"):
                    if a not in standalone:
                        standalone[a] = graph_audit.standalone(a, x)
                    if standalone[a]:
                        continue
                mark = "ambiguous" if uncertain else "indexed"
                yield f"{a}:{line} -> {b} · {name} ({mark})"
                limit -= 1
                if not limit:
                    return


def reviewed_pairs(db, memory=None):
    return research.reviews(db, valid, memory if memory is not None else research.read_registry(research.MEMORY))


def vault_view(db, decorate=None):
    if __package__:
        from .vault_graph import Overlay
    else:
        from vault_graph import Overlay
    return Overlay(db, graph.ROOT, decorate=decorate)


def research_hits(args, db, overlay):
    # Keep evidence, project routes and proposed transfers distinct.
    if args.against and args.kind not in (None, "lead", "transfer"):
        raise ValueError("--against is for research leads and transfers")
    mode = args.kind or ("lead" if args.against else None)
    if mode not in (None, "target", "memory", "reuse", "lead", "transfer"):
        raise ValueError("Choose research --kind target, memory, reuse, transfer or lead")
    term = args.term.strip().removeprefix("THOUGHT/LAB/")
    if not research.words(term) or Path(term).is_absolute() or ".." in Path(term).parts:
        raise ValueError("Supply a question, topic or relative project path")
    number = research.topic_number(term)
    if mode == "transfer":
        yield from islice(research.transfers(db, term, valid, args.against), args.limit)
        return
    rows = research.targets(db, term, valid) if mode not in ("memory", "reuse") else []
    if mode == "target":
        for row in rows[:args.limit]:
            yield research.target_line(row)
        return
    memory = research.read_registry(research.MEMORY)
    pairs = research.reviews(db, valid, memory)
    findings = research.cards(db, term, valid, memory, pairs, implementations=mode == "reuse")
    if mode == "reuse":
        yield from islice(findings, args.limit)
        return
    results = []
    known = []
    if mode != "lead":
        known = [*research.transfers(db, term, valid), *findings]
        board = research.headline(db, term, valid)
        if board and mode == "memory":
            known.insert(1, board)
    if mode == "memory":
        yield from known[:args.limit]
        return
    if not mode:
        if number:
            status = next(question_hits(db, number, related=False), "")
            if status:
                summary = research.relative(status)
                if rows:
                    summary += f" · {research.counts(rows)} · {research.target_line(rows[0])}"
                results.append(summary)
        if known:
            results.append(known.pop(0))
        if rows and not number and len(results) < args.limit:
            results.append(research.target_line(rows[0]))
        if board and len(results) < args.limit:
            results.append(board)
    if len(results) < args.limit:
        try:
            seed = graph.connections.scope(db, term)
        except ValueError:
            seed = rows[0][0] if rows else None
        if seed is not None:
            remaining = args.limit - len(results) if mode else 1
            reviewed = frozenset() if args.include_reviewed else pairs
            results.extend(research.proposed(db, seed, args.against, overlay, remaining,
                                             memory, reviewed, rows, broad=bool(number and mode)))
        elif overlay and not number and args.against in (None, "vault"):
            for path in overlay.search(term, 1):
                results.append(f"[vault lead] {path} · topic match only")
    if not mode:
        results.extend(known)
        results.extend(research.target_line(row) for row in rows[1:args.limit])
    yield from results[:args.limit]


def query(args, db, stack):
    mode, term = args.command, args.term
    if mode == "audit":
        from _tools import lab_inventory
        if term in lab_inventory.AUDITS:
            yield from lab_inventory.show(db, args)
            return
        if term in ("holo", "harnesses"):
            if term == "holo":
                from _tools import compass_inventory as audit
            else:
                from _tools import harness_inventory as audit
            report = audit.inventory(db)
            if args.json:
                yield json.dumps(report, ensure_ascii=False)
            else:
                yield from audit.display(report, args.limit)
            return
        report = graph_audit.review(db)
        if not term:
            report["drift"] = lab_inventory.audit(db, "drift")
        if args.json:
            yield json.dumps(report, ensure_ascii=False)
        else:
            yield from graph_audit.display(report)
            if "drift" in report:
                drift = report["drift"]
                yield (f"{len(drift['inventory'])} architecture candidates in the latest indexed commit, "
                       f"{len(drift['skipped'])} unchecked. Inspect with ags-graph audit drift")
        return
    if mode == "brief":
        overlay = stack.enter_context(closing(vault_view(db))) if args.vault else None
        yield from research.brief(db, term, valid, overlay)
        return
    if mode == "replay":
        if __package__:
            from . import replay_doctor
        else:
            import replay_doctor
        indexed = replay_doctor.indexed_imports(db)
        db.rollback()  # Release the read snapshot before an optional full source scan.
        report = replay_doctor.build(indexed, term, args.full)
        if args.json:
            yield json.dumps(report, ensure_ascii=False)
        else:
            yield from replay_doctor.display(report, args.limit)
        return
    if mode == "map":
        if __package__:
            from . import experiment_map
        else:
            import experiment_map
        if getattr(args, "topics", False):
            scope = experiment_map.resolve(db, term)
            if db.execute("SELECT 1 FROM files WHERE path=?", (str(scope),)).fetchone():
                raise ValueError("Choose a Lab folder for --topics")
            rows = research.targets(db, "", valid, scope=scope)
            if args.json:
                entries = [dict(folder=research.relative(p), guide=research.relative(name),
                                line=line, target=topic) for p, name, line, topic in rows]
                yield json.dumps(dict(scope=research.relative(scope), investigations=entries), ensure_ascii=False)
            else:
                label = "investigation" if len(rows) == 1 else "investigations"
                yield f"{research.relative(scope)} | {len(rows)} {label} · tracked declarations only"
                for _, name, line, topic in rows[:args.limit]:
                    yield f"{Path(name).relative_to(scope)}:{line} · {topic}"
            return
        report = experiment_map.build(db, term, valid, args.band, args.json, args.limit)
        if args.json:
            yield json.dumps(report, ensure_ascii=False)
        else:
            yield from experiment_map.display(report)
        return
    if mode == "status":
        yield from status(db)
        return
    if mode == "overview":
        yield from overview(db, args.limit)
        return
    if mode == "research" and not term:
        yield from islice(research.overview(db, valid), args.limit)
        return
    if not term and mode != "vault":
        raise ValueError("Supply a path, symbol or query")
    if mode in ("find", "docs"):
        yield from search(db, mode, term, args.limit)
        return
    if mode == "calls":
        yield from calls(db, term, args.limit, args.include_ambiguous)
        return
    overlay = None
    explicit = (mode == "vault" or args.vault or
                any(Path(p).parts[:1] == ("vault",) for p in (term, args.against, args.to) if p))
    automatic = not args.against and not args.no_vault and (
        (mode == "discover" and args.kind in (None, "transfer", "related"))
        or (mode == "research" and args.kind in (None, "lead"))
    )
    if explicit and args.no_vault:
        raise ValueError("Vault path supplied with --no-vault")
    if automatic or explicit:
        try:
            if mode == "trace":
                def decorate(view):
                    graph_audit.decorate(view, args.kind, args.include_ambiguous)
                overlay = stack.enter_context(closing(vault_view(db, decorate)))
            else:
                overlay = stack.enter_context(closing(vault_view(db)))
            db = overlay.db
        except (ImportError, OSError, ValueError) as exc:
            if explicit:
                raise ValueError("Cannot load selected vault notes") from exc
            print("Vault unavailable. Showing repository leads only.", file=sys.stderr)
    if mode == "research":
        yield from research_hits(args, db, overlay)
    elif mode == "vault":
        notes, files, pairs = db.execute(
            "SELECT count(DISTINCT src),count(DISTINCT dst),count(*) FROM "
            "(SELECT DISTINCT src,dst FROM edges WHERE kind IN ('vault_cites','vault_path'))"
        ).fetchone()
        yield (f"{len(overlay.notes)} active notes · {overlay.counts['wiki']} wiki links · "
               f"{pairs} direct links from {notes} notes to {files} repo files · "
               f"{len(overlay.gaps)} unresolved file URLs")
        if term:
            yield from overlay.search(term, args.limit)
    elif mode == "discover":
        memory = research.read_registry(research.MEMORY)
        history = frozenset() if args.include_reviewed else reviewed_pairs(db, memory)
        for lead in research.suggestions(db, query_path(db, term), query_path(db, args.against),
                                         args.kind, args.limit, overlay, memory, history,
                                         automatic and overlay is not None):
            yield graph.connections.display(lead)
    else:
        key = str(graph.connections.scope(db, query_path(db, term)))
        yield from graph.trace(db, key, args.out, args.depth, [args.kind] if args.kind else None,
                               args.limit, query_path(db, args.to), overlay, include_ambiguous=args.include_ambiguous)


def main():
    parser = argparse.ArgumentParser(prog="ags-graph", description=__doc__)
    parser.add_argument("command", nargs="?", default="status",
                        choices=("status", "audit", "overview", "brief", "map", "replay", "find", "docs", "calls", "trace", "discover", "vault", "research"))
    parser.add_argument("term", nargs="?", help="AGS or Lab-relative path, symbol or quoted question")
    parser.add_argument("--limit", type=int, choices=range(1, 11), default=3)
    focus = parser.add_mutually_exclusive_group()
    focus.add_argument("--band", "--group", help="Focus a map on a numbered band, named group or shared files")
    focus.add_argument("--topics", action="store_true", help="Map tracked research topics and their guides")
    parser.add_argument("--json", action="store_true", help="Full map, graph audit or replay diagnostics as JSON")
    parser.add_argument("--full", action="store_true", help="Rebuild live replay coverage in memory")
    parser.add_argument("--depth", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--out", action="store_true")
    parser.add_argument("--include-ambiguous", action="store_true", help="Show uncertain trace and call matches")
    parser.add_argument("--to")
    parser.add_argument("--against")
    parser.add_argument("--kind", help="For research, choose target, memory, reuse, transfer or lead")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--vault", action="store_true", help="Require the selected vault overlay")
    selection.add_argument("--no-vault", action="store_true", help="Limit discovery to AGS")
    parser.add_argument("--include-reviewed", action="store_true", help="Also show completed discovery pairs")
    args = parser.parse_args()
    if (args.band is not None or args.topics) and args.command != "map":
        parser.error("--band, --group and --topics apply to map only")
    if args.full and args.command != "replay":
        parser.error("--full applies to replay only")
    if args.json and args.command not in ("map", "replay", "audit"):
        parser.error("--json applies to map, audit and replay only")
    try:
        live.boundary()
        with ExitStack() as stack:
            local_trace = args.command == "trace" and not (
                args.vault or any(Path(p).parts[:1] == ("vault",) for p in (args.term, args.against, args.to) if p))
            if local_trace:
                # Only temporary tables are writable until the review is installed.
                uri = live.DB.resolve().as_uri() + "?mode=ro"
                db = stack.enter_context(closing(sqlite3.connect(uri, uri=True)))
                db.execute("PRAGMA temp_store=MEMORY")
            else:
                db = stack.enter_context(closing(graph.readonly(live.DB)))
            db.execute("BEGIN")
            if dict(db.execute("SELECT * FROM meta")).get("root") != str(graph.ROOT):
                raise ValueError("Unexpected graph root")
            if local_trace:
                graph_audit.decorate(db, args.kind, args.include_ambiguous)
            lines = list(query(args, db, stack))
        if not lines:
            print("No current match. Check ags-graph status before inferring absence.")
        for line in lines:
            print(line if args.json or len(line) <= 550 else line[:547]+"...")
    except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError) as exc:
        if isinstance(exc, subprocess.SubprocessError):
            parser.error("Local worker unavailable. Check the graph service and namespace access.")
        parser.error(str(exc))


if __name__ == "__main__":
    main()
