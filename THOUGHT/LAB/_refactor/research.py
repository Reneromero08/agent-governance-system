"""Read-only Lab question routing and reviewed research. No experiment imports."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import symtable

if __package__:
    from . import board, repo_graph as graph
else:
    import board
    import repo_graph as graph

LAB = graph.LAB
COMPASS = graph.connections.COMPASS
QUESTION = re.compile(r"(?:formula[ /]+)?q0?([1-9]\d?)", re.I)
MEMORY = Path(__file__).with_name("research_memory.json")
HISTORY = Path(__file__).with_name("reviewed_connections.json")
BRIEF_REGISTRY_HINT = (
    "Reviewed brief registry unavailable or out of sync with the graph index. "
    "Check ags-graph status and retry."
)


def read_registry(path):
    if path.is_symlink():
        raise ValueError("Linked research registry")
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def symbol_hash(data, name):
    """Fingerprint an explicitly reviewed standalone function and its imports.

    A scientific method can be reused independently of a model's paths. Only
    allow simple functions with unambiguous module imports and builtins here.
    Never infer equivalence of whole programs from a matching function.
    """
    try:
        tree = ast.parse(data)
        symbols = symtable.symtable(data, "<review>", "exec")
    except (SyntaxError, ValueError, UnicodeError):
        return None
    functions = [s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == name]
    if len(functions) != 1:
        return None
    fn = functions[0]
    if (fn.decorator_list or fn.returns or fn.args.defaults or any(fn.args.kw_defaults)
            or any(a.annotation for a in ast.walk(fn) if isinstance(a, ast.arg))):
        return None
    tables = [s for s in symbols.get_children() if s.get_lineno() == fn.lineno and s.get_name() == name]
    if len(tables) != 1:
        return None
    # Include names referenced by comprehensions and nested functions.
    required = {name}
    while tables:
        table = tables.pop()
        required.update(s.get_name() for s in table.get_symbols() if s.is_global())
        tables.extend(table.get_children())
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if bound == "*" or (bound in required and (
                        not isinstance(node, ast.Import) or node not in tree.body)):
                    return None
                if bound in required:
                    imports.append((bound, alias.name))
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load) and node.id in required:
            return None
        elif (isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
              and node is not fn and node.name in required):
            return None
    bound = {alias for alias, _ in imports}
    if (len(bound) != len(imports) or name in bound
            or required - bound - {name, "range", "enumerate", "len", "int", "float", "abs"}):
        return None
    return hashlib.sha256(repr((ast.dump(fn), sorted(imports))).encode()).hexdigest()


def reviews(db, valid, memory):
    """Return the current endpoint pairs. Receipt and input pins are always strict."""
    pairs = set()
    for record in read_registry(HISTORY):
        pair, receipt = record["pair"], record["receipt"]
        if len(pair) != 2 or not receipt:
            raise ValueError("Expected two endpoints and a receipt")
        check = next((memory["checks"][p] for p in pair if p in memory["checks"]), {})
        if not all(valid(db, p, sha) for pins in (receipt, check.get("inputs", {}))
                   for p, sha in pins.items()):
            continue
        live = {}
        for p, sha in pair.items():
            if valid(db, p, sha):
                live[p] = sha
                continue
            scope = check.get("scope", {})
            if scope.get("file") != p or scope.get("original") != sha:
                break
            row = db.execute("SELECT sha FROM files WHERE path=? AND tracked=1", (p,)).fetchone()
            if not row or not valid(db, p, row[0]):
                break
            data = (graph.ROOT / p).read_bytes()
            if (not scope.get("sha256") or hashlib.sha256(data).hexdigest() != row[0]
                    or symbol_hash(data, scope["function"]) != scope["sha256"]):
                break
            live[p] = row[0]
        if len(live) == 2:
            pairs.add(frozenset(live.items()))
    return pairs


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def topic_number(term):
    match = QUESTION.fullmatch(term.strip())
    return int(match[1]) if match else None


def targets(db, term, valid, *, scope=None):
    """Group repeated declarations by investigation, keeping nested guides distinct."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='research_targets'").fetchone():
        return []
    number = topic_number(term)
    tokens = words(term)
    if not tokens and scope is None:
        return []
    sql = """SELECT DISTINCT path, line, topic, sha FROM research_targets JOIN files USING(path)
             WHERE tracked=1"""
    if scope is not None:
        sql += " AND instr(path,?)=1"
        rows = list(db.execute(sql, (str(scope) + "/",)))
    else:
        rows = list(db.execute(sql + " AND question=?", (number,)) if number else db.execute(sql))
    guides = ("README.md", "PROTOCOL.md", "REPORT.md", "RESULTS.md")
    homes = {Path(name).parent for name, *_ in rows if Path(name).name in guides}
    groups = {}
    for name, line, topic, sha in rows:
        if not number and not tokens <= words(name + " " + topic):
            continue
        p = Path(name)
        folder = p.parent
        if p.is_relative_to(COMPASS):
            lane = graph.connections.experiment(p)
            folder = next(parent for parent in p.parents if parent == lane or parent in homes)
        band = re.fullmatch(r"(BAND|REPLAY|TRANSFER)(\d+)\.md", p.name)
        priority = guides.index(p.name) if p.name in guides else 4 if band else 5 if p.suffix == ".md" else 6
        rank = (priority, -int(band[2]) if band else 0, len(p.parts), name)
        groups.setdefault((folder, topic), []).append((rank, name, line, topic, sha))
    results = []
    # The Compass root protocol describes the program, not another experiment.
    has_children = any(p != COMPASS and p.is_relative_to(COMPASS) for p, _ in groups)
    for (folder, _), candidates in sorted(groups.items()):
        if folder == COMPASS and has_children:
            continue
        for rank, name, line, topic, sha in sorted(candidates):
            if valid(db, name, sha):
                results.append((folder, name, line, topic))
                break
    if number and results:
        first = read_registry(MEMORY).get("routes", {}).get(str(number))
        results.sort(key=lambda row: relative(row[0]) != first)
    return results


def relative(path):
    return str(path).removeprefix("THOUGHT/LAB/")


def counts(rows):
    areas = Counter("Compass" if folder.is_relative_to(COMPASS) else folder.relative_to(LAB).parts[0]
                    for folder, *_ in rows)
    return ", ".join(f"{n} {area} investigation{'s' if n != 1 else ''}"
                     for area, n in areas.most_common(3))


def target_line(row):
    _, name, line, topic = row
    return f"[target] {topic} · {relative(name)}:{line}"


def transfers(db, term, valid, against=None):
    """Only show conclusions from graph-backed, still-current reviewed records."""
    evidence = graph.evidence_links
    for card in evidence.registry(db, graph.ROOT).get("transfers", []):
        pins = card["pins"]
        tokens = words(" ".join([card["method"], card["topics"], *(p["path"] for p in pins.values())]))
        number = topic_number(term)
        if number and number not in card.get("questions", []):
            continue
        if (not number and not words(term) <= tokens) or (against and not words(against) <= tokens):
            continue
        report = pins["report"]["path"]
        historical = "snapshot" in card
        kind = "historical_research_transfer" if historical else "research_transfer"
        if (not evidence.transfer_valid(card, lambda p, sha: valid(db, str(p), sha), graph.git)
                or not db.execute("SELECT 1 FROM edges WHERE src=? AND dst=? AND kind=? "
                                  "AND detail=? AND basis='sha256'",
                                  (str(LAB / report), str(LAB / pins["study"]["path"]), kind,
                                   evidence.transfer_name(card))).fetchone()):
            yield f"[recheck] {report} · transfer inputs changed or unindexed"
            continue
        label = "transfer"
        if historical:
            label = f"historical transfer @ {card['snapshot']['revision'][:9]} · current study not replayed"
        yield (f"[{label}] {card['method']} · {card['finding']} · {card['limit']} · {report}")


def paragraphs(text):
    """Match one reviewed paragraph even when a growing report moves it."""
    for entry in re.finditer(r"(?m)^(?!\s*$).+?(?=\n[ \t]*\n|\Z)", text, re.S):
        body = " ".join(entry[0].split())
        yield hashlib.sha256(body.encode()).hexdigest(), text.count("\n", 0, entry.start()) + 1


def current_text(db, path, valid, *, stale=""):
    row = db.execute("SELECT sha FROM files WHERE path=? AND tracked=1", (str(path),)).fetchone()
    if not row:
        return ""
    if valid(db, str(path), row[0]):
        data = (graph.ROOT / path).read_bytes()
        if hashlib.sha256(data).hexdigest() == row[0]:
            return data.decode("utf-8")
    return stale


def _route_state(db, valid):
    """Return current brief routes and whether a tracked registry is out of sync."""
    text = current_text(db, LAB / "_refactor/reviewed_connections.json", valid, stale=None)
    if text is None:
        return [], True
    if not text:
        return [], False
    return [record for record in json.loads(text)
            if "brief" in record and len(record["pair"]) == 2 and record["receipt"]], False


def routes(db, valid):
    """Only the current tracked registry can route a checked finding to another lane."""
    yield from _route_state(db, valid)[0]


def confirmed(db, valid, record):
    for path, expected in (*record["pair"].items(), *record["receipt"].items()):
        if (not path.startswith(str(LAB) + "/") or ".." in Path(path).parts
                or not db.execute("SELECT 1 FROM files WHERE path=? AND tracked=1 AND sha=?",
                                  (path, expected)).fetchone() or not valid(db, path, expected)):
            return False
    return True


def _under_folder(path, root):
    path = Path(path)
    if ".." in path.parts:
        return False
    try:
        return bool(path.relative_to(root).parts)
    except ValueError:
        return False


def _folder_pointers(db, valid, root, entries):
    pointers = []
    seen = set()
    for item in entries:
        key = item["brief"]["key"]
        if key.casefold() in seen:
            continue
        if not any(_under_folder(path, root) for path in (*item["pair"], *item["receipt"])):
            continue
        seen.add(key.casefold())
        if confirmed(db, valid, item):
            pointers.append(f"Reviewed | ags-graph brief {key}")
        else:
            pointers.append(f"Recheck {key} | ags-graph brief {key}")
        if len(pointers) == 2:
            break
    return pointers


def brief(db, term, valid, overlay=None):
    """Five short answers, followed by the exact source pair and reproduction entry."""
    if __package__:
        from . import experiment_map
    else:
        import experiment_map
    entries, registry_unavailable = _route_state(db, valid)
    if not term:
        if registry_unavailable:
            yield BRIEF_REGISTRY_HINT
            return
        for item in entries:
            info = item["brief"]
            yield f"{info['key']} | {info['question']}"
        return
    key = term.strip().casefold()
    for item in entries:
        info = item["brief"]
        if key not in {s.casefold() for s in [info["key"], *info["names"]]}:
            continue
        if not confirmed(db, valid, item):
            yield f"Recheck {info['key']} | A source or control changed. Withholding the finding."
            return
        for name in ("question", "result", "limit", "reuse", "next"):
            yield f"{name.title()} | {info[name]}"
        yield "Sources | " + " · ".join(map(relative, item["pair"]))
        yield "Check | _refactor.test_research_bridges.ResearchBridges." + info["test"]
        if overlay:
            for note in overlay.search(info["vault"], 1):
                yield "Vault lead | " + note
        return
    folders = []
    try:
        lines = list(experiment_map.brief(db, term, valid, on_folder=folders.append))
    except experiment_map.NoIndexedPath as exc:
        if registry_unavailable:
            raise experiment_map.NoIndexedPath(f"{exc} · {BRIEF_REGISTRY_HINT}") from exc
        raise
    if folders and folders[0] != LAB:
        pointers = _folder_pointers(db, valid, folders[0], entries)
        if pointers:
            at = len(lines) - 1 if lines and lines[-1].startswith("Map | ") else len(lines)
            lines[at:at] = pointers
    yield from lines


def connections_for_lanes(db, valid, sources):
    """A new cross-project receipt is a reference. It does not inherit the original finding."""
    for record in routes(db, valid):
        info = record["brief"]
        if not any(relative(path).startswith(folder + "/") for folder in sources
                   for path in (*record["pair"], *record["receipt"])):
            continue
        if not confirmed(db, valid, record):
            continue
        for dst in record["pair"]:
            for src, kind, sha in db.execute("""
                    SELECT DISTINCT e.src,e.kind,f.sha FROM edges e JOIN files f ON f.path=e.src
                    WHERE e.dst=? AND f.tracked=1 AND
                    e.kind IN ('hash_ref','research_transfer') AND e.basis='sha256'
                    ORDER BY e.src""", (dst,)):
                a, b = Path(relative(src)), Path(relative(dst))
                if (not src.startswith(str(LAB) + "/") or ".." in a.parts or a.is_absolute()
                        or len(a.parts) < 2 or a.parts[0].startswith("_")
                        or a.parts[0] == b.parts[0] or "archive" in {part.lower().strip("_") for part in a.parts}
                        or a.name == "CANONICAL_POINTERS.json" or not valid(db, src, sha)):
                    continue
                yield info["key"], str(a), str(b), kind, sha


def cards(db, term, valid, memory, pairs, *, implementations=False):
    number = topic_number(term)
    tokens = words(term)
    current = {p for pair in pairs for p, _ in pair}
    for card in memory["findings"]:
        review = card.get("review")
        context = " ".join([card["source"], card["topics"], card["finding"],
                            card.get("reuse", ""), review or ""])
        if number:
            if number not in card["questions"]:
                continue
        elif not tokens or not tokens <= words(context) | {f"q{n}" for n in card["questions"]}:
            continue
        source = LAB / card["source"]
        text = current_text(db, source, valid)
        if not text:
            continue
        line = dict(paragraphs(text)).get(card["paragraph"])
        if not line or (review and review not in current):
            if not implementations:
                yield f"[recheck] {card['source']} · source, input or replay changed"
            continue
        code = card.get("reuse")
        reuse = f" · reuse {code}" if code and valid(db, str(LAB / code)) else ""
        if implementations and not reuse:
            continue
        yield f"[{card['kind']}] {card['finding']} · {card['source']}:{line}{reuse}"


def headline(db, term, valid):
    """Offer one current, tracked handoff or legacy headline within the search budget."""
    tokens = words(term)
    if not tokens:
        return None
    folder = LAB / "_refactor/handoffs"
    cards = []
    for name, in db.execute("SELECT path FROM files WHERE tracked=1 AND path GLOB ?",
                            (f"{folder}/*.md",)):
        path = Path(name)
        if path.parent != folder or path.name == "README.md":
            continue
        try:
            body = current_text(db, path, valid)
            if body:
                cards.append(board.card(path.name, body))
        except (OSError, ValueError):
            continue
    cards.sort(key=board.card_order, reverse=True)
    text = current_text(db, LAB / "HORMIGUA_MESSAGE_BOARD.md", valid)

    def match(msg):
        return 1 if tokens <= words(msg.title + " " + " ".join(msg.lanes)) else -1

    result = board.pointer(board.merge(text, cards), match)
    return f"[board] {result}" if result else None


def overview(db, valid):
    memory = read_registry(MEMORY)
    yield (f"{len(memory['findings'])} curated findings · "
           f"{len(reviews(db, valid, memory))}/{len(read_registry(HISTORY))} reviewed pairs current")
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='research_targets'").fetchone():
        top = db.execute("""SELECT question FROM research_targets JOIN files USING(path)
                            WHERE tracked=1 GROUP BY question ORDER BY count(*) DESC,question LIMIT 3""")
        for number, in top:
            rows = targets(db, f"Q{number}", valid)
            if rows:
                yield f"Q{number} · {counts(rows)} with declared targets"


def lead_line(lead):
    def point(endpoint):
        path = relative(endpoint["path"])
        mark = " (draft)" if not endpoint["tracked"] and not path.startswith("vault/") else ""
        return f"{path}:{min(endpoint['lines'].values())}{mark}"
    return f"[hypothesis] {point(lead['source'])} ↔ {point(lead['target'])} · {lead['check']}"


def suggestions(db, seed, against, kind, limit, overlay, memory, pairs, automatic):
    """Skip an invalid method match even if a different partner offers it."""
    rejected = {name: set(memory["checks"][name]["rejected_method"])
                for pair in pairs for name, _ in pair
                if memory["checks"].get(name, {}).get("rejected_method")}

    def allowed(lead):
        if lead.get("kind") != "transfer":
            return True
        return all(set(side["lines"]) != rejected.get(side["path"])
                   for side in (lead["source"], lead["target"]))

    def fetch(size):
        return graph.suggestions(db, seed, against, kind, size, overlay,
                                 reviewed=pairs, vault_slot=automatic)

    leads = fetch(limit)
    if not rejected or all(map(allowed, leads)):
        return leads
    # Discovery shows each method once. Refill only when a filtered hit
    # occupied a slot, keeping the optional vault suggestion in budget.
    if len(leads) >= limit:
        leads = fetch(limit + len(rejected))
    kept = [lead for lead in leads if allowed(lead)]
    if automatic and 1 < limit < len(kept) and kept[-1]["target"]["path"].startswith("vault/"):
        return kept[:limit - 1] + kept[-1:]
    return kept[:limit]


def proposed(db, seed, against, overlay, budget, memory, pairs, rows, *, broad=False):
    """For a question, allow leads only from folders that declare that target."""
    automatic = overlay is not None and not against
    covered = {name: set(memory["checks"][name]["tested_method"])
               for pair in pairs for name, _ in pair
               if memory["checks"].get(name, {}).get("tested_method")}
    folders = {row[0] for row in rows}
    if broad and len(folders) > 1 and all(p.is_relative_to(COMPASS) for p in folders):
        seed = COMPASS
    leads = suggestions(db, str(seed), against, "transfer", min(10, budget + 3),
                        overlay, memory, pairs, automatic)
    if automatic and budget == 1:
        leads.sort(key=lambda lead: not lead["target"]["path"].startswith("vault/"))
    for lead in leads:
        source = lead["source"]
        if broad and not any(Path(source["path"]).is_relative_to(p) for p in folders):
            continue
        if set(source["lines"]) == covered.get(source["path"]):
            continue
        yield lead_line(lead)
        budget -= 1
        if not budget:
            break
