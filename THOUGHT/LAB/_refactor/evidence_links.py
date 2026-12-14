"""Verified research inputs and reviewed study transfers. Never import a producer."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
from functools import lru_cache

LAB = Path("THOUGHT/LAB")
COMPASS = LAB / "CAT_CAS/active/birth_of_a_compass"
REGISTRY = LAB / "_refactor/research_transfers.json"
MAX_BYTES = 16 * 1024 * 1024
SHA = re.compile("[0-9a-f]{64}")
TRANSFER_KINDS = {"research_transfer", "transfer_evidence", "transfer_input"}
SCHEMA = """
CREATE TABLE holo_pins(src TEXT, dst TEXT, field TEXT, sha TEXT,
                        PRIMARY KEY(src, dst, field)) WITHOUT ROWID;
CREATE TABLE holo_history(src TEXT, dst TEXT, revision TEXT, sha TEXT,
                           PRIMARY KEY(src, dst)) WITHOUT ROWID;
"""


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def coordinates(data):
    obj = json.loads(data, object_pairs_hook=unique)
    if (not isinstance(obj, dict) or obj.get("schema_family") != "CAT_CAS_HOLO_GEOMETRY"
            or obj.get("schema_version") != "1.4.0"):
        raise ValueError("unsupported Compass record")
    # Same outer seal as CAT_CAS/_lib/holo_schema.py. Never interpret a state digest as a path.
    expected = obj.pop("object_digest", None)
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("object digest mismatch")
    return obj["geometry"]["coordinates"]


def record(graph, src, data):
    """Only allow canonical paths relative to the producer, including sibling inputs."""
    try:
        body = coordinates(data)
        if not isinstance(body, dict):
            return
        for field in ("sources", "runtime"):
            group = body.get(field, {})
            if not isinstance(group, dict):
                graph.gap(src, 0, "invalid holo input", field)
                continue
            for name, sha in group.items():
                path = Path(name)
                base = src.parent
                parts = list(path.parts)
                while parts and parts[0] == ".." and base != LAB:
                    parts.pop(0)
                    base = base.parent
                dst = base.joinpath(*parts)
                if (not parts or path.is_absolute() or str(path) != name or ".." in parts
                        or "\x00" in name or "\\" in name or dst == src or not isinstance(sha, str)
                        or not SHA.fullmatch(sha)):
                    graph.gap(src, 0, "invalid holo input", field + "/" + name[:200])
                    continue
                graph.db.execute("INSERT INTO holo_pins VALUES(?,?,?,?)", (str(src), str(dst), field, sha))
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        graph.gap(src, 0, "invalid holo record", str(exc)[:120])


def registry(db, root):
    row = db.execute("SELECT sha FROM files WHERE path=? AND tracked=1", (str(REGISTRY),)).fetchone()
    if not row:
        return {}
    path = root / REGISTRY
    if path.resolve() != path or not path.is_file():
        return {}
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row[0]:
        return {}
    obj = json.loads(data, object_pairs_hook=unique)
    if not isinstance(obj, dict) or not all(isinstance(obj.get(k, []), list) for k in ("transfers", "history")):
        raise ValueError("invalid research transfer registry")
    seen = set()
    for card in obj.get("transfers", []):
        if (not isinstance(card, dict) or not isinstance(card.get("pins"), dict)
                or not all(isinstance(card.get(k), str) and card[k]
                           for k in ("id", "method", "finding", "limit", "topics"))
                or not re.fullmatch("[a-z0-9-]+", card["id"]) or card["id"] in seen
                or not {"report", "study"} <= card["pins"].keys()
                or not card.get("bindings") or not card.get("evidence")):
            raise ValueError("invalid transfer entry")
        seen.add(card["id"])
        paths(card)
    return obj


def paths(card):
    result = {}
    for key, pin in card["pins"].items():
        if (not isinstance(pin, dict) or not isinstance(pin.get("path"), str)
                or not isinstance(pin.get("sha256"), str) or not SHA.fullmatch(pin["sha256"])):
            raise ValueError("invalid transfer pin")
        path = LAB / pin["path"]
        if (not path.is_relative_to(LAB) or ".." in path.parts or "\x00" in pin["path"]
                or str(path.relative_to(LAB)) != pin["path"]):
            raise ValueError("invalid transfer input")
        result[key] = path
    return result


def current(card, valid):
    return all(valid(path, card["pins"][key]["sha256"]) for key, path in paths(card).items())


def bindings(card, root):
    """Check reviewed field-to-file mappings against the actual receipts and constants."""
    files = paths(card)
    maps = {}
    for role, field, target in card["bindings"]:
        src = files[role]
        if role not in maps:
            path = root / src
            if path.resolve() != path or not path.is_file() or path.stat().st_size > MAX_BYTES:
                raise ValueError("unsafe transfer input")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != card["pins"][role]["sha256"]:
                raise ValueError("changed transfer input")
            if src.suffix == ".py":
                maps[role] = unique([(n.targets[0].id, n.value.value) for n in ast.parse(data).body
                                     if isinstance(n, ast.Assign) and len(n.targets) == 1
                                     and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Constant)])
            elif src.suffix == ".holo":
                maps[role] = coordinates(data)
            else:
                maps[role] = json.loads(data, object_pairs_hook=unique)
        if maps[role][field] != card["pins"][target]["sha256"]:
            raise ValueError("incorrect transfer binding")
        yield src, files[target], field


@lru_cache(maxsize=32)
def historical(git, revision, dst, sha):
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", revision):
        return False
    try:
        name = f"{revision}:{dst}"
        if int(git("cat-file", "-s", name)) > MAX_BYTES:
            return False
        blob = git("cat-file", "blob", name)
    except (ValueError, OSError, subprocess.CalledProcessError):
        return False
    return hashlib.sha256(blob).hexdigest() == sha


def link(graph, root, git):
    db = graph.db
    db.execute("DELETE FROM holo_history")
    errors = (ValueError, KeyError, TypeError, AttributeError, SyntaxError, OSError, RecursionError)
    history = {}
    try:
        records = registry(db, root)
        for item in records.get("history", []):
            history[str(LAB / item["record"]), str(LAB / item["path"]), item["sha256"],
                    item["record_sha256"]] = item["revision"]
    except errors as exc:
        records = {}
        history.clear()
        graph.gap(REGISTRY, 0, "invalid research registry", str(exc)[:120])
    for src, dst, field, expected, actual, record_sha in db.execute("""
        SELECT h.src,h.dst,h.field,h.sha,d.sha,s.sha FROM holo_pins h
        JOIN files s ON s.path=h.src LEFT JOIN files d ON d.path=h.dst"""):
        if actual == expected:
            graph.add(src, dst, "holo_input", "sha256", detail=field)
            continue
        revision = history.get((src, dst, expected, record_sha))
        if isinstance(revision, str) and historical(git, revision, dst, expected):
            db.execute("INSERT OR IGNORE INTO holo_history VALUES(?,?,?,?)", (src, dst, revision, expected))
        else:
            graph.gap(src, 0, "holo pin drift", dst)

    def valid(path, sha):
        return db.execute("SELECT 1 FROM files WHERE path=? AND sha=? AND tracked=1", (str(path), sha)).fetchone()

    for card in records.get("transfers", []):
        try:
            if not current(card, valid):
                raise ValueError("transfer pins changed")
            files = paths(card)
            name = card["id"]
            edges = list(bindings(card, root))
            report = files["report"]
            evidence = [files[k] for k in card["evidence"]]
            graph.add(report, files["study"], "research_transfer", "sha256", detail=name)
            for dst in evidence:
                graph.add(report, dst, "transfer_evidence", "sha256", detail=name)
            for src, dst, field in edges:
                graph.add(src, dst, "transfer_input", "sha256", detail=f"{name}/{field}")
        except errors as exc:
            graph.gap(REGISTRY, 0, "unverified transfer", str(exc)[:120])
