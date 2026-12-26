"""Account for sealed state, internal identifiers and saved trial bindings separately."""
from collections import Counter
from hashlib import sha256
from pathlib import PurePosixPath
import re
import struct

from _lib.evidence.compass import ident
from _lib.experiments import decode
from _refactor.evidence_links import coordinates
from _tools import compass_inventory as compass
from _tools.lab_drift import PREFIX, blobs

BASE = compass.ROOT[len(PREFIX):]
BANK = "self_expanding_compass/"
LEARNED = "learned_coordinates/"
DECISIONS = {
    "adapted.holo": ("frame_decisions.json", "verification.installed"),
    "mixed.holo": ("mixed_decisions.json", "verification.installed"),
    "after_first.holo": ("decisions.json", "modes.learned.verification.installed"),
    "retained.holo": ("decisions.json", "modes.learned.verification.installed"),
    "sessions/continuation.holo": ("sessions/continuation.json", "proofs.installed"),
    "sessions/relay.holo": ("sessions/relay.json", "proofs.installed"),
}


def state(name, raw):
    data = coordinates(raw)  # verifies the original envelope seal
    evolution = decode(raw)["evolution"]
    post = evolution["path_history"][-1]["post_digest"]
    if name == "studies/memory/autonomous_trust/trust.holo":
        # memory_trust.checksum hashes the 21 probabilities as little-endian doubles.
        digest = sha256(struct.pack("<21d", *data)).hexdigest()
    else:
        digest = ident(data)
    if post != digest:
        raise ValueError("Final coordinate digest differs")
    return data, evolution["operator_id"], post


def trials(data, bindings):
    count = 0
    for row in data:
        episode = row["observations"]
        for i, trial in enumerate(episode["trials"]):
            key = trial["proof"]
            if key is None:
                continue
            item = bindings[key]
            prefix = dict(survey=episode["survey"], trials=episode["trials"][:i])
            if ident(item) != key or item["prefix"] != ident(prefix):
                raise ValueError("Trial binding or input order changed")
            count += 1
    return count


def companion(name):
    if name in DECISIONS:
        return DECISIONS[name]
    if not name.startswith(LEARNED):
        raise ValueError("No reviewed receipt route")
    source = PurePosixPath(name)
    prefix = {"switched.holo": "switch_", "follow_carry.holo": "follow_"}.get(source.name, "")
    return str(source.with_name(prefix + "certificates.json")), None


def bank(data, digest, receipt, route, fields):
    if not all(re.fullmatch(r"/geometry/coordinates/\d+/observations/trials/\d+/proof", k)
               for k, _ in fields):
        raise ValueError("Unknown trial field")
    if route:
        bindings = receipt
        for key in route.split("."):
            bindings = bindings[key]
    else:
        # trial.py saves whole-arm digests for every arm, full bindings only for learned.
        arm, = [k for k, h in receipt["histories"][-1].items() if h == digest]
        if arm != "learned":
            if arm not in {"other", "sham", "algebra", "old", "once", "random"}:
                raise ValueError("Unreviewed control")
            return dict(kind="control digest only", arm=arm, bindings=0, control_fields=len(fields))
        bindings = receipt["proof"]["learned"]
    count = trials(data, bindings)
    if count != len(fields):
        raise ValueError("Trial field count differs")
    return dict(kind="trial bindings", bindings=count)


def recourse(data, fields):
    from FORMALGEN.formalgen.lean_certifier import extract_locked_skeleton

    cert = data["certificate"]
    source = cert["source"]
    if (sha256(source.encode()).hexdigest() != cert["proof"]
            or extract_locked_skeleton(source)[1] != cert["lock"]):
        raise ValueError("Embedded source or lock differs")
    steps = sum(bool(re.fullmatch(r"/geometry/coordinates/runs/[^/]+/rows/[^/]+/\d+/steps/\d+/4", key))
                for key, _ in fields)
    if steps + 2 != len(fields):
        raise ValueError("Unrecognized recourse digest")
    # recourse.py hashes the live ID array. No array regeneration or Lean invocation.
    return dict(kind="embedded source and lock", state_fields=steps, bindings=0)


def origins(db, head, files, issues):
    unmatched = [r for r in compass.lineage(db, files, issues) if not r["target"]]
    names = {r["path"] for r in unmatched}
    targets = {}
    for r in unmatched:
        name = r["path"].removeprefix(BASE + BANK)
        if r["unresolved_fields"] and (name in DECISIONS or name.startswith(LEARNED)):
            target, route = companion(name)
            targets[r["path"]] = BASE + BANK + target, route
    receipts = dict(blobs(head, {t for t, _ in targets.values()}, issues, files))
    peers = {}
    for src, dst in db.execute("""
        SELECT e.src,e.dst FROM edges e JOIN files f ON f.path=e.src
        WHERE f.tracked=1 AND e.basis='sha256' AND instr(e.dst,?)=1 AND e.src!=e.dst
    """, (compass.ROOT,)):
        key = dst[len(PREFIX):]
        if key in names:
            peers.setdefault(key, set()).add(src)
    for path, raw in blobs(head, names, issues, files):
        row = dict(path=path, line=1, target="", sha256=files[path], consumers=sorted(peers.get(path, ())))
        try:
            name = path.removeprefix(BASE)
            data, operator, post = state(name, raw)
            fields = list(compass._digest_fields(data))
            row.update(operator=operator, final_state=post, fields=len(fields))
            if not fields:
                row.update(kind="sealed coordinates only")
            elif name == "knowability_reports/recourse_discovery.holo":
                row.update(recourse(data, fields))
            else:
                target, route = targets[path]
                report = bank(data, files[path], decode(receipts[target]), route, fields)
                row.update(report, target=target, receipt_sha256=files[target])
        except (KeyError, ValueError, TypeError, IndexError, AttributeError, struct.error, RecursionError) as exc:
            issues.append(path)
            row.update(kind="inspect", error=str(exc))
        yield row


def display(report, limit):
    rows = report["inventory"]
    yield (f"Compass origins at {report['head'][:9]} | {len(rows)} without unique file matches | "
           f"{sum(r.get('bindings', 0) for r in rows)} trial bindings | {len(report['skipped'])} unchecked")
    yield " | ".join(f"{k} {n}" for k, n in Counter(r["kind"] for r in rows).most_common())
    for row in sorted(rows, key=lambda r: (r["kind"] != "inspect", -len(r["consumers"])))[:limit]:
        yield f"{row['path']} ({row['kind']}) {row['target'] or row.get('error', '')}"
    yield "Recorded state only. No input pin, producer or fresh proof inferred."
