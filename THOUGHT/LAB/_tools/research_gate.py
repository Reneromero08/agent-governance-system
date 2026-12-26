"""Read-only Lab research preflight and staged promotion checks. See RESEARCH_GATE.md."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

if __package__:
    from .gate_inputs import blobs, entries
else:
    from gate_inputs import blobs, entries

LAB = Path(__file__).resolve().parents[1]
REGISTRY = "_research/gates"
KEY = r"[a-z][a-z0-9_-]*/[0-9]{3}"
EVENT = re.compile(rf"{REGISTRY}/({KEY})\.(plan|result|stop)\.json")
REVIEW = "ELIGIBLE_FOR_REVIEW"
STOP = "STOP_LOCAL_TUNING"
OPEN = "PLANNED"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def decode(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=unique)


def fields(obj, names):
    require(isinstance(obj, dict) and set(obj) == set(names.split()), f"expected fields {names}")


def label(value):
    require(isinstance(value, str) and value.strip() == value and value
            and value.casefold() not in {"todo", "tbd", "none", "n/a", "unknown", "?"},
            f"missing or placeholder text {value!r}")
    return " ".join(value.casefold().split())


def relative(value):
    label(value)
    require(not PurePosixPath(value).is_absolute() and "\\" not in value
            and not set(value.split("/")) & {"", ".", "..", ".git"}
            and not value.startswith(REGISTRY), f"invalid Lab path {value!r}")
    return value


def number(value, minimum=None):
    require(type(value) in (float, int) and math.isfinite(value)
            and (minimum is None or value >= minimum), f"invalid measurement {value!r}")
    return value


def plan_check(plan, previous, used, mechanisms):
    fields(plan, "scope objective metric direction mechanism baseline baseline_reason "
           "prediction falsifier intervention negative_control min_effect min_signal max_noise "
           "uncertainty_method caps trial_limit holdouts" + (" replaces change" if previous else ""))
    relative(plan["scope"])
    for key in ("objective", "metric", "baseline_reason", "prediction", "falsifier", "uncertainty_method"):
        label(plan[key])
    mechanism = label(plan["mechanism"])
    require(mechanism != label(plan["baseline"]), "need an independent baseline")
    require(label(plan["intervention"]) != label(plan["negative_control"]), "controls coincide")
    require(plan["direction"] in ("min", "max"), "direction must be min or max")
    require(number(plan["min_effect"]) > 0, "require a useful external effect")
    require(number(plan["min_signal"]) > number(plan["max_noise"], 0), "signal must exceed noise")
    require(type(plan["trial_limit"]) is int and plan["trial_limit"] > 0, "missing trial budget")
    caps = plan["caps"]
    require(isinstance(caps, dict) and caps, "missing resource caps")
    for name, cap in caps.items():
        label(name)
        number(cap, 0)
    cases = plan["holdouts"]
    require(isinstance(cases, list) and cases, "missing holdout strata")
    for case in cases:
        key = label(case)
        require(key not in used, f"reused holdout {case}")
        used.add(key)
    if previous:
        old_id, status, old = previous
        require(status != OPEN, "close previous plan first")
        require(plan["replaces"] == old_id and plan["scope"] == old["scope"], "broken successor")
        label(plan["change"])
        if status == STOP:
            require(mechanism not in mechanisms, "stopped mechanism requires a pivot")
            require(label(plan["prediction"]) != label(old["prediction"]), "need a new prediction")
    mechanisms.add(mechanism)


def score(plan, evidence):
    """Compare each paired stratum directly. No pooling or internal score enters the decision."""
    fields(evidence, "plan_sha256 trials rows")
    trials = evidence["trials"]
    require(isinstance(trials, list) and trials and len({label(t) for t in trials}) == len(trials),
            "list unique trial IDs, including failed attempts")
    reasons = ["trial budget"] if len(trials) > plan["trial_limit"] else []
    rows = evidence["rows"]
    require(isinstance(rows, dict) and set(rows) == set(plan["holdouts"]), "holdouts do not match")
    direction = 1 if plan["direction"] == "max" else -1
    for case, row in rows.items():
        fields(row, "candidate baseline signal noise valid uncertainty")
        for arm in ("candidate", "baseline"):
            record = row[arm]
            fields(record, "value costs")
            number(record["value"])
            costs = record["costs"]
            require(isinstance(costs, dict) and costs.keys() == plan["caps"].keys(),
                    f"{case} {arm} cost ledger mismatch")
            for key, cap in plan["caps"].items():
                if number(costs[key], 0) > cap:
                    reasons.append(f"{case} {arm} over {key}")
        require(type(row["valid"]) is bool, f"{case} needs a correctness check")
        if not row["valid"]:
            reasons.append(f"{case} failed correctness")
        if number(row["signal"], 0) < plan["min_signal"]:
            reasons.append(f"{case} weak intervention")
        if number(row["noise"], 0) > plan["max_noise"]:
            reasons.append(f"{case} negative control")
        delta = number(row["candidate"]["value"] - row["baseline"]["value"])
        if direction * delta - number(row["uncertainty"], 0) < plan["min_effect"]:
            reasons.append(f"{case} external effect too small")
    return reasons


def evaluate(records, frozen, read, *, decisions=None):
    """Replay the append-only register from a single view (index or working files)."""
    for name, data in frozen.items():
        require(records.get(name) == data, f"frozen record changed or removed: {name}")
    events = {}
    for name, data in sorted(records.items()):
        match = EVENT.fullmatch(name)
        require(match, f"unexpected research record {name}")
        key, kind = match.groups()
        events.setdefault(key, {})[kind] = decode(data)
    latest, owners, used, mechanisms, retired = {}, {}, {}, {}, set()
    for key, event in events.items():
        lane, sequence = key.split("/")
        previous = latest.get(lane)
        expected = int(previous[0].split("/")[1]) + 1 if previous else 1
        require(int(sequence) == expected, f"{key} expected sequence {expected:03d}")
        reasons = []
        if set(event) == {"stop"}:
            plan = event["stop"]
            fields(plan, "scope mechanism prediction reason evidence holdouts")
            require(not previous, "standalone stop is only for a historical lane")
            relative(plan["scope"])
            for field in ("prediction", "reason", "evidence"):
                label(plan[field])
            require(isinstance(plan["holdouts"], list) and plan["holdouts"], "list spent holdouts")
            used[lane] = {label(case) for case in plan["holdouts"]}
            mechanisms[lane] = {label(plan["mechanism"])}
            reasons.append(plan["reason"])
            status = STOP
        else:
            require(set(event) in ({"plan"}, {"plan", "result"}, {"plan", "stop"}),
                    f"{key} requires a plan and at most one closeout")
            plan = event["plan"]
            plan_check(plan, previous, used.setdefault(lane, set()), mechanisms.setdefault(lane, set()))
            status = OPEN
            if "stop" in event:
                fields(event["stop"], "reason evidence")
                label(event["stop"]["evidence"])
                label(event["stop"]["reason"])
                reasons.append(event["stop"]["reason"])
                status = STOP
            elif "result" in event:
                filename = f"{REGISTRY}/{key}.plan.json"
                require(filename in frozen, f"{key} commit the plan before collecting results")
                result = event["result"]
                fields(result, "evidence sha256 replay limits")
                label(result["replay"])
                label(result["limits"])
                path = relative(result["evidence"])
                require(path.startswith(plan["scope"] + "/"), f"{key} evidence outside scope")
                raw = read(path)
                require(digest(raw) == result["sha256"], f"{key} evidence digest mismatch")
                rows = decode(raw)
                require(isinstance(rows, dict) and rows.get("plan_sha256") == digest(frozen[filename]),
                        f"{key} wrong plan digest")
                reasons = score(plan, rows)
                status = STOP if reasons else REVIEW
        scope = plan["scope"]
        for other, owner in owners.items():
            if owner != lane:
                require(not (scope + "/").startswith(other + "/")
                        and not (other + "/").startswith(scope + "/"),
                        f"{scope} overlaps {owner} at {other}")
        owners[scope] = lane
        mechanism = label(plan["mechanism"])
        if status == STOP:
            retired.add((lane, mechanism))
        latest[lane] = (key, status, plan)
        if decisions is None:
            print(key, status, scope, *reasons[:4], sep=" | ")
        else:
            decisions.append(dict(name=key, status=status, scope=scope, reasons=reasons,
                                  previous=previous[0] if previous else None))
    for key, status, plan in latest.values():
        lane = key.partition("/")[0]
        for origin, mechanism in retired:
            if status != STOP and label(plan["mechanism"]) == mechanism:
                require(lane != origin and used[lane].isdisjoint(used[origin]),
                        f"{key} repeats stopped mechanism and cases from {origin}")
    return latest


def git(*args):
    return subprocess.check_output(["git", "--literal-pathspecs", *args], cwd=LAB)


def local_blob(name):
    path = LAB / name
    require(path.resolve() == path and path.is_file(), f"missing or nonregular file {name}")
    return path.read_bytes()


def evidence_paths(records):
    """Select only scoped result inputs. The evaluator still checks each binding."""
    names = set()
    for name, data in records.items():
        match = EVENT.fullmatch(name)
        if not match or match[2] != "result":
            continue
        plan = records.get(f"{REGISTRY}/{match[1]}.plan.json")
        require(plan is not None, f"{name} missing plan")
        result, spec = decode(data), decode(plan)
        require(isinstance(result, dict) and isinstance(spec, dict), f"bad result or plan: {name}")
        path = relative(result.get("evidence"))
        require(path.startswith(relative(spec.get("scope")) + "/"), f"{name} evidence outside scope")
        names.add(path)
    return names


def index_listing():
    return git("ls-files", "--stage", "-z", "--", REGISTRY)


def evidence_listing(names):
    if not names:
        return b""
    # Bound argv for large registries. In both cases only exact paths are accepted.
    paths = sorted(names) if sum(len(n.encode()) + 1 for n in names) < 64000 else ["."]
    return git("ls-files", "--stage", "-z", "--", *paths)


def audit(staged):
    head = git("rev-parse", "--verify", "HEAD").strip()
    old = entries(git("ls-tree", "-r", "-z", head.decode(), "--", REGISTRY), staged=False)
    listing = index_listing() if staged else b""
    current = entries(listing, staged=True)
    pool = blobs(LAB, old, current)
    frozen = {name: pool[oid] for name, oid in old.items()}
    if staged:
        records = {name: pool[oid] for name, oid in current.items()}
        names = evidence_paths(records)
        raw = evidence_listing(names)
        index = entries(raw, staged=True, names=names)
        data = blobs(LAB, index)
        latest = evaluate(records, frozen, lambda path: data[index[path]])
        staged_claims(latest)
        require(listing == index_listing() and raw == evidence_listing(names),
                "research index changed during verification, retry")
    else:
        root = LAB / REGISTRY
        require(root.resolve() == root and (not root.exists() or root.is_dir()), "bad registry path")
        names = [p.relative_to(LAB).as_posix() for p in root.rglob("*") if p.is_symlink() or not p.is_dir()]
        latest = evaluate({name: local_blob(name) for name in names}, frozen, local_blob)
    require(head == git("rev-parse", "--verify", "HEAD").strip(), "HEAD changed during verification, retry")
    return latest, frozen


def before(key, latest, frozen):
    record = latest.get(key.partition("/")[0])
    require(record and record[:2] == (key, OPEN), f"{key} is not an open plan")
    require(f"{REGISTRY}/{key}.plan.json" in frozen, "freeze the plan in Git before tuning")
    print("Use the remaining budget only. Record every attempt, including failures.")


# These cues prompt classification. Only a bound result can support promotion.
PROMOTE = re.compile(
    r"\b(?:promote[_ -]candidate|external[_-]advantage|continue[_ -]tuning|"
    r"ready[_ -]for[_ -]promotion|progress[_-]claim)\b(?![\"']?\s*[:=]\s*false\b)"
    r"|\b(?:beat[s]?|outperform[s]?|faster than|better than)\s+(?:the\s+)?"
    r"(?:external\s+|direct\s+|simple\s+)?(?:baseline|control|reference)\b", re.I)
COMPARISON = re.compile(
    r"\b(?:speed[-_ ]?up|outperforms?|faster than|beats? (?:the )?(?:baseline|control)|"
    r"(?:improv(?:ed|es|ement)|reduc(?:ed|es|tion)|gain|saved|faster|better|lower|higher)"
    r".{0,60}?\d+(?:\.\d+)?\s*(?:[x×%]|fold)|"
    r"\d+(?:\.\d+)?\s*(?:[x×%]|fold)[ -]+(?:faster|better|fewer|less|lower|higher|gain|improvement))",
    re.I)
HEADER = re.compile(r"(?im)^[ \t]*(?:(?:#|//|--)[ \t]+)?Research-Gate:[ \t]*(.*)$")
JSON_GATE = re.compile(r'"research_gate"\s*:')


def declaration(text):
    bindings = [s.strip() for s in HEADER.findall(text)]
    if text.lstrip().startswith("{") and JSON_GATE.search(text):
        obj = decode(text.encode())
        require(isinstance(obj, dict) and isinstance(obj.get("research_gate"), str),
                "use one top-level research_gate string")
        bindings.append(obj["research_gate"])
    require(len(bindings) <= 1, "ambiguous research declarations")
    return bindings[0] if bindings else None


def check_claim(path, text, old, latest, *, prose=True):
    binding = declaration(text)
    if binding is None and declaration(old) is not None:
        raise ValueError("removed research declaration")
    if not prose and binding is None:
        return
    changes = Counter(text.splitlines()) - Counter(old.splitlines())
    added = "\n".join(changes)
    content = text if binding is not None else added
    promote = any(not re.search(r"\b(?:not|never|cannot|failed to|didn't)\s+$",
                                content[max(0, item.start()-12):item.start()], re.I)
                  for item in PROMOTE.finditer(content))
    if binding is None:
        if promote or COMPARISON.search(added):
            raise ValueError("classify this comparison with Research-Gate (see _tools/RESEARCH_GATE.md)")
        return
    if binding.startswith("diagnostic "):
        reason = label(binding.removeprefix("diagnostic "))
        require(len(reason.split()) >= 3, "describe the limit of the diagnostic")
        require(not promote, "a diagnostic cannot request promotion")
        return
    require(re.fullmatch(KEY, binding), f"invalid research declaration {binding!r}")
    record = latest.get(binding.partition("/")[0])
    require(record and record[:2] == (binding, REVIEW), f"{binding} has no current eligible result")
    scope = record[2]["scope"] + "/"
    if path.startswith("_refactor/handoffs/") or path == "HORMIGUA_MESSAGE_BOARD.md":
        require(f"{REGISTRY}/{binding}.result.json" in text, "link the exact result on the board")
    else:
        require(path.startswith(scope), f"report outside {scope}")


def staged_claims(latest):
    raw = git("diff", "--cached", "--relative", "--raw", "--no-abbrev", "--no-renames",
              "--diff-filter=ACMT", "-z", "--", ".")
    parts = iter(raw.split(b"\0")[:-1])
    for row in parts:
        _, mode, old, new, _ = row.split()
        path = next(parts).decode(errors="surrogateescape")
        if mode not in (b"100644", b"100755") or path.startswith(REGISTRY + "/"):
            continue
        # Read objects, never execute staged files or use unstaged edits to satisfy a claim.
        prose = PurePosixPath(path).suffix.lower() not in {
            ".py", ".sh", ".c", ".cpp", ".h", ".rs", ".js", ".ts", ".lean", ".java"
        }
        data = git("cat-file", "blob", new.decode())
        if b"\0" in data:
            continue
        previous = git("cat-file", "blob", old.decode()) if old.strip(b"0") else b""
        try:
            check_claim(path, data.decode(errors="replace"), previous.decode(errors="replace"),
                        latest, prose=prose)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--status", action="store_true", help="audit local records, including drafts")
    mode.add_argument("--before", metavar="LANE/NNN", help="require an open, committed plan")
    mode.add_argument("--staged", action="store_true", help="check only the candidate index and HEAD")
    args = parser.parse_args(argv)
    try:
        latest, frozen = audit(args.staged)
        if args.before is not None:
            before(args.before, latest, frozen)
        if not latest:
            print("[research_gate] no registered plans or stops in this view")
    except (ValueError, OSError, OverflowError, RecursionError, subprocess.CalledProcessError) as exc:
        print(f"[research_gate] FAIL {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
