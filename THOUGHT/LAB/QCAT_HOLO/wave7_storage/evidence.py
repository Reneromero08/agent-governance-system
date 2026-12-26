"""Pinned source adapter, one-hop calibration and evidence contracts."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import re
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REV = "afdc756922947e7282056ce2171660361d979165"
REPORTS = "CAT_CAS/active/birth_of_a_compass/knowability_reports/"
PINS = "532e3be24c886b4c6ed53c376727643562e579defab6c653fe4e862206ca4816"
NAMED = re.compile(r"[A-Z0-9_]+-\d{14}")
LINK = re.compile(rb"([A-Z0-9_]+-\d{14})@([a-f0-9]{64})\b")


def check(test, problem):
    if not test:
        raise ValueError(problem)


def digest(data):
    return sha256(data).hexdigest()


def wire(item):
    return json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def reference(card):
    return digest(card.removesuffix(b"\n"))


def links(card):
    return {(target.decode(), key.decode()) for line in card.splitlines()
            if line.startswith(b"**Depends on** ") for target, key in LINK.findall(line)}


def handoffs():
    """Only historical card blobs, never local drafts or the generated feed."""
    folder = "_refactor/handoffs"
    tree = subprocess.check_output(["git", "ls-tree", "-r", REV, "--", folder], cwd=ROOT)
    chosen = {}
    for row in tree.splitlines():
        meta, name = row.split(b"\t", 1)
        key = Path(name.decode()).stem
        if (name.endswith(b".md") and NAMED.fullmatch(key) and key[-14:] < "20261226065000"):
            chosen[key] = meta.split()[2]
    buf = subprocess.check_output(["git", "cat-file", "--batch"], cwd=ROOT,
                                  input=b"".join(k+b"\n" for k in chosen.values()))
    cards, i = {}, 0
    for k, oid in chosen.items():
        j = buf.index(b"\n", i)
        found, typ, size = buf[i:j].split()
        check(found == oid and typ == b"blob", "unexpected git object")
        i = j + 1 + int(size)
        cards[k] = buf[j+1:i]
        i += 1
    check(i == len(buf), "incomplete card frame")
    edges = {(k, p) for k, data in cards.items() for p, d in links(data)
             if p in cards and p != k and reference(cards[p]) == d}
    edges = sorted(edges, key=lambda e: (e[0][-14:], *e), reverse=True)[:150]
    check(len(edges) == 150, "missing interactions")
    records = {k: cards[k] for k in sorted(set().union(*edges))}
    return records, edges, dict(revision=REV, input_bytes=len(tree)+len(buf), inspected=len(cards))


def reopen():
    from _tools import holo_history as hist
    source = REPORTS + "reopen.holo"
    pin = hist.registry()[source]
    buf = (ROOT / (REPORTS + "reopen_records.json")).read_bytes()
    check(digest(buf) == PINS, "receipt drift")
    receipt = json.loads(buf)
    check(receipt["archive"] == pin["sha256"], "unbound receipt")
    records, edges = {}, []
    with hist.reader(hist.holo_native.registry()["readers"]) as native:
        with hist.snapshot(ROOT, source, pin["sha256"], native,
                           expected_root=pin["roots"]["219"]) as (disk, info):
            for row in receipt["rows"]:
                def fetch(step):
                    frame = step["frame"]
                    k = f"edit{row['seed']}_{frame['code']}"
                    data = disk.get_slot("recoup", k)
                    check(len(data) == 256*frame["frames"] and digest(data) == frame["wire"],
                          "unverified wire")
                    tape = np.random.default_rng([4701, len(data)]).integers(0, 256, len(data), dtype="u1")
                    loan = frame["loan"]
                    check(digest(tape.tobytes()) == loan["pre_hash"] == loan["post_hash"], "loan receipt")
                    check(k not in records, "duplicate edit")
                    records[k] = data
                    return k
                original = fetch(row["initial"])
                for steps in row["logs"].values():
                    edges.extend((original, fetch(step)) for step in steps)
    check(len(records)-len(edges) == 8, "sender count")
    return records, edges, dict(receipt=PINS, archive=pin["sha256"], root=info["commit_id"],
                                input_bytes=info["bytes"] + len(buf), audited_generation=info["generation"])


def draw(name, edges, nonce):
    """Called only after the last file is sealed. No choice of noise or loss masks."""
    if name == "reopen":
        pool = {(a, b, c) for a, b in edges for d, c in edges if a == d and b < c}
    else:
        pool = {(a, b, c) for a, b in edges for d, c in edges if b == d and a != c}
    check(len(pool) >= 96, "challenge too small")
    return sorted(pool, key=lambda t: digest(wire([nonce, name, t])))[:96], len(pool)


def observer():
    from QCAT_HOLO.p0.observer import compile_menu
    work = Counter()
    # Three independently required pieces of evidence. Missing any one makes
    # a complete answer impossible in some compatible world.
    c = compile_menu({i: (int(i == 7), 0, 0) for i in range(8)}, 1, 1, work)
    check(c.complete and c.mask == 7, "observer failed witness test")
    return {k for k, v in c.verdicts.items() if v == (1,)}, dict(work)


def decode_edit(k, raw):
    seed, code = map(int, k[4:].split("_"))
    basis = np.linalg.qr(np.random.default_rng(seed+10*code+1).normal(size=(32, 32)))[0]
    values = np.frombuffer(raw, "<f8").reshape(-1, 32) @ basis.T
    rounded = np.rint(values)
    gap = float(np.max(abs(values-rounded)))
    # Operational residual check with a rounding guard, not an interval proof of QR.
    guard = 128*np.finfo(float).eps*float(np.max(np.abs(values))) + 1e-8
    check(gap + guard <= .01 and rounded.min() >= 0 and rounded.max() < 2**32, "edit outside tolerance")
    return rounded.astype("<u4").ravel().view("<i2"), gap + guard


def answer(name, records, questions, allowed):
    """Deduplicate evidence within one mounted batch, never between masks."""
    used, values, decisions, guarded = {}, {}, [], 0.
    for q in questions:
        mask = sum(1 << i for i, k in enumerate(q) if k in records)
        if mask not in allowed:
            decisions.append(None)
            continue
        for k in q:
            if k not in used:
                used[k] = records[k]
                if name == "reopen":
                    values[k], g = decode_edit(k, records[k])
                    guarded = max(guarded, g)
                else:
                    values[k] = (records[k].splitlines()[0].decode(), links(records[k]), reference(records[k]))
        if name == "reopen":
            decisions.append([int(np.count_nonzero(values[i] != values[j])) for i, j in combinations(q, 2)])
        else:
            check(all((b, values[b][2]) in values[a][1] for a, b in zip(q, q[1:])), "unbound card")
            decisions.append([values[k][0] for k in q])
    return decisions, used, guarded
