"""Encode the recorded data individually, without copying any answers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: bind proof inputs to the fixed evaluation rows
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite translation audit
"""
from itertools import combinations, permutations, product
import json
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
MAPS = [tuple(i*s for i, s in zip(p, signs))
        for p in permutations(range(1, 5)) for signs in product((1, -1), repeat=4)]
STATES = list(product((1, -1), repeat=4))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows():
    data = [json.loads(line) for line in (EXP / "records.jsonl").read_text().splitlines()]
    require([r["index"] for r in data] == list(range(256)), "Wrong test set or order")
    return data


def wire_text(v):
    return "(" + ("neg " if v < 0 else "pos ") + "bcde"[abs(v)-1] + ")"


def literal(m):
    return "row " + " ".join(map(wire_text, MAPS[m]))


def check_case(row, source):
    require(row["index"] == 47 and row["learned_choices"]["2"][2] == [2],
            "Expected unique choice of probes 1 and 4 on B/E")
    for name, keys in (("left", "routes"), ("right", "measured")):
        body = source.split("def " + name + " : Button -> Route\n", 1)[1].split("\n\n")[0]
        require([s.split("=> ")[1] for s in body.splitlines()] ==
                [literal(i) for i in row[keys]], "Mismatched " + name)
    state = " ".join("true" if s == 1 else "false" for s in STATES[row["state"]])
    require("def x : State := row " + state + "\n" in source, "Wrong input")
    for i in [49, 62, 48, 50, 324]:
        require(f"def m{i} : Route := {literal(i)}\n" in source, f"Wrong map {i}")


def route(idx):
    require(type(idx) is int and 0 <= idx < 384, "Bad route ID")
    return sum((abs(k)-1 + 4*(k < 0)) << (3*i) for i, k in enumerate(MAPS[idx]))


def state(idx):
    require(type(idx) is int and 0 <= idx < 16, "Bad input")
    return sum((v < 0) << i for i, v in enumerate(STATES[idx]))


def encode_choices(groups, width):
    require(len(groups) == 6, "Need six question choices")
    result = 0
    for i, choices in enumerate(groups):
        require(choices and len(set(choices)) == len(choices), "Empty or duplicate tie")
        for k in choices:
            require(type(k) is int and 0 <= k < width, "Invalid choice")
            result |= 1 << (i*width + k)
    return result


def encode_menu(row):
    require(len(row["routes"]) == len(row["measured"]) == 4, "Bad panel length")
    fields = [route(i) for i in row["routes"] + row["measured"]]
    fields.append(state(row["state"]))
    for horizon, width in (("1", 4), ("2", 6)):
        fields.append(encode_choices(row["learned_choices"][horizon], width))
    return "menu " + " ".join(map(str, fields))


def tree(parts):
    if len(parts) == 1:
        return parts[0]
    n = len(parts)//2
    return "(" + tree(parts[:n]) + " +\n  " + tree(parts[n:]) + ")"


def encode_sweep(data):
    return tree(list(map(encode_menu, data)))


def training_panels():
    """Recreate the training inputs and actual calibration replies only."""
    sys.path.insert(0, str(EXP))
    from compass_world import Audit, draw, input_reading, panel
    audit = Audit()
    seen = set()
    rng = Random(31001)
    panels = []
    for _ in range(256):
        w = draw(rng, seen)
        x = input_reading(audit, w)
        replies = panel(audit, w)
        fields = [route(j) for j in w.routes + replies] + [state(x)]
        panels.append("train " + " ".join(map(str, fields)))
    require(audit.calls == 69632 and audit.pre.digest() == audit.post.digest(),
            "Bad training calibration replay")
    return tree(panels)


def score_table(report):
    arms = [row for row in report["source_counts"] if len(row) == 6]
    require(len({tuple(entry[:4]) for entry in arms}) == 37 == len(arms),
            "Expected 37 distinct question-aware profiles")
    text = ["def score : Nat -> Nat -> Nat -> Nat -> Prod Nat (Prod Nat Nat)"]
    for key, (t, size, u, s, hits, total) in enumerate(arms, 1):
        text.append(f"  | {t}, {size}, {u}, {s} => ({key}, {hits}+1, {total}+2)")
    text.append("  | _, _, _, _ => (0, 1, 2)")
    counts = sum((hits + 65536*total) << (32*k)
                 for k, (*_, hits, total) in enumerate(arms, 1))
    text.append(f"def expectedCounts : Nat := 0x{counts:x}")
    return "\n".join(text)


def access_panels():
    """Only the four routes, private frame, state and reference are stored."""
    data = [json.loads(line) for line in (EXP / "access_records.jsonl").read_text().splitlines()]
    require(len(data) == 512, "Expected two test splits")
    for split, name in enumerate(("two_plus_two", "one_plus_three")):
        parts = []
        for group, routes, x, ref, secret, _ in data[256*split:256*(split+1)]:
            require(name == group and 0 <= secret < 384 and len(routes) == 4, "Bad access input")
            require(ref != x and ref != 15-x, "Leaked query state")
            fields = [route(i) for i in routes] + [state(x), state(ref), secret]
            parts.append("access " + " ".join(map(str, fields)))
        yield tree(parts)


def translated_panels(data):
    """Transport the original tie sets. No scoring or prediction in Python."""
    sys.path.insert(0, str(EXP))
    from compass_world import Audit, Case, input_reading, panel, recode
    audit = Audit()
    rng = Random(31004)
    entries = []
    for original in data:
        case = Case(tuple(original["routes"]), original["secret_for_verification"],
                    original["state"])
        order = rng.sample(range(4), 4)
        other, new_questions = recode(case, rng.randrange(384), rng.randrange(384), order)
        x = input_reading(audit, other)
        readings = panel(audit, other)
        translated = {}
        for h in (1, 2):
            arms = list(combinations(range(4), h))
            new_arms = [arms.index(tuple(sorted(order.index(i) for i in arm))) for arm in arms]
            ties = [[] for _ in range(6)]
            for dest, old in zip(new_questions, original["learned_choices"][str(h)], strict=True):
                ties[dest] = [new_arms[j] for j in old]
            translated[str(h)] = ties
        entries.append(encode_menu(dict(routes=other.routes, measured=readings,
                                        state=x, learned_choices=translated)))
    require(audit.calls == 69632 and audit.pre.digest() == audit.post.digest(),
            "Bad transfer calibration replay")
    return tree(entries)


def extra_data(data):
    a, b = access_panels()
    return ("def training : Nat :=\n  " + training_panels() +
            "\n\ndef transferred : Nat :=\n  " + translated_panels(data) +
            "\n\ndef blocks : Nat :=\n  " + a + "\n\ndef shifted : Nat :=\n  " + b)


def check_encoding(data, report, lean):
    menus = lean.split("-- BEGIN_MENUS\n", 1)[1].split("\n-- END_MENUS", 1)[0]
    require(menus == "def logged : Nat :=\n  " + encode_sweep(data),
            "Lean inputs differ from fixed test records")
    table = lean.split("-- BEGIN_TABLE\n", 1)[1].split("\n-- END_TABLE", 1)[0]
    require(table == score_table(report), "Lean scores differ from the frozen table")
    extra = lean.split("-- BEGIN_PANELS\n", 1)[1].split("\n-- END_PANELS", 1)[0]
    require(extra == extra_data(data), "Training, transfer or access panels differ")
    access = json.loads((EXP / "access_results.json").read_bytes())
    for links, hits, total in access["training_counts"]:
        key = "_" if links == 4 else str(links)
        require(f"  | {key} => ({hits+1}, {total+2})\n" in lean, "Access score mismatch")
    require(report["question_order"] == ["BC", "BD", "BE", "CD", "CE", "DE"] and
            report["choices"] == {"1": [[0], [1], [2], [3]],
                                   "2": [[0,1], [0,2], [0,3], [1,2], [1,3], [2,3]]},
            "Wrong decoding convention")
