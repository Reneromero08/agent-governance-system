"""Judge precommitted measurements using fresh loans and four held-out preparations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from collections import Counter
from statistics import mean

from geometry import import_memory, inspect_episode
from ledger import (LIMIT, add_reading, canonical, cells, check, digest, ident,
                    legal, pack, residual)
from loop import cases, worker
from panel import Panel
from verifier import description, effect, masks, changes, shifts


def load_cases(raw, pin):
    episodes = import_memory(raw, pin)
    devices = [Panel(**args) for args in cases()]
    check(len(episodes) == len(devices), "Different case count")
    return devices, episodes


def observations(device, bank, x):
    return [device.token(x)]+[device.shot(x, w, device.dirt.getrandbits(device.size)) for w in bank]


def tests(device, ep):
    # New loans for both members, even on an exact repeat.
    state = inspect_episode(ep)
    words = state["instruments"]
    unseen = sorted(set(range(16))-set(device.pilots))
    device.dirt.seed(709998 + int(ident(ep["survey"])[:8], 16))
    queries, hidden = [], []
    for x in unseen:
        for y in range(16):
            if device.token(x) != device.token(y):
                continue
            queries.append([observations(device, words, x), observations(device, words, y)])
            hidden.append((x, y))
    return queries, hidden


def oracle(d):
    # Independent information ceiling. A translation is invisible iff a
    # compensating loan shift can preserve every single pulse response.
    p = description(d)
    mask = 0
    for delta in range(1, 16):
        if changes(d.public, delta):
            continue
        if not any(all((a & delta).bit_count() % 2 == (b & shift).bit_count() % 2
                       for a, b in p["buttons"]) for shift in range(1 << d.size)):
            mask |= 1 << delta
    return mask


def judge(d, ep, labels, decisions, condition):
    state = inspect_episode(ep)
    public, words = ep["survey"]["public"], state["instruments"]
    check(len(labels) == len(decisions), "Missing decision")
    attainable = oracle(d)
    rows = masks(description(d), words)
    full = old = last = possible = neg = same = wrong = opposites = 0
    for (x, y), ans in zip(labels, decisions, strict=True):
        check(all(a in (0, 1) for a in ans) and len(ans) == 3, "Non-binary action")
        actual, baseline, recent = ans
        check(actual == changes(rows, x ^ y), "Held-out response failed to transfer")
        if x == y:
            same += 1
            wrong += any(ans)
        else:
            neg += 1
            possible += (attainable >> (x ^ y)) & 1
            full += actual
            old += baseline
            last += recent
            opposites += int(y == 15-x and actual)
    check(wrong == old == 0 and neg and same == 4 and full <= possible, "Bad identity decisions")
    check(not condition["sealed"] or not possible, "Leaky seal")
    check(state["status"] == "continue" or state["status"] == "budget exhausted"
          or full == possible, "False stop")
    useful = len(words)
    check(cells(public) < 12 and ((useful > 0) == (full > 0)), "Pilot result did not transfer")
    return dict(size=condition["size"], sealed=condition["sealed"], bits=condition["public_bits"],
                tests=len(ep["trials"]), old_classes=cells(public), pilot_classes=cells(state["labels"]),
                terminal=state["status"], unresolved_dimension=state["untested_dimension"],
                installed=useful, lengths=[len(w) for w in words],
                queries=neg, possible=possible, full=full, public=old, latest=last,
                complements=opposites, copies=same, false_splits=wrong, scored_tape=d.receipt())


def totals(rows):
    def total(key):
        return sum(r[key] for r in rows)
    return dict(panels=len(rows), installed=total("installed"),
                any_split=sum(r["installed"] > 0 for r in rows),
                repeated=sum(r["installed"] > 1 for r in rows),
                complete=sum(r["full"] == r["queries"] for r in rows),
                at_ceiling=sum(r["full"] == r["possible"] for r in rows),
                tests=total("tests"), queries=total("queries"), split=total("full"),
                latest_only=total("latest"), possible=total("possible"), public=total("public"),
                mean_separation=round(mean(r["full"]/r["queries"] for r in rows), 8),
                copies=total("copies"), false_splits=total("false_splits"), complements=total("complements"),
                terminal=dict(Counter(r["terminal"] for r in rows)),
                lengths=dict(Counter(str(n) for r in rows for n in r["lengths"])))


def assess(raw, details):
    devices, episodes = load_cases(raw, details["final"])
    queries, labels = zip(*(tests(d, e) for d, e in zip(devices, episodes, strict=True)), strict=True)
    answers = worker(dict(geometry=raw.decode(), pin=details["final"], queries=queries))
    rows = [judge(*args) for args in zip(devices, episodes, labels, answers, cases(), strict=True)]
    groups = {key: totals([r for r in rows if r["sealed"] == sealed])
              for key, sealed in (("open", False), ("sealed", True))}
    groups["families"] = {str(n): totals([r for r in rows if not r["sealed"] and r["size"] == n])
                          for n in (6, 8, 10)}
    groups["sealed_commitment"] = dict(queries=ident(queries), decisions=ident(answers))
    groups["cases"] = rows
    groups["cost"] = dict(acquisition={k: sum(v[k] for v in details["tape"]) for k in ("pulses", "shots")},
                          deployment={k: sum(r["scored_tape"][k] for r in rows) for k in ("pulses", "shots")},
                          verification_cases=sum(v["physical"]["cases"]
                                                 for v in details["verification"]["installed"].values()))
    return groups


def comparisons(scores, records):
    out = {}
    learned = scores["learned"]["cases"]
    for other in ("erased", "matched", "algebra"):
        gaps = [(a["full"]-b["full"])/a["queries"]
                for a, b in zip(learned, scores[other]["cases"], strict=True) if not a["sealed"]]
        out[other] = dict(wins=sum(v > 0 for v in gaps), ties=gaps.count(0),
                          losses=sum(v < 0 for v in gaps), mean_gap=round(mean(gaps), 8))
    for a, b in zip(records["learned"]["tape"], records["matched"]["tape"], strict=True):
        check((a["shots"], a["pulses"]) == (b["shots"], b["pulses"]), "Unmatched random cost")
    return out
