"""Score the fixed neural policies using only independently checked replies.

FRAME: calibration
CONSTRUCTION INPUTS: persisted weights, visible rows in the installed recipe and observed replies
VERIFICATION INPUTS: untouched panels, independent membership and hidden candidate sets
CARRIER: catalytic_tape
REPRO: python -B payoff_eval.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
import sys

from relations import need
from unseen import make, independent
from payoff import (ARMS, LIMITS, TEST, NAMES, MODEL, frozen, pool, anonymous, batch,
                    response, torch, locked, recover, undo, source, unseal, seal, ident)

PIN = "7fd771b7dbb557041d6f699f9d25b54c8ea4ac1ce6bd22274d5174a2c4b43baa"


def reopen():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    code = frozen()
    receipt = unseal("payoff.holo", PIN)
    need(receipt["parent"]==MODEL and receipt["code"]==code, "parent")
    need(receipt["sources"]==source(*receipt["sources"]), "training source")
    parent = recover(unseal("reader37.holo", MODEL)["weights"])
    models = {"parent": parent}
    for arm, data in receipt["runs"].items():
        net = recover(data["weights"])
        need(locked(net)==locked(parent), "unauthorized change")
        need(undo(net, data["journal"]).export()==parent.export(), "journal")
        models[arm] = net
    return code, models, receipt["means"]


@torch.no_grad()
def priorities(rows, models, means):
    keys = [anonymous(row) for row in rows]
    unique = list(dict.fromkeys(keys))
    tokens = batch(unique)
    sizes = [sum(bool(x) for x in k) for k in keys]
    lookup = [means.get(str(n), means["any"]) for n in sizes]
    values = dict(interleaved=[0]*len(rows), sparse=[-n for n in sizes],
                  means=[num/den for num, den in lookup])
    for name, model in models.items():
        score = response(model, tokens)
        need(bool(torch.isfinite(score).all()), "nonfinite score")
        table = dict(zip(unique, score.tolist(), strict=True))
        values[name] = [round(table[k], 10) for k in keys]
    ranks = {name: sorted(range(len(rows)), key=values[name].__getitem__, reverse=True)
             for name in ARMS}
    return ranks, len(unique)


def query(rows, order, key_fn, oracle):
    log, known = [], set()
    for j in order:
        row = rows[j]
        key = key_fn(row) if key_fn else sum(bool(x) for x in row)
        if key in known:
            continue
        answer, cost = oracle(row)
        if answer is not None:
            need(key==answer, "incorrect key")
            known.add(answer)
        log.append([j, answer, cost])
        if len(log)==LIMITS[-1]:
            break
    return log


def panel(name, index, code, models, means):
    task = make(name, index)
    rows = pool(task.offers, task.q, code)
    ranks, tokens = priorities(rows, models, means)
    logs = {arm: query(rows, order, task.key, task.cert) for arm, order in ranks.items()}
    # The independent grader sees the whole pool only after decisions are fixed.
    answers = [independent(name, row) for row in rows]
    arms = {}
    for arm, log in logs.items():
        need(all(answers[j]==tag for j, tag, _ in log), "bad certificate")
        grades = [task.bill({tag for j, tag, _ in log[:limit] if tag is not None})
                  for limit in LIMITS]
        arms[arm] = dict(log=log, grades=grades, additions=sum(c for _, _, c in log),
                         ranked=ident(ranks[arm]))
    # Diagnostic only. Two identical observations can demand opposite replies.
    groups = {}
    for row, tag in zip(rows, answers, strict=True):
        groups.setdefault(anonymous(row), {}).setdefault(tag is not None, row)
    conflicts = [[g[False], g[True]] for g in groups.values() if len(g)==2]
    return dict(index=index, rows=len(rows), pool=ident(rows), tokens=tokens,
                conflicts=len(conflicts), example=conflicts[:1], arms=arms,
                truth=ident([sorted(s) for s in task.truth]))


def summarize(panels):
    totals = {}
    for arm in ARMS:
        series = [t["arms"][arm] for t in panels]
        gaps = [sum(a["grades"])-sum(t["arms"]["reward"]["grades"])
                for a, t in zip(series, panels, strict=True)]
        grades = list(map(sum, zip(*(a["grades"] for a in series), strict=True)))
        totals[arm] = dict(grades=grades, total=sum(grades),
                           checks=sum(len(a["log"]) for a in series),
                           additions=sum(a["additions"] for a in series),
                           reward_wins=sum(v<0 for v in gaps), ties=gaps.count(0),
                           reward_losses=sum(v>0 for v in gaps))
    info = dict(arms=totals, duplicates=sum(t["conflicts"] for t in panels),
                alias_panels=sum(bool(t["conflicts"]) for t in panels),
                patterns=sum(t["tokens"] for t in panels), rows=sum(t["rows"] for t in panels))
    print({k: v for k, v in info.items() if k!="arms"})
    for arm, a in totals.items():
        print(arm, *a.values(), flush=True)
    return info


def main(mode):
    need(mode in ("record", "check"), "record or check")
    code, models, means = reopen()
    all_rows, trials, summaries = [], {}, {}
    for name in NAMES:
        trials[name] = [panel(name, i, code, models, means) for i in TEST]
        print(name, flush=True)
        summaries[name] = summarize(trials[name])
        all_rows.extend(trials[name])
    print("overall", flush=True)
    summaries["all"] = summarize(all_rows)
    seal("allocation.holo", mode, dict(training=PIN, panels=trials, results=summaries,
                sources=source("payoff_eval.py")))


if __name__ == "__main__":
    main(sys.argv[1])
