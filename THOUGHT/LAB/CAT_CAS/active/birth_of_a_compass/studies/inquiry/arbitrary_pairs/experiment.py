"""Verify the overlap witnesses and replay the two matching upper bounds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 seek a cheaper calibration using arbitrary pairs of the original observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
import json

import census
from census import HERE, bench
from cycles import squares
from question_plan import Bench, Problem, SHORT, insist, pop
from repair_deploy import Deploy
from witnesses import Charts


def sources():
    paths = ("experiment.py", "witnesses.py", "census.json", "../probing_cycles/results.json",
             "../probing_cycles/unrestricted.json", "../probing_cycles/proof.json",
             "../probing_cycles/question_plan.py", "../probing_cycles/repair_deploy.py",
             "../collective_obstruction/octets.py", "../calibration_stock/replay_stock.py",
             "../task_equivalence/apparatus_tasks.py")
    return {path: sha256((HERE/path).read_bytes()).hexdigest() for path in paths}


def rename(problem):
    """Exhibit an isomorphism from the recovered public graph to the square graph."""
    r = problem.r
    rows = squares(r)
    def extend(p):
        if len(p) == r:
            return p
        i = len(p)
        for x in range(r):
            if x in p:
                continue
            if all(((problem.rows[j] >> i) ^ (rows[y] >> x)) & 1 == 0
                   and ((problem.rows[i] >> j) ^ (rows[x] >> y)) & 1 == 0
                   for j, y in enumerate(p)):
                answer = extend(p+[x])
                if answer:
                    return answer
        return None
    return extend([])


def replay(r, record, audit):
    n = 8*(r-3)
    raw, = audit.rig.store((bytes.fromhex(record["public"]),))
    p = Problem(n, [i for i in range(n) if raw[i] == 1],
                tuple(raw[i:i+3] for i in range(n, len(raw), 3)))
    insist(p.r == r and list(p.rows) == record["rows"], "Wrong public graph")
    mapping = rename(p)
    insist(mapping, "No square labeling")
    questions = tuple((q, x, SHORT) for q, x in zip(p.partners[:-1], p.names[:-1], strict=True))
    insist([list(q) for q in questions] == record["mixed_policy"], "Changed upper bound")
    count = audit.fixed(p, questions, range(1 << len(questions)))
    return dict(labels=mapping, strings=count, questions=len(questions))


def evaluate():
    pinned = sources()
    prior = HERE.parent/"probing_cycles"
    insist(pinned["../probing_cycles/unrestricted.json"] ==
           "1fb6d7935bc0fe1ebca27993e42c597ca2f870b7760cb9bf3841148b38a3748a" and
           pinned["../probing_cycles/results.json"] ==
           "d321e8316f416f86ce446b8857c64bb180009393c8eca64b292ee1dbf012fec0",
           "Changed reference measurements")
    original = json.loads((prior/"results.json").read_bytes())["data"]
    search = json.loads((HERE/"census.json").read_bytes())
    insist(search["sources"] == census.sources(), "Rerun census")
    rig = Bench(12161700)
    audit = Deploy(rig)
    charts = Charts(rig)
    data = {}
    for r in (7, 11):
        levels = search["panels"][str(r)]["levels"]
        insist([row["depth"] for row in levels] == list(range(r-1)), "Incomplete search")
        totals = sum((Counter(row) for row in levels), Counter())
        pair = charts.pair(r)
        special = charts.exceptions() if r == 7 else {}
        insist(totals["acyclic_labelings"] == special.get("lost", 0), "Missing witnesses")
        positive = [replay(r, entry, audit) for entry in original[str(r)]["squares"]]
        insist(len(positive) == 2 and all(x["questions"] == r-1 for x in positive),
               "Missing positive control")
        data[r] = dict(price=r-1, pairs=pair, triple=special, replays=positive,
                       history_shapes=totals["states"], decisions=totals["decisions"],
                       layouts=totals["layout_witnesses"], graphs=totals["marked_graphs"])
        print(r, "price", r-1, "histories", totals["states"], flush=True)
    insist(sources() == pinned, "Source drift")
    return dict(sources=pinned, panels=data, charts=charts.total, chart_sha=charts.digest.hexdigest(),
                programs=audit.digest.hexdigest(), replay=dict(audit.total), worst_zero=audit.worst,
                tape=pop.receipt(rig.tape), registration=rig.archive["tape"])


if __name__ == "__main__":
    options = bench.options()
    report = evaluate()
    bench.write_or_check(report, str(HERE/"results.json"), options.write)
    print(report["replay"], report["tape"])
