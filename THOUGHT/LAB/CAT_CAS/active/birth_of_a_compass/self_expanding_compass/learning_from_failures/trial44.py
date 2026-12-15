"""Blind replay, component removals and fixed-budget parent controls.

FRAME: bridge
CONSTRUCTION INPUTS: purchased arm, site and bill from failed prefixes and inherited instructions
VERIFICATION INPUTS: sealed suffixes, opposite arms, exact solver results and rollback
CARRIER: catalytic_tape
REPRO: python -B run44.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a reusable observation rule from the 17 blind bags
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, preexisting compiler and a bounded language
"""
from evidence44 import (require, exposed, NAMES, START, historical, halves, pick, orders,
                        previous, PREFIX, PRIMARY, checksum, RAW, SIMPLE, RESET, replay,
                        masked_replay)
from induct44 import data, propose
from books43 import b

FRESH = 4418000
COUNT = 96
EXTRA = 16384


def cohorts():
    yield "development", [(i, START+10*i) for i in exposed()]
    yield "fresh", [(i, FRESH+10*i) for i in range(COUNT)]


def versions(program, inherited):
    support, *atoms = program
    yield "child", program
    yield "support_only", (support,)
    yield "edits_only", (inherited[0], *atoms)
    yield "neither", (inherited[0],)
    for j in range(len(atoms)):
        yield "omit"+str(j), (support, *atoms[:j], *atoms[j+1:])


def complete(table):
    return bool(table and 0 not in table[1])


def additions(trail, old, program, gate, inherited):
    # Preserve every complete old table, right or wrong. No access to hidden grades.
    stream = data(trail[:-1])
    made = {}
    for name, p in versions(program, inherited):
        if complete(old):
            outcome = dict(program=old, val=0, eligible=False, bill=0, draft_cells=0, drops=0)
        else:
            outcome = propose(stream, p, gate, inherited)
        require(outcome["bill"] <= EXTRA, "extra work exceeded")
        made[name] = outcome
    return made


def one(book, jobs, old, inherited, empirical, program, gate, code, rule):
    base, trail, clock = masked_replay(book, inherited)
    require(all(b.live(job, arm, code, rule) == (fee, site)
                for job, (arm,site,fee) in zip(jobs, trail, strict=True)), "live replay")
    snapshot = clock.export()
    results = {"learn": [snapshot, base, int(bool(clock.work["write"]))]}
    scopes = {"original": (RAW, old), "reset": (RAW, RESET), "simple": (RAW, SIMPLE),
              "onebit": (RAW, old[:3]+(1,)), "enabled": (empirical, old[:3]+(1,))}
    for name, (f, p) in scopes.items():
        fee, _, g, _ = replay(book, f, p)
        results[name] = [g.export(), fee, int(bool(g.work["write"]))]
    extra = additions(trail, snapshot, program, gate, inherited)
    for name, obj in extra.items():
        replacement = obj["program"] or snapshot
        installed = bool(results["learn"][2] or complete(replacement))
        results[name] = [replacement, base+obj["bill"], int(installed)]
    # Execute the same computation but sever the connection to the new output.
    results["cut"] = [snapshot, results["child"][1], results["learn"][2]]
    return dict(terms=results, trace=checksum(trail),
                audit={k:v for k,v in extra["child"].items() if k!="program"})


def apply(old, inherited, program, gate):
    empirical = tuple(previous("reader43.holo")["practice"]["empirical"])
    code, rule, *_ = historical()
    prior = previous("clocks43b.holo")["archive"]
    out = {}
    for cohort, group in cohorts():
        archive = []
        for i, seed in group:
            base = halves(seed, PREFIX, code, rule)
            bag = {}
            for name, sides in orders(seed):
                jobs, book = pick(base, sides[:PREFIX])
                row = one(book, jobs, old, inherited, empirical, program, gate, code, rule)
                if cohort == "development":
                    paid = prior[i][name]
                    require(row["trace"] == paid["trials"]["learn"]["trace"], "changed trace")
                    for k in NAMES:
                        expected = paid["trials"][k]
                        require(row["terms"][k] == [expected["program"], paid["cost"][k],
                                int(expected["writes"]>0)], "historical control mismatch")
                bag[name] = row
            archive.append(bag)
            if len(archive)%24 == 0:
                print(cohort, len(archive), "prefixes only", flush=True)
        out[cohort] = archive
    return out
