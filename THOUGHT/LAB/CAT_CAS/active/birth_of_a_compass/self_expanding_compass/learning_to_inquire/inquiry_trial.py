"""Compile the complete decision trees of matched and alternative active learners.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
"""
from functools import lru_cache
from random import Random

from inquiry_base import HOME, TREE, check, checked, cli, hashes, ident, save, wrap
from inquiry_core import BASE, encode, origin, priority, reopen, unpack
from inquiry_update import learn
from panels_inquiry import cases
from plan_inquiry import Menu, Planner, allowed, decide, menu, split

ARMS = ("current", "previous", "starting", "reset", "direct", "random", "old_access", "exact")
CONTROLS = (("impossible", 30000), ("silent", 40000), ("familiar", 50000))


def exact(d, patterns):
    effort = [0, 0, 0]
    @lru_cache(None)
    def search(live, budget):
        answer = decide(d.roles, live)
        if answer is not None:
            return ["output", [list(a) for a in answer]]
        for k, q in enumerate(d.questions):
            if not allowed(q[1], patterns) or q[2] > budget:
                continue
            parts = split(q, live)
            if len(parts) <= 1:
                continue
            effort[0] += 1
            plan = []
            for v, child in parts:
                step = search(child, budget-q[2])
                if step is None:
                    break
                plan.append([v, step])
            else:
                effort[1] += 1
                return ["query", k, plan]
        effort[2] += 1
        return None
    node = search(tuple(range(len(d.roles))), d.budget)
    return dict(tree=node, success=node is not None, work=effort)


def random_order(d, patterns, seed):
    order = list(range(len(d.questions)))
    Random(seed).shuffle(order)
    other = Menu(d.roles, tuple(d.questions[k] for k in order), d.budget)
    result = Planner(other).build((0, 0, 0, 0), patterns)
    def restore(node):
        if node[0] == "query":
            node[1] = order[node[1]]
            for _, child in node[2]:
                restore(child)
    restore(result["tree"])
    return result


def readers(rd, core, codes):
    current, patterns = unpack(codes[rd])
    previous = unpack(codes[rd-1])[0]
    initial = origin(core["source"].encode())[0]["weights"]
    reset, evidence = learn(cases(rd, 0, 24), cases(rd, 10000, 32),
                            encode(BASE, patterns), priority(initial))
    policies = dict(current=current, previous=previous, starting=BASE, reset=unpack(reset)[0],
                    direct=(0, 1, -1, 1), old_access=current)
    return policies, patterns, evidence


def trials(d, seed, policies, patterns):
    planner = Planner(d)
    logs = {k: planner.build(v, () if k == "old_access" else patterns) for k, v in policies.items()}
    logs["exact"] = exact(d, patterns)
    logs["random"] = random_order(d, patterns, seed)
    check(set(logs) == set(ARMS), "Missing control")
    return logs


def install(rd, core, codes):
    policies, patterns, reset = readers(rd, core, codes)
    tests = []
    for i, world in enumerate(cases(rd, 20000, 128)):
        result = trials(menu(world), 4761000+rd*1000+i, policies, patterns)
        tests.append(dict(world=ident(vars(world)), results=result))
    care = {}
    for kind, offset in CONTROLS:
        control = cases(rd, offset, 16, kind)
        care[kind] = [dict(world=ident(vars(w)), results=trials(menu(w),
                              67500000+offset+rd*100+i, policies, patterns)) for i, w in enumerate(control)]
    return dict(evidence=ident(core["events"][:rd]), policies=ident(policies),
                signals=ident(patterns), reset=reset, tests=tests, controls=care)


def run(write, pin):
    lineage = checked("lineage.json", pin)
    hashes_of_files = ["lineage.json"]
    rows = []
    for rd, row in enumerate(lineage["rounds"], 1):
        raw = (HOME/f"reader{rd}.holo").read_bytes()
        obj, codes = reopen(raw, row["pin"])
        outcome = install(rd, obj, codes)
        result = wrap(TREE, dict(parent=row["pin"], tests=outcome))
        name = f"trees{rd}.holo"
        hashes_of_files.append(name)
        claim = dict(rd=rd, pin=save(name, result, write), size=len(result), parent=row["pin"])
        print("Trees", claim, flush=True)
        rows.append(claim)
    print("Sealed", save("blind.json", dict(hashes=hashes(*hashes_of_files), rounds=rows), write))


if __name__ == "__main__":
    run(*cli(1))
