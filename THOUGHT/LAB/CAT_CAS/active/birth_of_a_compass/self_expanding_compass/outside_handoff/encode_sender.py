"""Apply frozen acquisition rules once and color only compatible leaves.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer active acquisition to independent handoff problems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: published finite private-context tasks without policy tuning
"""
from random import Random

from transfer_base import (CAPS, FILES, KIND, OUTSIDE, PIN, Menu, Planner, check, cli, hashes,
                           ident, pack, policy_bank, proof, save, tasks, wrap)


def tag(v):
    return pack(v).decode("ascii")


def problem(rows, depth):
    roles = tuple((tag(g), y) for x,g,y in rows)
    questions = []
    for j, column in enumerate(zip(*(x for x,g,y in rows), strict=True)):
        questions.append((j, 1, 1, tuple(tag(v) for v in column)))
    return Menu(roles, tuple(questions), depth)


def paint(leaves, limit):
    # Two leaves conflict exactly when a receiver context common to
    # both needs different answers. Consider colors up to relabeling.
    edges = [set() for _ in leaves]
    for i, row in enumerate(leaves):
        for j, other in enumerate(leaves[:i]):
            if any(other[x] != row[x] for x in row.keys() & other.keys()):
                edges[i].add(j)
                edges[j].add(i)
    codes = [-1]*len(edges)
    calls = 0
    def solve(todo, used):
        nonlocal calls
        if not todo:
            return True
        def forbidden(i):
            return {codes[j] for j in edges[i] if codes[j] >= 0}
        k = max(todo, key=lambda i: (len(forbidden(i)), len(edges[i]), -i))
        bad = forbidden(k)
        for color in range(min(limit, used+1)):
            if color in bad:
                continue
            calls += 1
            codes[k] = color
            if solve(todo-{k}, max(used,color+1)):
                return True
            codes[k] = -1
        return False
    assignment = codes if solve(set(range(len(edges))),0) else None
    return assignment, calls, sum(map(len,edges))//2


def discover(menu, policy, limit, order):
    arranged = Menu(menu.roles, tuple(menu.questions[i] for i in order), menu.budget)
    proposal = Planner(arranged).build(policy, ())
    base = dict(readable=proposal["success"], work=proposal["work"],
                attempts=0, leaves=0, conflicts=0, program=None, trace=ident(proposal))
    if not proposal["success"]:
        return base
    leaves = []
    def index(node):
        if node[0]=="output":
            leaves.append(dict(node[1]))
            return len(leaves)-1
        check(node[0]=="query","Failed leaf")
        return [order[node[1]], {value:index(child) for value,child in node[2]}]
    tree = index(proposal["tree"])
    colors, calls, edges = paint(leaves, limit)
    base.update(leaves=len(leaves), attempts=calls, conflicts=edges)
    if colors is not None:
        code = [{} for _ in range(max(colors)+1)]
        for row, symbol in zip(leaves,colors,strict=True):
            for context, target in row.items():
                check(code[symbol].setdefault(context,target)==target, "Bad color")
        def emit(node):
            if type(node) is int:
                return colors[node]
            return [node[0], {v:emit(c) for v,c in node[1].items()}]
        base["program"] = dict(sender=emit(tree), receiver=code)
    return base


def exercise(task_id, name, rows, policies):
    depth, limit = CAPS[name]
    data = problem(rows,depth)
    order = list(range(len(data.questions)))
    canonical = {key:discover(data, policy, limit, order) for key,policy in policies.items()}
    sensitivity = []
    for trial in range(32):
        perm = order.copy()
        Random(842000+100*task_id+trial).shuffle(perm)
        tries = {}
        for key, policy in policies.items():
            result = discover(data,policy,limit,perm)
            tries[key] = [result["readable"], result["program"] is not None,
                          result["work"][0], result["attempts"], ident(result)]
        sensitivity.append(dict(order=perm, records=tries))
    return dict(conditions=ident(rows), ceiling=[depth,limit], canonical=canonical,
                sensitivity=sensitivity)


def run(write):
    runtime = hashes(*FILES)
    bank, history = policy_bank()
    certificate = proof()
    _, examples = tasks()
    discoveries = {}
    for i, (name, rows) in enumerate(examples):
        discoveries[name] = exercise(i,name,rows,bank)
        print("Sealed", name, ident(discoveries[name])[:14], flush=True)
    check(hashes(*FILES)==runtime, "Changed comparison")
    obj = dict(parent=PIN, evidence=history, policies=ident(bank), proof=certificate, runtime=runtime,
               outside=OUTSIDE, discoveries=discoveries)
    save("senders.holo", wrap(KIND,obj), write)


if __name__ == "__main__":
    run(*cli(0))
