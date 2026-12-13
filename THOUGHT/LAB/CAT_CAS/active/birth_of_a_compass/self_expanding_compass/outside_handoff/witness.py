"""Recount canonical splits by pair enumeration and verify the message minimum of each fixed tree.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer active acquisition to independent handoff problems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: published finite private-context tasks without policy tuning
"""
from collections import Counter, defaultdict
from itertools import combinations

import z3

from transfer_base import (ARMS,CAPS,HERE,KIND,check,ident,open_record,pack,
                           policy_bank,tasks)
from outside_handoff.run import SEAL


def reconstruct(rows, budget, policy):
    # Count cross-branch pairs explicitly, with multiplicities. Every
    # outside question costs one, so the price exponent cancels here.
    a, b, c, _ = policy
    leaves, bad, work = [], [], [0,0,0]
    def step(live, left):
        demands = {}
        ok = True
        for i in live:
            _, g, y = rows[i]
            if demands.setdefault(g,y) != y:
                ok = False
        if ok:
            leaves.append(live)
            declared = [[pack(k).decode(),v] for k,v in demands.items()]
            return ["output",sorted(declared)]
        best = None
        if left:
            for j in range(len(rows[0][0])):
                bins = defaultdict(list)
                for i in live:
                    bins[pack(rows[i][0][j]).decode()].append(i)
                if len(bins)<2:
                    continue
                work[0] += 1
                groups = [Counter((rows[i][1],rows[i][2]) for i in group) for group in bins.values()]
                score = sum(n*m*(a+b*(r==s)+c*((r,y)==(s,z))) for p,q in combinations(groups,2)
                            for (r,y),n in p.items() for (s,z),m in q.items())
                if best is None or score>best[0]:
                    best = score,j,bins
        if best is None:
            work[2] += 1
            bad.append(live)
            return ["unresolved",live]
        work[1] += 1
        return ["query", best[1], [[k,step(ls,left-1)] for k,ls in sorted(best[2].items())]]
    root = step(list(range(len(rows))),budget)
    return dict(tree=root, work=work, success=not bad),leaves,bad


def chromatic(rows, leaves):
    # Distinct answers at a common context make a clique edge between
    # their leaves. Ask an independent SAT engine for the exact minimum.
    conflicts = defaultdict(lambda:defaultdict(set))
    for k,leaf in enumerate(leaves):
        for i in leaf:
            _, g, y = rows[i]
            conflicts[g][y].add(k)
    neighbors = [set() for _ in leaves]
    for by_answer in conflicts.values():
        for groups in by_answer.values():
            for others in by_answer.values():
                if groups is others:
                    continue
                for j in groups:
                    neighbors[j].update(others)
    check(all(i not in n for i,n in enumerate(neighbors)), "Conflicting leaf")
    def clique(seed):
        label, available = [seed], set(neighbors[seed])
        while available:
            hit = max(available, key=lambda v:(len(neighbors[v]&available), -v))
            label.append(hit)
            available.intersection_update(neighbors[hit])
        return label
    group = max(map(clique,range(len(leaves))),key=len)
    check(all(j in neighbors[i] for i,j in combinations(group,2)), "Invalid lower bound")
    for cap in range(len(group),len(leaves)+1):
        width = max(1,(cap-1).bit_length())
        values = [z3.BitVec(f"v{k}",width) for k in range(len(leaves))]
        solver = z3.Solver()
        for i,neighborhood in enumerate(neighbors):
            solver.add(z3.ULE(values[i],cap-1))
            for j in neighborhood:
                if j<i:
                    solver.add(values[i]!=values[j])
        for k,i in enumerate(group):
            solver.add(values[i]==k)
        result = solver.check()
        if result==z3.sat:
            return cap,group
        check(result==z3.unsat,"Unknown bound")
    raise ValueError("No coloring")


def inspect():
    obj = open_record((HERE/"senders.holo").read_bytes(),SEAL,KIND)
    bank,_ = policy_bank()
    for name, rows in tasks()[1]:
        depth,cap = CAPS[name]
        outcomes = []
        for arm in ARMS:
            expected = obj["discoveries"][name]["canonical"][arm]
            tree,leaves,bad = reconstruct(rows,depth,bank[arm])
            check(ident(tree)==expected["trace"],"Wrong independent split "+name)
            if bad:
                check(expected["program"] is None,"Illegal release")
                outcomes.append("unresolved")
                continue
            need,clique = chromatic(rows,leaves)
            check((need<=cap)==(expected["program"] is not None),"Wrong compression decision")
            if name=="clock_1" and arm=="final":
                print("Clock obstruction", [sorted({rows[i][2] for i in leaves[j]}) for j in clique])
            outcomes.append(need)
        print(name, cap, outcomes,flush=True)


if __name__=="__main__":
    inspect()
