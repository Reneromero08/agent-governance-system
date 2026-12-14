"""A generic anonymous matching learner. Input and questions travel on stdio.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh train243.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover disconnected ambiguity in anonymous four-row records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: calibrate a recorder on archived waves, holding all quartet outcomes back
"""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

# The only inherited toolkit here contains untyped incidence algorithms.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind_atoms242 import systems, pack, complete, transport


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def exchanges(worlds):
    """Try every exchange of two atoms. Keep only structural automorphisms."""
    atoms = sorted(x for c in worlds[0] for x in c)
    index = {w:i for i,w in enumerate(worlds)}
    result = {}
    for x,y in combinations(atoms,2):
        change = {a:a for a in atoms}
        change[x],change[y] = y,x
        images = []
        for row in worlds:
            w = transport(row,change)
            if w not in index:
                break
            images.append(index[w])
        else:
            result[x,y] = images
    return result


def relation_table(moves):
    """Orbits on unordered pairs, represented by single-bit IDs."""
    n = len(moves[0])
    table = [[0]*n for _ in range(n)]
    sizes,reps = [],[]
    for i,j in combinations(range(n),2):
        if table[i][j]:
            continue
        bit = 1<<len(reps)
        reps.append((i,j))
        table[i][j] = table[j][i] = bit
        todo = [(i,j)]
        for a,b in todo:
            for move in moves:
                x,y = move[a],move[b]
                if not table[x][y]:
                    table[x][y] = table[y][x] = bit
                    todo.append((x,y))
        sizes.append(len(todo))
    reached = {0}
    todo = [0]
    for i in todo:
        for m in moves:
            if m[i] not in reached:
                reached.add(m[i])
                todo.append(m[i])
    require(len(reached)==n,"A single pivot cannot represent this domain")
    return table,reps,sizes


def laws(table):
    """Generate every closed union of pair orbits. Transitivity at one
    pivot suffices since the observed generators act transitively.
    """
    bits = sorted(set(table[0])-{0})
    follows = {a:{b:0 for b in bits} for a in bits}
    for i,j in combinations(range(1,len(table)),2):
        a,b = table[0][i],table[0][j]
        follows[a][b] |= table[i][j]
        follows[b][a] |= table[i][j]

    def closure(mask):
        done = 0
        while mask!=done:
            x = (mask^done)&-(mask^done)
            done |= x
            others = done
            while others:
                y = others&-others
                others ^= y
                mask |= follows[x][y]
        return mask

    options = [0]
    known = set(options)
    for rule in options:
        for bit in bits:
            if not rule&bit:
                other = closure(rule|bit)
                if other not in known:
                    options.append(other)
                    known.add(other)
    return sorted(options)


def fit(bags,ask):
    partitions = systems(bags)
    require(len(partitions)==1,"Anonymous incidence does not determine the sources")
    worlds = complete(partitions[0])
    actions = exchanges(worlds)
    table,reps,sizes = relation_table(list(actions.values()))
    rules = laws(table)
    initial = len(rules)
    transcript = []
    while len(rules)>1:
        def imbalance(i):
            return abs(len(rules)-2*sum(bool(r&(1<<i)) for r in rules))
        k = min(range(len(reps)),key=imbalance)
        i,j = reps[k]
        answer = ask(worlds[i],worlds[j])
        require(type(answer) is bool,"Missing comparison")
        before = len(rules)
        rules = [r for r in rules if bool(r&(1<<k))==answer]
        require(0<len(rules)<before,"Uninformative comparison")
        transcript.append([i,j,answer,len(rules)])
    rule, = rules
    # Derive equivalence classes and the row role whose variation is hidden.
    classes = [min(j for j,b in enumerate(row) if j==i or rule&b) for i,row in enumerate(table)]
    require(all((classes[i]==classes[j])==bool(table[i][j]&rule)
                for i,j in combinations(range(len(worlds)),2)),"Closure mismatch")
    roles = []
    for block in partitions[0]:
        def projection(w):
            return pack(set(c)-set(block) for c in w)
        projected = [projection(w) for w in worlds]
        if all(projected[i]==projected[classes[i]] for i in range(len(worlds))):
            roles.append(block)
    return dict(sources=partitions[0],moves=sorted(actions),worlds=len(worlds),
                orbit_sizes=sizes,initial=initial,queries=transcript,classes=classes,
                roles=roles,selected=[i for i in range(len(sizes)) if rule&(1<<i)])


if __name__=="__main__":
    def query(a,b):
        print(json.dumps({"ask":[a,b]}),flush=True)
        return json.loads(input())
    print(json.dumps(dict(result=fit(json.loads(input()),query))),flush=True)
