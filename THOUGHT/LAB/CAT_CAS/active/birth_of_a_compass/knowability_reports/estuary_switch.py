"""Post-run falsifier of a universal no-change claim. No fitting or new policy.

FRAME: readout
OFF-FRAME: reconstructing past populations after an irreversible handoff
CARRIER: catalytic_tape
REPRO: python3 -B estuary_switch.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating and transferring relations between observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite populations of anonymous junctions, no hardware claim
"""
from collections import Counter,defaultdict
from itertools import product,combinations

from estuary import Compass,init,move
from estuary_check import branches,grade,margins,total


def crossovers(w):
    # With one prior reading, old and new masks are symmetric up to
    # their sizes a,b. Candidate old masks need only their overlap k
    # with the incoming mask and number r of additional bits.
    for a,b in product(range(1,w+1),repeat=2):
        p = ((1<<a)-1,(1<<b)-1)
        worlds = branches(w,{(x,x) for x in range(1<<w)},p)
        values = {}
        for k in range(b+1):
            for r in range(w-b+1):
                if k+r==0:
                    continue
                mask = (1<<k)-1|(((1<<r)-1)<<b)
                line = []
                for y in range(1,a+b):
                    # The incoming new-side count of the second probe
                    # becomes public at the terminal reference.
                    cells = defaultdict(list)
                    for x,t in worlds[y]:
                        cells[(t&mask).bit_count()].append(x)
                    line.append(sum(len(cell)*sum(len({(x&s).bit_count() for x in cell})==1
                                              for s in range(1,1<<w)) for cell in cells.values()))
                values[k,r] = line
        for left,right in combinations(values,2):
            delta = [x-y for x,y in zip(values[left],values[right])]
            if min(delta)<0<max(delta):
                return a,b,left,right
    return None


def verify():
    assert __debug__
    for w in (1,2,3):
        assert crossovers(w) is None
    assert crossovers(4)==(2,2,(1,0),(2,2))
    first = (3,3)
    menu = [(1,15),(15,1)]
    # Each has exactly five selected junctions. Enumerate every physical
    # history. Restore the complete first count after the second choice
    # even to a planner given just marginals for making that choice.
    worlds = branches(4,{(x,x) for x in range(16)},first)
    rows = defaultdict(Counter)
    answers = {}
    for option in menu:
        cells = defaultdict(list)
        for x,t,z in product(range(16),repeat=3):
            cells[total(first,x,t),total(option,t,z),z].append(x)
        for (y,r,z),initials in cells.items():
            proved = {s for s in range(1,16)
                      if len({(x&s).bit_count() for x in initials})==1}
            rows[y][option] += len(initials)*len(proved)
            answers[y,option,r,z] = proved
    by_memory = defaultdict(Counter)
    learner = Compass()
    live = 0
    for y in range(5):
        r = move(4,init(4),first,y)
        selected = learner.ask(4,learner.restore(learner.encode(4,r)),menu)
        assert selected==grade(4,worlds[y],menu)
        assert rows[y][selected]==max(rows[y].values())
        live += rows[y][selected]
        by_memory[margins(4,worlds[y])].update(rows[y])
        print(y,list(rows[y].values()),selected)
    limited = sum(max(row.values()) for row in by_memory.values())
    assert (live,limited)==(3456,3072)
    assert margins(4,worlds[1])==margins(4,worlds[2])
    assert (0,1) in worlds[1] and (1,1) in worlds[2]
    assert 3 in answers[1,menu[0],1,0] and 3 not in answers[1,menu[1],1,0]
    print('joint',live,'best individually informed choice',limited,'over',16**3,'histories')


if __name__=='__main__':
    verify()
