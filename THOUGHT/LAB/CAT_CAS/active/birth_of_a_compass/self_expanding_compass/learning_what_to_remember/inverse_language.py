"""Induce equivariant coordinate decoders directly from inherited forward machines.

FRAME: bridge
CONSTRUCTION INPUTS: frozen law programs, admissible probe template and Boolean operators
VERIFICATION INPUTS: separate law implementation, exhaustive small instances and proof
CARRIER: catalytic_tape
REPRO: python -B run_inverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate possible worlds by inverting learned sensor invariants
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions
"""
from itertools import product,combinations
from evidence import check,ident
from law_language import decode
from build_query import response


def transition(law,state,hit):
    if isinstance(law,int):
        return state | (1<<hit)
    return law[0][2*state+hit]


def predict(law,state):
    if isinstance(law,int):
        check(state,'Empty support')
        slot = int(bool(state&2))+int(not state&1)
        return (law>>slot)&1
    return (law[1]>>state)&1


def reachable(law,tests):
    # After the marked name process any number of other occupied names.
    # The output equivalence classes follow from the first repeated state.
    points = []
    cycles = []
    for member in (0,1):
        state = tuple(transition(law,0,a) if member else 0 for a,b in tests)
        past = {}
        extra = 0
        if not member:
            state = tuple(transition(law,0,b) for a,b in tests)
            extra = 1
        while state not in past:
            past[state] = extra
            word = sum(predict(law,z)<<i for i,z in enumerate(state))
            points.append((member,extra,state,word))
            state = tuple(transition(law,z,b) for z,(a,b) in zip(state,tests,strict=True))
            extra += 1
        cycles.append((state,past[state],extra))
    return points,cycles


def depends(code,i):
    return any((code>>x^code>>(x^(1<<i)))&1 for x in range(4))


def infer(laws):
    tests = [(a,b) for a,b in product((1,0),repeat=2) if a!=b]
    candidates = []
    traces = []
    for law in laws:
        points,cycles = reachable(law,tests)
        failure = {}
        for code in range(16):
            for member,extra,state,word in points:
                if (code>>word)&1!=member:
                    failure[code] = (member,extra,word)
                    break
        candidates.append([c for c in range(16) if c not in failure])
        traces.append(dict(points=points,cycles=cycles,witness=sorted(failure.items())))
    def complexity(code):
        return sum(depends(code,i) for i in (0,1))
    methods = []
    for used in range(1,4):
        options = [[c for c in row if all(used>>j&1 or not depends(c,j)
                    for j in range(2))] for row in candidates]
        if all(options):
            codes = [min(row,key=lambda c:(complexity(c),c)) for row in options]
            methods.append((used.bit_count(),sum(map(complexity,codes)),[used,*codes]))
    best = min(methods)[2] if methods else None
    return best,dict(candidates=candidates,traces=traces,plans=methods)


def diagnose(reader):
    laws = reader[20][:2]+decode(reader[26])
    sizes = [8,16,32,64,128]
    costs = []
    for n in sizes:
        dense = len(laws)*((1<<n)-1)*((1<<n)-2)
        generated = len(laws)*(1+n+n*(n-1)//2)
        costs.append((n,dense,generated))
    check(all(d>g for n,d,g in costs),'No candidate saving')
    program,study = infer(laws)
    check(program is not None,'No decodable plan')
    print('invert',program,'plans',study['plans'],'reachable',
          [len(p['points']) for p in study['traces']],flush=True)
    return program,dict(study,model=ident(reader),comparison=costs)


def chosen(n,j,i):
    return (1<<i) if j==0 else ((1<<n)-1)^(1<<i)


def opening(n,program):
    check(n>=3,'Coordinate probes must be distinct')
    return [chosen(n,j,i) for j in range(2) if program[0]>>j&1 for i in range(n)]


def neighbors(n,center):
    for size in (0,1,2):
        for subset in combinations(range(n),size):
            yield center^sum(1<<j for j in subset)


def recover_family(reader,n,prefix):
    program = reader[28]
    log = dict(prefix)
    check(len(log)==len(prefix) and set(opening(n,program))<=log.keys()
          and all(0<q<(1<<n)-1 and z in (0,1) for q,z in prefix),'Unusable readings')
    words = [sum(log.get(chosen(n,j,i),0)<<j for j in (0,1)) for i in range(n)]
    centers,rows = [],[]
    tested = comparisons = 0
    for d,code in enumerate(program[1:]):
        center = sum((code>>word&1)<<i for i,word in enumerate(words))
        centers.append(center)
        for s in neighbors(n,center):
            tested += 1
            if not s:
                continue
            credit = 2
            for q,z in prefix:
                credit -= int(response(reader,s,d,q)!=z)
                comparisons += 1
                if credit<0:
                    break
            else:
                rows.append((s,d,credit))
    return sorted(rows),dict(centers=centers,generated=tested,compared=comparisons)
