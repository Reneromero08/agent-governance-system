"""Compile missing instructions into instruments on the public inputs.

FRAME: readout
OFF-FRAME: pure conditional cells with complete read traces
CARRIER: catalytic_tape
REPRO: python3 -B audit_folio.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning local observations into executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""


class Regions:
    """Reduced ordered Boolean diagrams. Variable 0 is inspected first."""
    def __init__(self, n):
        self.n = n
        self.nodes = [(n,0,0),(n,1,1)]
        self.size = [0,1]
        self.unique = {}
        self.cache = {}
        self.ops = 0

    def mass(self, node, depth=0):
        return self.size[node] << (self.nodes[node][0]-depth)

    def branch(self, v, a, b):
        if a == b:
            return a
        key = (v,a,b)
        if key not in self.unique:
            self.unique[key] = len(self.nodes)
            self.nodes.append(key)
            self.size.append(self.mass(a,v+1)+self.mass(b,v+1))
        return self.unique[key]

    def apply(self, a, b, union=False):
        self.ops += 1
        if a > b:
            a,b = b,a
        if a == b:
            return a
        if a < 2:
            return (b if union else 0) if a == 0 else (1 if union else b)
        key = (a,b,union)
        if key not in self.cache:
            x,p,q = self.nodes[a]
            y,r,s = self.nodes[b]
            if x < y:
                r = s = b
            if y < x:
                p = q = a
            self.cache[key] = self.branch(min(x,y),self.apply(p,r,union),
                                          self.apply(q,s,union))
        return self.cache[key]

    def sample(self, root, rng):
        rank = rng.randrange(self.mass(root))
        mask = 0
        for d in range(self.n):
            v,a,b = self.nodes[root]
            if v != d:
                a = b = root
            left = self.mass(a,d+1)
            if rank < left:
                root = a
            else:
                mask |= 1<<d
                rank -= left
                root = b
        assert root == 1 and rank == 0
        return mask


def install(program, n, wiring, mask, observations):
    """Negative instructions return a bit. Nonnegative ones read a port."""
    values = [(mask>>i)&1 for i in range(n)]
    for (name,ports),(path,out) in zip(wiring,observations,strict=True):
        key = name + '/'
        for port in path:
            assert program.setdefault(key,port) == port
            key += str(values[ports[port]])
        assert program.setdefault(key,~out) == ~out
        values.append(out)


def compile_gaps(b, program, wiring):
    values = [(b.branch(i,1,0),b.branch(i,0,1)) for i in range(b.n)]
    gaps = {}
    for name,ports in wiring:
        out = [0,0]
        todo = [(name+'/',1)]
        while todo:
            key,zone = todo.pop()
            if key not in program:
                gaps[key] = b.apply(gaps.get(key,0),zone,True)
                continue
            code = program[key]
            if code < 0:
                out[~code] = b.apply(out[~code],zone,True)
                continue
            for bit,allowed in enumerate(values[ports[code]]):
                part = b.apply(zone,allowed)
                if part:
                    todo.append((key+str(bit),part))
        values.append(out)
    if not gaps:
        assert all(b.apply(p,q,True)==1 and not b.apply(p,q) for p,q in values)
    return gaps


def request(n, wiring, program, mode, rng, stats):
    b = Regions(n)
    gaps = compile_gaps(b,program,wiring)
    order = sorted(gaps,key=lambda k:(b.mass(gaps[k]),k))
    planned = []
    root = int(mode != 'uniform')
    for k in order:
        if mode == 'uniform':
            root = b.apply(root,gaps[k],True)
        elif mode != 'single' or not planned:
            part = b.apply(root,gaps[k])
            if part:
                planned.append(k)
                root = part
    stats['ops'] += b.ops
    stats['nodes'] = max(stats['nodes'],len(b.nodes))
    if not order:
        return None
    return dict(mask=b.sample(root,rng), targets=planned, gaps=order,
                choices=b.mass(root), rare=b.mass(gaps[order[0]]))


def learn(n, wiring, program, mode, rng, read):
    trials = []
    stats = dict(ops=0,nodes=0)
    while True:
        q = request(n,wiring,program,mode,rng,stats)
        if q is None:
            break
        q['response'] = read(q['mask'])
        install(program,n,wiring,q['mask'],q['response'])
        assert any(k in program for k in q['gaps'])
        assert all(k in program for k in q['targets'])
        trials.append(q)
    return dict(trials=trials,stats=stats)
