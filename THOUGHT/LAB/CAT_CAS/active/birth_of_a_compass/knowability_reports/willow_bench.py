"""Separate the eight training receipts from the two sealed deployment panels.

FRAME: readout
OFF-FRAME: sparse changes to a public broadcast on anonymous Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_willow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, inducing a communication program by testing its effect on identity transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from hashlib import sha256
from random import Random

from grove_bench import git, REV, BASE, parse
from willow import direct, emit, induce


def catalog(panel):
    suffix,lo,hi = ('.py',1500,5500) if panel=='syntax' else ('.json',2500,9000)
    items = []
    for line in git('ls-tree','-rlz',REV,'--',BASE).split(bytes([0])):
        if not line:
            continue
        meta,name = line.split(bytes([9]),1)
        _,kind,oid,size = meta.split()
        path = name.decode()
        if (path.endswith(suffix) and not path.startswith(BASE+'knowability_reports/')
            and kind==b'blob' and lo<=int(size)<=hi):
            items.append((sha256(b'grove51/'+name).digest(),path,oid.decode()))
    return [(p,oid) for _,p,oid in sorted(items)[:32]]


def corpus(fresh):
    for panel in ('syntax','records'):
        items = catalog(panel)
        if fresh:
            assert len(items)==32
            for k in (0,1):
                assert not {p[k] for p in items[:16]} & {p[k] for p in items[16:]}
        for j in (range(16,32) if fresh else range(4)):
            p,oid = items[j]
            raw = git('cat-file','blob',oid)
            yield dict(panel=panel,index=j,path=p,oid=oid),parse(panel,raw)


def permutation(info,n,view):
    seed = 520000+1000*int(info['panel']=='records')+2*info['index']+view
    order = list(range(n))
    Random(seed).shuffle(order)
    return order


def canonical(keys):
    labels = {k:i for i,k in enumerate(sorted(set(keys)))}
    return [labels[x] for x in keys]


class Bench:
    def __init__(self,tree,order):
        labels,kids = tree
        index = {u:i for i,u in enumerate(order)}
        self.kids = [[index[v] for v in kids[u]] for u in order]
        self.parent = {v:i for i,row in enumerate(self.kids) for v in row}
        self.start = self.colors = canonical([labels[v] for v in order])
        self.memory = [0]*len(order)

    def prepare(self):
        c = self.colors
        self.base = canonical([(c[i],c[self.parent[i]] if i in self.parent else -1,
                              tuple(c[v] for v in row)) for i,row in enumerate(self.kids)])
        return [[(self.start[v],c[v],self.memory[v]) for v in row] for row in self.kids]

    def fire(self,output):
        bits = [0]*len(self.kids)
        for row,mask in zip(self.kids,output,strict=True):
            for v,b in zip(row,mask,strict=True):
                bits[v] = b
                self.memory[v] = 2*self.memory[v]+b
        self.colors = canonical(list(zip(self.base,bits)))
        return ''.join(map(str,bits))


def train(samples,restricted,view=0):
    benches = [Bench(tree,permutation(info,len(tree[0]),view)) for info,tree in samples]
    result = []
    for t in range(8):
        records,ordinary = [],[]
        for j,b in enumerate(benches):
            records.append(b.prepare())
            ordinary.extend((j,b.base[v]) for row in b.kids for v in row)
        exp = induce([row for groups in records for row in groups],ordinary,restricted,t==7)
        exp['actions'] = [b.fire([emit(exp['rule'],r) for r in groups])
                          for b,groups in zip(benches,records)]
        result.append(exp)
    return result


def play(info,tree,view,arm,policy):
    bench = Bench(tree,permutation(info,len(tree[0]),view))
    log = []
    for t in range(8):
        rows = bench.prepare()
        if arm in policy:
            code = policy[arm][t]['rule']
            commands = [emit(code,row) for row in rows]
        else:
            commands = [direct(arm,row,t) for row in rows]
        log.append(bench.fire(commands))
    return log
