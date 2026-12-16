"""Transfer the recovered receiver to signed-axis actions. No training in this file.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B hypercube75.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed permutation example with inherited rule and no new weight writes
"""
from hashlib import sha256
from itertools import permutations,product,combinations
from random import Random
import json
import sys

from panels75 import Lab,HERE,stamp
from construct75 import receiver,design


def axes():
    # Entry i gives the signed image of the (i+1)-st unit vector.
    enum = [tuple(a*b for a,b in zip(v,s)) for v in permutations(range(1,5))
            for s in product((1,-1),repeat=4)]
    idx = {v:k for k,v in enumerate(enum)}
    assert len(idx)==384 and enum[0]==(1,2,3,4)
    def compose(x,y):
        return tuple(x[i-1] if i>0 else -x[-i-1] for i in y)
    table = [[idx[compose(x,y)] for y in enum] for x in enum]
    inv = [line.index(0) for line in table]
    assert all(table[inv[j]][j]==0 for j in range(384))
    for row in table:
        assert len(set(row))==384
    return enum,table,inv


E,M,I = axes()


class Cube(Lab):
    q = 384
    def __init__(self,n,tie,seed):
        self.n,self.seed,self.width = n,seed,n+4
        rng = Random(seed)
        perm = rng.sample(range(self.width),self.width)
        initial = [rng.randrange(self.q) for _ in perm]
        self.F = rng.sample(range(self.q),self.q)
        actions = [(4,5,6,7)] if tie else []
        actions += [(j,) for j in range(8 if tie else 4,self.width)]
        X = [initial]
        for support in actions:
            a = initial.copy()
            u = rng.randrange(1,self.q)
            for i in support:
                a[i] = M[a[i]][u]
            X.append(a)
        self.x = [[a[k] for k in perm] for a in X]
        self.m = len(self.x)

    def turn(self):
        rng = Random(self.seed+110)
        main = rng.randrange(self.m)
        rows = [[M[a][h] for a in x] for j,x in enumerate(self.x)
                for h in (range(self.q) if j==main else [rng.randrange(self.q)])]
        return self.scramble(rows,20)

    def align(self,site):
        rng = Random(self.seed+44)
        b = rng.randrange(self.q)
        self.slice = [[M[v][M[I[x[site]]][b]] for v in x] for x in self.x]
        rng.shuffle(self.slice)
        names = [rng.sample(range(self.q),self.q) for _ in range(self.width)]
        return [[names[j][v] for j,v in enumerate(x)] for x in self.slice]

    def read(self,row,s):
        a,b,c = (row[j] for j in s)
        return M[self.F[M[a][I[b]]]][c]


CASES = [(4,False,750401),(8,True,750802),(12,False,751203)]


def build(cube,send,words):
    rule,*quotas = words
    rows = cube.turn()
    blocks = send("groups",cube.q,rows,rule)
    plans = [design(cube,send,g,quotas) for g in blocks if len(g)>=4]
    return dict(visible=stamp(rows),blocks=blocks,plans=plans,rows=len(rows),slice=cube.m)


def physical(cube,refs,old,h,d,reverse):
    x = [M[v][h] for v in cube.x[0]]
    out = [M[v][d] for v in x]
    for j,s in enumerate(refs):
        t = cube.read(x,s)
        a = M[d][t] if reverse and not j else M[t][d]
        out.append(M[a][t])
    for s in old:
        out.append(M[cube.read(x,s)][d])
    return out


def distance(a,b):
    return sum(x!=y for x,y in zip(a,b,strict=True))


def check(cube,plan):
    assert plan and None not in plan["pick"]
    g,refs = plan["group"],plan["refs"]
    old = [list(permutations(s))[j] for s,j in zip(plan["triples"],plan["pick"],strict=True)]
    assert len(refs)==3 and len(old)==(2*cube.n+2)//3
    assert len(set(tuple(sorted(s)) for s in refs+old))==3+len(old)
    # Verify right covariance on every motif and every shift.
    norm = []
    for x in cube.x:
        local = [cube.read(x,s) for s in refs+old]
        for h in range(cube.q):
            moved = [M[v][h] for v in x]
            assert all(cube.read(moved,s)==M[y][h] for s,y in zip(refs+old,local))
        norm.append([M[v][I[x[g[0]]]] for v in x+local])
    fixed = g+list(range(cube.width,cube.width+3))
    assert all(len({row[i] for row in norm})==1 for i in fixed)
    local_min = min(distance(x,y) for x,y in combinations(norm,2))
    assert local_min>=3
    # For any fixed raw background, t*d is fixed at this reference.
    # As h varies, t covers the entire group bijectively.
    for c in range(cube.q):
        assert len({M[M[t][M[I[t]][c]]][t] for t in range(cube.q)})==cube.q
    u = E.index((2,3,1,4))
    c = E.index((2,1,3,4))
    assert M[u][c]!=M[c][u] and M[M[I[c]][u]][c]==M[u][u]
    b = cube.read(cube.x[0],refs[0])
    worlds = [(M[I[b]][t],M[I[t]][c]) for t in (0,u)]
    assert M[worlds[0][0]][worlds[0][1]]==M[worlds[1][0]][worlds[1][1]]
    good = [physical(cube,refs,old,h,d,False) for h,d in worlds]
    bad = [physical(cube,refs,old,h,d,True) for h,d in worlds]
    assert distance(*good)==3 and distance(*bad)==2
    shared = bad[0].copy()
    shared[cube.width+1] = bad[1][cube.width+1]
    assert all(distance(shared,x)==1 for x in bad)
    return dict(states=cube.m*384**2,framesite=g[0],local_min=local_min,
                worlds=worlds,good=good,bad=bad,shared=shared)


def grade(key,packet):
    cube = Cube(*key)
    assert stamp(cube.turn())==packet["visible"]
    blocks = {}
    for j,col in enumerate(zip(*cube.x)):
        rel = tuple(M[I[col[0]]][v] for v in col)
        blocks.setdefault(rel,[]).append(j)
    assert sorted(blocks.values(),key=lambda v:(-len(v),v))==packet["blocks"]
    assert len(packet["plans"])==1+int(key[1])
    return [check(cube,plan) for plan in packet["plans"]]


def seal(mode,name,obj):
    blob = json.dumps(obj,sort_keys=True,separators=(",",":")).encode()+b"\n"
    path = HERE/name
    if mode=="record" and not path.exists():
        with path.open("xb") as fp:
            fp.write(blob)
    assert path.read_bytes()==blob
    return json.loads(blob),sha256(blob).hexdigest()


def run(mode):
    files = ("rule75.holo","hypercube75.py","reader75.py","construct75.py","panels75.py","transfer.md")
    pins = {k:sha256((HERE/k).read_bytes()).hexdigest() for k in files}
    assert pins["rule75.holo"]=="e8d8e7a8a2bac56802e0f882f8402292e8bd82a65c54781722586d067c8bf06c"
    parent = json.loads((HERE/"rule75.holo").read_bytes())["geometry"]["coordinates"]
    assert all(pins[f]==parent["inputs"]["here"][f] for f in files[2:5])
    # Reuse the already recovered bytes checked by run75. No new write.
    with receiver() as send:
        plans = [build(Cube(*key),send,parent["fit"]["words"]) for key in CASES]
    packet,h = seal(mode,"axes75.json",dict(sources=pins,rows=plans))
    rows = [grade(k,r) for k,r in zip(CASES,packet["rows"],strict=True)]
    _,digest = seal(mode,"witness75.json",dict(parent=h,rows=rows))
    for k,p,r in zip(CASES,plans,rows,strict=True):
        print(k,"sparse",p["rows"],"slice",p["slice"],"designs",len(r),
              "worlds",r[0]["states"],"distance",[(distance(*v["good"]),distance(*v["bad"])) for v in r])
    print(h,digest)


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
