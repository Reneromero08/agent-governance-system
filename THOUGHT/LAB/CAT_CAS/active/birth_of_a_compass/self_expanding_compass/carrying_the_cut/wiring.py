"""Public wiring and query order, separated from all solvers and scores.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse a learned search on Q57 while carrying all compatible minimum cuts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public unit graphs in software with a supplied interpretation of the wiring
"""
import ast
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent/"joint_capacity"
Q57 = ROOT.parents[4]/"FORMULA/active/v2_3/q57_mera_holography"
CONSTRUCT = Q57/"scripts/refute_q57_graph.py"
GRAPH_PIN = "7ceac4974526e52e885ec71c81bcace3726e3113fb60bdb5cb2603eaa2bc1e77"
ARCHIVE_PIN = "a914aee54261a676d60d4f2c583a1cb6a11c8f3b6d40d606ad9ae0cf72557815"
ORIGINAL_PIN = "922d345d55de93c7472cf31ae975ed7f58cd067d6a52f90e83606bef23789353"
WEIGHTS = "c88197d7d4a411a1b18dc8cffc4c7f04fb87c28b42b96e7e97da4ccb80227e5d"
RECEIPT = "59f7f10522b8b073cb3dbdef24978b9d178840669e59387dd4930e79b274acad"
FACTORIES = dict(primary="make_mera_primary",diag="make_mera_disentangler",
                 standard="make_standard_feistel")


def require(ok,message):
    if not ok:
        raise ValueError(message)


def pinned(path,pin):
    data = path.read_bytes()
    require(sha256(data).hexdigest()==pin,"Damaged input "+path.name)
    return data


def constructors(path,pin,names):
    # Load only these three pure function definitions from the pinned file.
    tree = ast.parse(pinned(path,pin))
    definitions = [node for node in tree.body
                   if isinstance(node,ast.FunctionDef) and node.name in names.values()]
    require(len(definitions)==3,"Missing constructors")
    scope = {}
    source = "from __future__ import annotations\nimport math\n"
    exec(source+"\n".join(map(ast.unparse,definitions)),scope)
    return {tag:scope[name] for tag,name in names.items()}


@lru_cache(None)
def graph(kind,n,r):
    return constructors(CONSTRUCT,GRAPH_PIN,FACTORIES)[kind](n,r)


HALF = (4,8,12,16,24,32)
GRID = (2,)+HALF
BIG = (4,8,16,32,48,64)
SWEEPS = [
    ("primary",32,2,"n32_r_small_2",(2,4,8,12,16)),
    ("primary",64,2,"n64_r_small_2_c1_grid",HALF),
    ("primary",64,2,"n64_r_small_2_all7",GRID),
    ("primary",64,6,"n64_r_full_6",GRID),
    ("primary",128,2,"n128_r_small_2",BIG),
    ("primary",128,7,"n128_r_full_7",BIG),
    ("diag",64,2,"n64_r_small_2_c1_grid",HALF),
    ("diag",64,6,"n64_r_full_6",GRID),
    ("diag",128,2,"n128_r_small_2",BIG),
    ("diag",128,7,"n128_r_full_7",BIG),
    ("standard",64,2,"n64_r_small_2",GRID),
    ("standard",128,2,"n128_r_small_2",BIG),
]
SHUFFLES = [("primary",64,2),("primary",64,6),("diag",64,2),
            ("diag",64,6),("primary",128,2),("primary",128,7)]


def groups():
    for kind,n,r,tag,lengths in SWEEPS:
        for length in lengths:
            yield (kind,n,r),tag,length,[tuple(sorted((off+j)%n for j in range(length)))
                                         for off in range(n)]
    for seed,(kind,n,r) in enumerate(SHUFFLES,20261208):
        rng = Random(seed)
        samples = []
        for _ in range(20):
            sites = list(range(n))
            rng.shuffle(sites)
            samples.append(tuple(sorted(sites[:n//2])))
        yield (kind,n,r),f"wire_shuffled_{kind}_n{n}_r{r}",None,samples


def queries():
    seen = {}
    count = 0
    for key,tag,length,rows in groups():
        for sites in rows:
            count += 1
            seen.setdefault((key,sites),"shuffle" if length is None else "shift")
    require(count==6680 and len(seen)==6296,"Unexpected population")
    return seen


def translate(g,sites):
    nv,boundary,edges = g
    start = {boundary[j] for j in sites}
    end = set(boundary.values())-start
    fixed,inside,enter,leave = [],[],[],[]
    for eid,(u,v,cap) in enumerate(edges):
        require(cap==1 and u!=v,"Expected unit edges without loops")
        for a,b,s in ((u,v,1),(v,u,-1)):
            if a in end or b in start:
                continue
            leg = (a,b,eid,s)
            if a in start:
                (fixed if b in end else enter).append(leg)
            else:
                (leave if b in end else inside).append(leg)
    departs = [[] for _ in range(nv)]
    for i,(a,*_) in enumerate(inside+leave):
        departs[a].append(i)
    jobs = [([i] if i<len(inside) else [])+departs[b]
            for i,(_,b,*_) in enumerate(inside+enter)]
    return jobs,(fixed,inside,enter,leave)


def extract(legs,chosen):
    fixed,inside,enter,leave = legs
    k = len(inside)
    used = set(chosen.values())
    require(len(used)==len(chosen) and all(i in chosen and i in used for i in range(k)),
            "Partial or duplicated leg")
    live = [v for i,v in enumerate(inside) if chosen[i]!=i]
    live.extend(v for i,v in enumerate(enter,k) if i in chosen)
    live.extend(v for i,v in enumerate(leave,k) if i in used)
    signed = {}
    for a,b,eid,s in fixed+live:
        signed[eid] = signed.get(eid,0)+s
    require(all(abs(v)<=1 for v in signed.values()),"Overflow")
    return [hex(sum(1<<e for e,x in signed.items() if x==s)) for s in (1,-1)]
