"""Recombine a public menu and rank probes without calling either planner on them.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to seek a counterexample to an inherited decision procedure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite catalogue rewiring and inherited phase programs in software
"""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
from random import Random
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent/"choosing_procedures"
sys.path.insert(0,str(SRC))
from routing import (Builder,WORDS,check,cli,digest,ident,menu,open_record,pack,pair,
                     previous,restart,sample,wrap)
from plan_inquiry import measures
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PIN = "4f370cef0acbbf300ccdc2e7cef4398944d37990aee4f327161ad59039036075"
LEAN = "adeb74cfccc14dafae01eb114e3086ca88314ba92eee21db39a6cdf80e4c304e"
INPUTS = ("PROTOCOL.md","Challenge.lean","challenge.py","probe_trial.py","test_challenge.py")
COLUMNS = ("length","sources","partitions","peak","choice","gap","wait","commit","against","minority")
STRATEGY = "compass.active_challenge.v1"
SELECTION = "compass.active_choice.v1"


@lru_cache(None)
def certificate():
    src = (HERE/"Challenge.lean").read_text()
    skeleton,key = extract_locked_skeleton(src)
    check(digest(src.encode())==LEAN and skeleton.count("PROOF_SLOT:")==3 and
          verify_repair_preserves_lock(skeleton,src)[0],"Changed proof")
    vote = certify_lean_source(src,original_locked_source=skeleton)
    expected = [f"'SelfChallenge.{k}' does not depend on any axioms"
                for k in ("refute","inconclusive","rewire")]
    check(vote.passed and vote.status=="lean_kernel_verified" and vote.lock_sha256==key and
          vote.certificate_sha256==LEAN and vote.compiler_output.splitlines()==expected,
          "Kernel failure "+vote.compiler_output[:300])
    return dict(proof=LEAN,lock=key,status=vote.status,claims=expected)


def seal(kind,data):
    hashes = {k:digest((HERE/k).read_bytes()) for k in INPUTS}
    return wrap(kind,dict(inputs=hashes,proof=certificate(),data=data))


def load(name,kind,pin):
    raw = (HERE/name).read_bytes()
    data = open_record(raw,pin,kind)["data"]
    check(raw==seal(kind,data),"Source drift")
    return data


def save(name,data,write):
    raw = data if type(data) is bytes else pack(data)+b"\n"
    path = HERE/name
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"Replay mismatch "+name)
    print(name,len(raw),digest(raw),flush=True)


@lru_cache(None)
def lineage():
    parent,guard = restart(PIN)
    _,archive,patterns = previous()
    return parent,guard,archive,patterns


class Table:
    """All public scores for one original menu. No outcome queries."""
    def __init__(self,d,patterns):
        b = Builder(d,patterns)
        n = len(d.questions)
        check(len(b.allowed)==n and all(q[2]==1 for q in d.questions),"Ineligible addresses")
        self.partition = [tuple(v==q[3][0] for v in q[3]) for q in d.questions]
        check(all(len(set(q[3]))==2 for q in d.questions),"Nonbinary reply")
        a = np.zeros((n,3),dtype=np.int64)
        t = np.zeros((n,n,3),dtype=np.int64)
        for action,counts,_ in b.options(b.live,2,2):
            if len(action)==1:
                i, = action
                a[i] = t[i,i] = counts
            else:
                i,j = action
                t[i,j] = t[j,i] = counts
        _,same,agree = measures(d.roles,b.live)
        self.complete = t[:,:,1]-t[:,:,2]==same-agree
        w = np.asarray(WORDS)
        self.single = 4*(a@w[:,:3].T)
        self.joint = (t@w[:,:3].T)*(1 << (2-w[:,3]))

    def read(self,indices):
        u,v = zip(*combinations(indices,2))
        return (self.single[list(indices)].max(axis=0),
                self.joint[u,v].max(axis=0),bool(self.complete[u,v].any()))


@lru_cache(None)
def family():
    parent,guard,archive,patterns = lineage()
    alive = np.ones((len(WORDS),65,2),dtype=bool)
    original = sample(752000000,12)
    for d,ok in zip(original,parent["search"]["outcomes"],strict=True):
        check([Builder(d,patterns).build(p)["success"] for p in archive]==ok,"History drift")
        a,b,_ = Table(d,patterns).read(range(len(d.questions)))
        predicate = 16*b[:,None]>a[:,None]*np.arange(65)
        votes = np.stack([predicate,~predicate],axis=2).astype(int)
        alive &= np.asarray(ok)[votes]
    check(alive[guard],"Missing incumbent")
    return np.argwhere(alive)


def propose(seed,dimensions):
    worlds = pair(seed,*dimensions)
    rng = Random(33700000+seed)
    actions = []
    for side,w in enumerate(worlds):
        n = len(w.decks)
        for _ in range(24):
            indices = tuple(rng.randrange(n) for _ in range(rng.randint(3,n+2)))
            actions.append((side,indices))
    rng.shuffle(actions)
    return worlds,actions


def rewire(worlds,action):
    k,indices = action
    w = worlds[k]
    return replace(w,decks=tuple(w.decks[i] for i in indices),
                   prices=tuple(w.prices[i] for i in indices))


def describe(table,indices,guard,rivals):
    a,b,direct = table.read(indices)
    j,k,r = guard
    delta = int(16*b[j]-k*a[j])
    old = int(delta>0)^r
    ix,m,rev = rivals.T
    votes = (16*b[ix]>m*a[ix])^rev
    yes = int(votes.sum())
    no = len(votes)-yes
    parts = Counter(table.partition[i] for i in indices)
    features = (len(indices),len(set(indices)),len(parts),max(parts.values()),old,
                abs(delta),no,yes,yes if old==0 else no,min(no,yes))
    return features,votes,int(direct)


def pool(seed,dimensions):
    _,guard,_,patterns = lineage()
    worlds,actions = propose(seed,dimensions)
    tables = [Table(menu(w),patterns) for w in worlds]
    props = [describe(tables[k],indices,guard,family()) for k,indices in actions]
    return worlds,actions,props


def language():
    keys = list(product(range(len(COLUMNS)),(1,-1)))
    yield from ((a,) for a in keys)
    yield from ((a,b) for a in keys for b in keys if a[0]!=b[0])


def select(features,rule):
    return max(range(len(features)),key=lambda t:tuple(s*features[t][j] for j,s in rule))


def decisions(props,rank):
    x = [p[0] for p in props]
    return dict(learned=select(x,rank),first=0,minority=select(x,[(9,1)]),
                opposition=select(x,[(8,1)]),
                direct=next((i for i,(f,v,s) in enumerate(props) if s!=f[4]),0))


def evidence(prop,won):
    features,votes,_ = prop
    choice = features[4]
    failed = int(not won[choice] and won[choice^1])
    allowed = np.asarray(won,dtype=bool)[votes] if any(won) else np.ones(len(votes),bool)
    return failed,allowed


def transfers():
    for level,size in enumerate(((2,0),(6,7),(12,13))):
        for i in range(64):
            yield level,811010000+10000*level+i,size


def schedule(write,pin):
    data = load("strategy.holo",STRATEGY,pin)
    check(digest(data["parent"].encode())==PIN and data["family"]==family().tolist(),
          "Lost alternatives")
    rows = []
    for k,seed,size in transfers():
        worlds,actions,props = pool(seed,size)
        selected = decisions(props,data["ranking"])
        features = [p[0] for p in props]
        rows.append(dict(level=k,seed=seed,selected=selected,inputs=ident((actions,features)),
                    choices={a:actions[t] for a,t in selected.items()}))
    save("choices.holo",seal(SELECTION,dict(strategy=pin,rows=rows)),write)
