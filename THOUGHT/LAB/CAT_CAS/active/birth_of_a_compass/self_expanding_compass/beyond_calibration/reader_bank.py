"""Compose earlier sign products, calibration constraints and menu search using public inputs only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct intermediate questions and preserve alternative continuations on unseen inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from dataclasses import replace
from functools import lru_cache
from itertools import combinations,product
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/"changing_the_menu"
sys.path.insert(0,str(OLD))
from memory_menu import reopen as restore
from menu_shapes import check,digest,ident,inputs,prior,start
from menu_operations import content,inherit,match,prepare
from search_menu import PROGRAMS as MENU,decoder
from simple_pair import shortcut
from width_source import LAWS,cells
from prior_menus import ALL,ODD,acquire,fastmenu
from switch_width import circuit,run_gate
from project_signs import words_for

PARENT = "2f7c78cc1b7f824394b3227c97862962b6f090b5966285d0438a47a8d8d3d0e1"
ORDERS = (1,2,3,4,6,10)
ARMS = ("learned","parent","pair","short","unfiltered","random","unguarded","linear")


@lru_cache(None)
def previous():
    return restore(PARENT)


@lru_cache(None)
def programs():
    laws = prior()[1][0]["laws"]
    subsets = [t for n in range(len(laws)+1) for t in combinations(laws,n)]
    return list(product(ORDERS,subsets,(False,True)))


def indices(m):
    return [i for i in range(10) if m>>i&1]


def compose(w,masks,verify=False):
    src = fastmenu(w).questions
    raw = words_for(w)
    built,log = [],[]
    rng = Random(ident([masks,w.decks]))
    count = 0
    for mask in masks:
        use = indices(mask)
        check(1<=mask<1024,"Unsupported product")
        t = src[use[0]][1]
        output = []
        for j,x in enumerate(raw):
            bit = (x&mask).bit_count()%2
            deck = ODD[t] if bit else ALL^ODD[t]
            if verify:
                readings = [acquire(w.decks[i][j],src[i][1],rng.getrandbits(128)) for i in use]
                actual = acquire(deck,t,rng.getrandbits(128))
                check(sum(v<0 for v,_ in readings)%2==bit==int(actual[0]<0),"Product drift")
                count += len(use)
                log.append((readings,actual))
            output.append(deck)
        built.append(tuple(output))
    z = replace(w,decks=tuple(built),prices=(1,)*len(built))
    return z,dict(inputs=count,checks=len(log),trace=ident(log)) if verify else None


def abstain(reason,**kw):
    return dict(kind="defer",anchor=None,reason=reason,**kw)


def plan(x):
    # Keep provenance separate from a circuit's executable fields.
    return {k:x[k] for k in ("kind","question","action","bank") if k in x and x[k] is not None}


def realize(w,p,verify=False):
    if p["kind"]=="defer":
        return None,dict(reason=p["reason"])
    if p["kind"]=="append":
        q = p["question"]
        compiled = circuit(q)
        for x in words_for(w):
            sig = sum((x>>i&1)<<j for j,i in enumerate(q["support"]))
            if run_gate(compiled,sig) is None:
                return None,dict(reason="outside_table")
    work = {}
    if "bank" in p:
        w,cost = compose(w,p["bank"],verify)
        if verify:
            work["bank"] = cost
        if any(len(set(c))!=2 for c in w.decks):
            return None,dict(work,reason="constant_intermediate")
    z,cost = prepare(w,p,verify)
    if verify:
        work["menu"] = cost
    if any(len(set(c))!=2 for c in z.decks):
        return None,dict(work,reason="constant_output")
    return z,work


def analytic(w):
    # Strong direct control. Compute the orthogonal complement of all
    # within-cell differences by elimination over the two-element field.
    words = words_for(w)
    first,rows = {},{}
    for name,word in zip(w.roles,words,strict=True):
        delta = first.setdefault(name,word)^word
        while delta:
            h = delta.bit_length()-1
            if h not in rows:
                rows[h] = delta
                break
            delta ^= rows[h]
    free = [i for i in range(10) if i not in rows]
    if len(free)!=2:
        return abstain("dimension",dimension=len(free))
    basis = []
    for i in free:
        u = 1<<i
        for h,r in sorted(rows.items()):
            u |= ((r&u).bit_count()%2)<<h
        basis.append(u)
    z,_ = compose(w,basis)
    if any(len(set(c))!=2 for c in z.decks):
        return abstain("constant")
    return dict(shortcut(z),bank=basis,dimension=2)


class Search:
    def __init__(self,w):
        self.w = w
        self.key = int(ident(vars(w))[:16],16)
        index,self.anchors = previous()[1]
        self.op,self.revised = MENU[index]
        self.memo = {}
        self.table = []
        self.laws = prior()[1][0]["laws"]

    def propose(self,bank):
        if len(bank)<2:
            return abstain("few")
        if len(bank)>10:
            return abstain("overflow")
        key = tuple(bank)
        if key not in self.memo:
            w,_ = compose(self.w,bank)
            result = decoder(match(w,self.key,content(w),self.op,self.anchors),self.revised)
            if result["kind"]=="defer":
                result["reason"] = "unmatched"
            self.memo[key] = dict(result,bank=bank)
        return self.memo[key]

    def parent(self):
        old = inherit(self.w,self.key)
        if old["kind"]=="append":
            return old
        result = decoder(match(self.w,self.key,content(self.w),self.op,self.anchors),self.revised)
        if result["kind"]=="defer":
            result["reason"] = "unmatched"
        return dict(result,parent_bill=old["bill"])

    def enumerate(self):
        # Exact bit sets for the three inherited equations. Keep all
        # masks in the record even when a calibration cut coincides.
        if self.table:
            return
        words = words_for(self.w)
        bins = cells(self.w)
        constraints = []
        for j in self.laws:
            name,kind = LAWS[j]
            sets = [sum(1<<i for i in g) for g in bins[name]]
            constraints.append((j,kind,sets))
        full = (1<<len(words))-1
        for m in sorted(range(1,1024),key=int.bit_count):
            value = sum(((x&m).bit_count()%2)<<i for i,x in enumerate(words))
            key = value^full if value&1 else value
            ok = 0
            for j,kind,sets in constraints:
                if kind=="balanced":
                    yes = all((key&x).bit_count()*2==x.bit_count() for x in sets)
                else:
                    yes = all((key&x) in (0,x) for x in sets)
                ok |= int(yes)<<j
            self.table.append((m,key,ok))

    def try_program(self,instruction,random=False):
        self.enumerate()
        limit,laws,veto = instruction
        required = sum(1<<j for j in laws)
        families = {}
        cost = 0
        for m,key,ok in self.table:
            if m.bit_count()>limit:
                break
            cost += 1
            if key and (ok&required)==required:
                families.setdefault(key,[]).append(m)
        candidates = list(families.values())
        duplicates = sum(len(a)-1 for a in candidates)
        if random:
            rng = Random(self.key+90210)
            pool = [m for m,key,_ in self.table[:cost] if key]
            bank = rng.sample(pool,min(len(pool),10))
            result = self.propose(bank)
        elif veto and duplicates:
            result = abstain("ambiguous")
        else:
            result = self.propose([a[0] for a in candidates])
        return dict(result,products=cost,aliases=duplicates,distinct=len(candidates))

    def arms(self,index):
        active = programs()[index]
        order,laws,veto = active
        direct = shortcut(self.w)
        if direct["kind"]=="defer":
            direct["reason"] = "no_pair"
        return dict(learned=self.try_program(active),parent=self.parent(),pair=direct,
                    short=self.try_program((2,laws,veto)),
                    unfiltered=self.try_program((order,(),veto)),
                    random=self.try_program(active,True),
                    unguarded=self.try_program((order,laws,False)),linear=analytic(self.w))
