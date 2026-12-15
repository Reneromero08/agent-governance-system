"""Post-score only. Count the remaining physical ambiguities and search failures separately.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase
"""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
import sys
import numpy as np
from source63 import fetch,seal,hashes,require
from audit63 import follow
from control63 import problems,digest


@lru_cache(None)
def sparse_table(n,k):
    # Direct subset enumeration independent of the affine generator.
    subsets = [sum(1<<i for i in t) for d in range(k+1) for t in combinations(range(n),d)]
    x = np.array(subsets,dtype=np.int32)
    return x,np.array([((x>>i)&1) for i in range(n)],dtype=np.uint16)


def census(n,info,c):
    wire,m,k,y = info
    table,bits = sparse_table(n,k)
    value = np.zeros(len(table),dtype=np.uint16)
    for i in range(n):
        col = sum(1<<j for j,mask in enumerate(wire[:m]) if mask>>i&1)
        if col:
            value ^= bits[i]*col
            c["xor_terms"] += len(table)
    c["subsets"] += len(table)
    return table[value==y].tolist()


def residue(w,q):
    i,j,k = q
    return (((w>>i)&1)+((w>>j)&1)+2*((w>>k)&1))%4


def exact(W,deck,c):
    # After the first pulse, folding the angle to the first contact
    # reveals precisely the difference in Z/4 at every step.
    values = [[residue(w,q) for w in W] for q in deck]
    c["forms"] += len(W)*len(deck)
    for j,ref in enumerate(values):
        c["anchors"] += 1
        bins = []
        for column in values:
            buck = [0]*4
            for t,(a,b) in enumerate(zip(column,ref)):
                buck[(a-b)%4] |= 1<<t
            bins.append(buck)
            c["delta"] += len(W)
        @lru_cache(None)
        def solve(mask,left):
            c["nodes"] += 1
            if mask.bit_count()==1:
                return [W[mask.bit_length()-1]]
            if not left or mask.bit_count()>4**left:
                return None
            for i,parts in enumerate(bins):
                c["splits"] += 1
                pieces = [(d,b&mask) for d,b in enumerate(parts) if b&mask]
                if len(pieces)<2 or any(chunk.bit_count()>4**(left-1) for _,chunk in pieces):
                    continue
                children = {}
                for key,v in sorted(pieces,key=lambda r:-r[1].bit_count()):
                    sub = solve(v,left-1)
                    if sub is None:
                        break
                    children[str(key)] = sub
                else:
                    return [i,children]
            return None
        answer = solve((1<<len(W))-1,3)
        if answer:
            for w in W:
                current = answer
                used = {j}
                while len(current)==2:
                    k,answers = current
                    require(k not in used,"repeat")
                    used.add(k)
                    relative = (4*(residue(w,deck[k])-residue(w,deck[j]))-1)%16
                    observed = min(relative,16-relative)
                    current = answers[str([1,3,7,5].index(observed))]
                    c["witness_labels"] += 1
                require(current==[w] and len(used)<=4,"witness")
            return [j,answer]
    return None


def analyze(mode):
    report,source = fetch("results63")
    plans,s = fetch("trees63")
    choices,key = fetch("choices63")
    require(report["source"]==s and plans["choices"]==key,"chain")
    outcomes = defaultdict(Counter)
    units = defaultdict(Counter)
    examples = []
    for i,(case,row,packet,ch) in enumerate(zip(problems(),report["records"],
                                               plans["records"],choices["records"],strict=True)):
        name,n,W,deck,d,bill,info = case
        require(ch[1]==digest(case),"input")
        c = units[name]
        o = outcomes[name]
        if name in ("new20","new21","old"):
            require(sorted(census(n,info,c))==W,"incomplete family")
        scores = row[3]
        win = scores["learn"]["solved"]
        o.update(both=int(win and scores["sign"]["solved"]),
                 rescued=int(not win and scores["reorder"]["solved"]),
                 lost=int(win and not scores["reorder"]["solved"]))
        if win and scores["sign"]["solved"]:
            o.update(matched_readings=scores["learn"]["reads"],matched_signs=scores["sign"]["reads"],
                     matched_worlds=len(W))
        if name in ("ports","whole") and win:
            # Opposite hardware ordering at negative handedness.
            for w in W:
                y,seq = follow(packet["learn"][3],deck,w,18,d,0.511,-1,wrong=True)
                require(y==w^65535,"complement")
                c["mirror_reads"] += len(seq)
                o["mirrored"] += 1
        if name=="silent":
            delta = min((a^b for a,b in combinations(W,2)),key=lambda x:(x.bit_count(),x))
            visible = sum(any(delta>>t&1 for t in q) for q in deck)
            o.update(no_contact=int(visible==0),single=int(delta.bit_count()==1))
        if win:
            o["certified"] += 1
            continue
        if len(W)>4**(d-1):
            o["capacity"] += 1
            continue
        if ch[3][14]:
            words = {}
            for w in W:
                diffs = tuple((residue(w,q)-residue(w,deck[0]))%4 for q in deck)
                c["alias_forms"] += 2*len(deck)
                if diffs in words:
                    examples.append([i,"alias",w,words[diffs]])
                    break
                words[diffs] = w
            else:
                raise ValueError("missing witness")
            o["alias"] += 1
            continue
        require(d==4,"horizon")
        tree = exact(W,deck,c)
        o["search" if tree else "menu"] += 1
        examples.append([i,"exhaustive",len(W),tree])
    for name,o in outcomes.items():
        print(name,dict(o),dict(units[name]))
    seal("diagnosis63",dict(results=source,source=hashes("diagnosis63.py"),outcomes=outcomes,
                            units=units,examples=examples),mode)


if __name__=="__main__":
    analyze(sys.argv[1])
