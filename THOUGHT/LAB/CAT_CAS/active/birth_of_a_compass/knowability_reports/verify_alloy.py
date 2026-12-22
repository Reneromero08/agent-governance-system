"""Counterfactual access and exact privileged planning after action sealing.

FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_alloy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning to preserve distinctions during construction of a new probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads
"""
from functools import lru_cache
from itertools import combinations
from math import comb

from alloy import ROOT, PEOPLE, MODES, choose


class Audit:
    def __init__(self,signals):
        self.signals = signals
        self.tests = {}
        for u,v,w in combinations(range(9),3):
            self.tests[u,v,w] = sum(
                (sum(row[u:v])*(w-v)>sum(row[v:w])*(v-u))<<i
                for i,row in enumerate(signals))

    def column(self,e,a):
        v = a+1
        bounds = [0]+[x+1 for x in e]+[8]
        j = bounds.index(v)
        return self.tests[tuple(bounds[j-1:j+2])]

    def exposed(self,e,i,j):
        cuts = [0]+[v+1 for v in e]+[8]
        return any(((self.tests[triple]>>i)^(self.tests[triple]>>j))&1
                   for triple in combinations(cuts,3))

    def ceiling(self):
        @lru_cache(None)
        def visit(g,e):
            if g.bit_count()<2:
                return 0
            if not e:
                return comb(g.bit_count(),2)
            opt = comb(g.bit_count(),2)
            for a in e:
                col = self.column(e,a)
                left = g & col
                nxt = tuple(v for v in e if v!=a)
                opt = min(opt,visit(left,nxt)+visit(g^left,nxt))
                if opt==0:
                    break
            return opt
        regret = visit((1<<24)-1,ROOT)
        return regret,visit.cache_info().currsize

    def trace(self,log,mode,weights):
        # Regenerate each action using the recorded bits only.
        source = iter(log)
        nodes = {}
        output = []
        refs = 0
        shots = 0
        def check(g,e):
            nonlocal refs,shots
            if len(g)<=1 or not e:
                output.append(g)
                return
            rows,cols,masks,a = next(source)
            assert tuple(rows)==g and tuple(cols)==e and a in e
            assert choose(mode,weights.get(mode),g,e,tuple(masks))==a
            active = sum(1<<i for i in g)
            assert [self.column(e,v)&active for v in e]==masks
            refs += len(g)**2*len(e)
            shots += len(g)
            col = self.column(e,a)
            child = tuple(tuple(i for i in g if (col>>i)&1==b) for b in (0,1))
            nodes[g,e] = (a,child)
            for h in child:
                check(h,tuple(v for v in e if v!=a))
        check(PEOPLE, ROOT)
        assert next(source,None) is None
        assert sorted(i for g in output for i in g)==list(PEOPLE)
        return dict(pairs=sum(comb(len(g),2) for g in output),
                    unique=sum(len(g)==1 for g in output),shots=shots,
                    reference_bits=refs,nodes=len(nodes)),nodes

    def links(self,nodes,weights):
        links = {}
        matches = 0
        for (g,e),(a,parts) in nodes.items():
            # A final fusion has no successor even when both leaves are ambiguous.
            if len(e)<2 or min(map(len,parts))<2:
                continue
            nxt = tuple(v for v in e if v!=a)
            next_moves = [nodes[h,nxt][0] for h in parts]
            if next_moves[0]==next_moves[1]:
                continue
            active = sum(1<<i for i in g)
            cols = tuple(self.column(e,v)&active for v in e)
            equivalents = [v for v in e if v!=a and self.column(e,v)&active==self.column(e,a)&active]
            if not equivalents:
                continue
            matches += 1
            for h,b in zip(parts,next_moves):
                if abs(e.index(a)-e.index(b))!=1:
                    continue
                for i,j in combinations(h,2):
                    def separates(edge_set,edge):
                        mask = self.column(edge_set,edge)
                        return ((mask>>i)^(mask>>j))&1
                    if not separates(nxt,b):
                        continue
                    if any(separates(e,v) for v in e if abs(e.index(a)-e.index(v))>1):
                        continue
                    # All arbitrary remaining programs first differ on a comparison
                    # of two adjacent unions. Every such triple is achievable.
                    survive = [v for v in e if separates(e,v) or self.exposed(
                        tuple(u for u in e if u!=v),i,j)]
                    losses = sorted(set(equivalents)-set(survive))
                    if not losses:
                        continue
                    assert a in survive
                    links[g,e,h] = dict(group=list(g),edges=list(e),action=a,child=list(h),
                        follow=b,pair=[i,j],lost=losses,preserved=survive,
                        same=[m for m in MODES[1:] if choose(m,weights.get(m),g,e,cols)==a])
                    break

        def depth(g,e,h):
            a = nodes[g,e][0]
            nxt = tuple(v for v in e if v!=a)
            return 1+max((depth(*k) for k in links if k[:2]==(h,nxt)),default=0)
        for k,record in links.items():
            record['depth'] = depth(*k)
        return dict(matches=matches,links=list(links.values()),
                    depth=max((x['depth'] for x in links.values()),default=0))


def verify(panel,logs,weights):
    judge = Audit(panel)
    scores = {}
    for mode in MODES:
        scores[mode],nodes = judge.trace(logs[mode],mode,weights)
        if mode=='live':
            witness = judge.links(nodes,weights)
    low,states = judge.ceiling()
    assert all(s['pairs']>=low for s in scores.values())
    return dict(optimum=low,dp_states=states,scores=scores,**witness)


def same_labels(original,reverse):
    def normalize(log,flip):
        def name(i):
            return 23-i if flip else i
        out = []
        for g,e,cols,a in log:
            rebuilt = [sum(1<<name(i) for i in g if (col>>i)&1) for col in cols]
            out.append([sorted(name(i) for i in g),e,rebuilt,a])
        return out
    return normalize(original,False)==normalize(reverse,True)
