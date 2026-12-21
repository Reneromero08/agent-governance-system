"""Learn the demonstrated reach of an edit from the branches it actually opened.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_outlook.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing delayed credit for self-generated string programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline tasks on real file names, no hardware claim
"""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'self_expanding_compass'))
from geometry import import_policy, HERE, digest, pack, envelope, transition, open_record

PIN = '507bad0a2a15d4559827457b76631fc855d5a3ea8ad8d43e6826d9122cda652f'
KIND = 'compass.outlook.v1'
LIMIT = 40
ACTIONS = 10
CORE = import_policy((HERE/'pointer.holo').read_bytes(), PIN).core
ARMS = ('live','fifo','immediate','nearest','short','raw','rotate')


def describe(s, target):
    def overlap(a,b):
        return 2 * sum((Counter(a) & Counter(b)).values()) / max(1,len(a)+len(b))
    letters = overlap(s,target)
    pairs = overlap(list(zip(s,s[1:])),list(zip(target,target[1:])))
    similarity = 1. if s==target else (letters+pairs)/2
    length = max(1,len(s),len(target))
    common = lambda x,y: next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),
                              min(len(x),len(y))) / length
    vector = [letters,pairs,common(s,target),common(s[::-1],target[::-1]),
              len(s)/length,len(target)/length,overlap(s.lower(),target.lower()),
              sum(c.isalpha() for c in target)/max(1,len(target))]
    return similarity, vector


@torch.no_grad()
def embed(rows, raw):
    base = np.asarray(rows, dtype=np.float64)
    linear = np.column_stack([base,np.ones(len(rows))])
    if raw:
        return linear
    phase = torch.tensor(base * np.pi)
    z = torch.stack([torch.ones_like(phase), torch.exp(1j*phase), torch.exp(-1j*phase)],1)
    code, _ = CORE(z)
    values = torch.view_as_real(code[:,-1]).reshape(len(rows),-1).numpy()
    assert np.isfinite(values).all()
    return np.column_stack([linear,values.round(10)])


class Reader:
    def __init__(self, mode, saved=None):
        self.mode = mode
        self.fit = mode in ('live','short','raw','rotate')
        self.reuse = mode not in ('immediate','fifo')
        size = 9 if mode=='raw' else 25
        self.gram = np.eye(size)
        self.rhs = np.zeros(size)
        self.book = []
        if saved is not None:
            assert saved['core']==PIN and saved['mode']==mode
            self.gram = np.array(saved['gram'])
            self.rhs = np.array(saved['rhs'])
            self.book = saved['book']
            assert len(self.book)<=16 and self.export()==saved

    def export(self):
        return dict(mode=self.mode, core=PIN, gram=self.gram.tolist(),
                    rhs=self.rhs.tolist(), book=self.book[:])

    def weights(self):
        return np.linalg.solve(self.gram,self.rhs).round(10)

    def search(self,index,start,target,probe,training,mask=None,replace=None):
        assert start!=target
        weights = self.weights()
        raw = self.mode=='raw' or not self.fit
        states, route, parent, scores, vectors = [], [], [], [], []
        cache, known, expanded, actions = {}, {}, [], []
        pending = set()
        def add(s,path,p):
            if s in known:
                return known[s]
            k = len(states)
            known[s] = k
            states.append(s)
            route.append(path)
            parent.append(p)
            score, v = describe(s,target)
            scores.append(score)
            vectors.append(v)
            pending.add(k)
            return k

        def step(node,a):
            key = (node,a)
            if key not in cache:
                assert len(cache)<LIMIT
                state = probe(states[node],a)
                cache[key] = add(state,route[node]+[a],node)
                actions.append((node,a,cache[key]))
            return cache[key]

        add(start,[],-1)
        entries = [e for e in self.book if e['id']!=mask]
        if replace is not None:
            entries = [replace if e['id']==replace['id'] else e for e in entries]
        head = None
        if entries:
            def distance(e):
                return sum((a-b)**2 for a,b in zip(e['view'],vectors[0])), -e['id']
            head = min(entries,key=distance)
            node = 0
            for a in head['word']:
                node = step(node,a)
                if target in known or len(cache)==LIMIT:
                    break
        features = []
        def catch_up():
            if len(features)<len(states):
                features.extend(embed(vectors[len(features):],raw))

        while pending and target not in known and len(cache)<LIMIT:
            catch_up()
            def priority(k):
                if self.mode=='fifo':
                    return (0,-k)
                value = np.dot(features[k],weights) if self.fit else 0.
                return (round(scores[k]+max(0.,value),8),-k)
            i = max(pending,key=priority)
            pending.remove(i)
            expanded.append(i)
            for a in range(ACTIONS):
                step(i,a)
                if target in known or len(cache)==LIMIT:
                    break
        catch_up()

        # Back up attained similarities only via measured first-discovery edges.
        best = scores[:]
        witness = list(range(len(states)))
        for j in reversed(range(1,len(states))):
            p = parent[j]
            k = j if self.mode=='short' else witness[j]
            if scores[k] > best[p]:
                best[p], witness[p] = scores[k], k
        credit = [best[i]-scores[i] for i in expanded]
        if training and self.fit and expanded:
            labels = credit[1:]+credit[:1] if self.mode=='rotate' else credit
            f = np.stack([features[i] for i in expanded])
            self.gram = self.gram + f.T@f
            self.rhs = self.rhs + f.T@np.array(labels)
        hit = target in known
        learned = None
        if training and self.reuse:
            updated = self.weights()
            def retention(k):
                value = np.dot(features[k],updated) if self.fit else 0.
                return (round(scores[k]+max(0.,value),8),-k)
            if len(states)>1:
                chosen = known[target] if hit else max(range(1,len(states)),key=retention)
                learned = dict(id=index,view=vectors[0],word=route[chosen])
                self.book = (self.book+[learned])[-16:]

        return dict(hit=hit, calls=len(cache), path=route[known[target]] if hit else [],
                    prior=head and head['id'], stored=learned, expanded=expanded,
                    actions=actions, parents=parent, similarity=scores, witness=witness,
                    credit=credit, nodes=len(states), embeddings=0 if raw else len(states))


def seal(reader, history):
    return envelope(KIND,reader.export(),history,
                    'rank unexpanded edited strings and propose one learned edit program')


def reopen(raw, pin):
    state = open_record(raw,pin,KIND)
    return Reader('live',state)
