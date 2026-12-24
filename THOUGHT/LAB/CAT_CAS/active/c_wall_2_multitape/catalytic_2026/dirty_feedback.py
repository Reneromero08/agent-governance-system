"""Full-state and local tests of row-free dirty-controlled dispatch.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python3 -B dirty_feedback.py --check
MOONSHOT_BRANCH: dirty_feedback
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
Research-Gate: diagnostic proof replay and negative controls
CONSTRUCTION INPUTS: immutable S5 source, public dimensions, bank
VERIFICATION INPUTS: full trusted tape, original bank, group definition
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import runpy
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
sys.path.insert(0,str(CORE))
import core_wall2_harness as h

OUT = HERE/'dirty_inplace.json'


def need(ok, label):
    if not ok:
        raise ValueError(label)


def load(name):
    path = CORE/'candidates'/name
    need(not h.check_candidate_ast(path),'candidate guard')
    return SimpleNamespace(**runpy.run_path(str(path)))


f = load('cand_s5_feedback.py')
direct = load('cand_s5_temporal.py')
S = h.S5


def local():
    # Independently compose permutations, with no correction table in the oracle.
    need(f.tables(S) == f.LABELS, 'program constants')
    count = 0
    for side,direction,q,x,z in product(range(2),range(2),range(120),range(2),range(8)):
        g = ((S.gL0,S.gL1),(S.gR0,S.gR1))[side][x]
        perm = S.perms[g]
        if side != direction:
            perm = tuple(perm.index(i) for i in range(5))
        target = S.index[tuple(S.perms[q][perm[i]] for i in range(5))]
        post = target if side == direction else q
        expected_bit = x ^ (S.nlL,S.nlR)[side][post]
        # Use a one-element stack and relabel the outward side when checking
        # a return gate. The scan bit is relabeled by the same XOR.
        heads,bank = [q],[z]
        labels = f.LABELS[2*side:2*side+2]
        bit = f.column(heads,1,side^direction,x,bank,S.mul,labels,
                       ((S.nlL,S.nlR)[side],),'live',None)
        need((heads,bank,bit) == ([target],[z],expected_bit),'local inverse')
        count += 1
    return count


class Trace:
    def __init__(self):
        self.n = self.repair = self.changed = self.shifts = 0
        self.routes = set()
        self.witness = defaultdict(dict)
        self.seed = self.previous = None

    def restored(self,z):
        need(z == self.seed,'boundary restoration')

    def __call__(self,z,g,r,q,flip,rot):
        if self.previous is None:
            self.seed = z
        else:
            need(z == self.previous,'broken wire')
            self.changed += int(g != self.guess)
        self.guess = g
        self.previous = (1+2*(q&1)-z)%8 if flip else z
        self.shifts += flip
        self.n += 1
        self.repair += r
        self.routes.add((g,r))

    def close(self,depth,direction,x,key,y,z,r):
        need(z == self.previous,'final wire')
        self.previous = None
        e = x ^ y
        need(z == ((1-2*e)*self.seed + e + 2*r)%8,'net action')
        tag = (depth,direction,x,key,y,z)
        if depth <= 8:
            self.witness[tag][self.seed] = r


class Control:
    # Inspect return boundaries even on deliberate corruptions.
    def __init__(self,seed):
        self.seed = seed
        self.bad = 0

    def __call__(self,*args):
        pass

    def close(self,*args):
        pass

    def restored(self,z):
        self.bad += int(z != self.seed)


class Bank(list):
    # The candidate does not see this comparison or the saved reference.
    def __init__(self,seed):
        super().__init__([seed])
        self.seed = seed
        self.writes = self.changes = 0

    def __setitem__(self,i,value):
        self.writes += 1
        self.changes += int(value != self[i])
        super().__setitem__(i,value)


def instances(fresh):
    if not fresh:
        for w in range(1,9):
            for x in product(range(2), repeat=w):
                yield x,w
    else:
        rng = Random(705428)
        for w in (9,13,19,31):
            xs = [(0,)*w, (1,)*w, tuple(i%2 for i in range(w))]
            xs.extend(tuple(rng.randrange(2) for i in range(w)) for _ in range(5))
            for x in xs:
                yield x,w
                yield x,w+1


def census(fresh):
    stats = Counter()
    log = Trace()
    for x,t in instances(fresh):
        want = h.oracle_balanced_s5_pingpong(x,t)
        meter = h.SpaceMeter()
        for mode in ('plain','single','live','freeze','no_repair','forget'):
            for seed in (range(1) if mode == 'plain' else range(8)):
                bank = Bank(seed)
                watch = log if mode=='live' else Control(seed)
                got = f.evaluate(x,t,S,meter,bank,mode,watch)
                meter.assert_balanced()
                if mode in ('plain','single','live'):
                    need(got == want and bank[0] == seed and (mode=='live' or not watch.bad),mode)
                if mode == 'live':
                    stats['runs'] += 1
                    stats['closures'] += len(x)*(t+int(t%2==0))
                    stats['writes'] += bank.writes
                    stats['changes_to_bank'] += bank.changes
                elif mode in ('freeze','no_repair','forget'):
                    stats[mode+'_answer_errors'] += int(got != want)
                    stats[mode+'_bank_errors'] += int(bank[0] != seed)
                    stats[mode+'_internal_return_errors'] += int(watch.bad > 0)
    need(stats['writes'] == log.shifts + stats['closures'], 'live writes')
    need(stats['freeze_answer_errors'] and stats['no_repair_answer_errors'],'sham')
    need(stats['forget_bank_errors'] and not stats['forget_answer_errors'],'cleanup')
    need(log.n == 2*log.repair and len(log.routes) == 4, 'balanced corrections')
    key = max(log.witness,key=lambda tag:len(log.witness[tag]))
    stats.update(dispatches=log.n,corrections=log.repair,changes=log.changed,
                 reflections=log.shifts)
    return dict(counts=dict(stats),port=key,seed_to_label=sorted(log.witness[key].items()))


def harness(fn):
    data = h.evaluate_balanced_s5_solver(fn)
    need(data['verdict']=='PRUNED_NO_SUB_SQRT_SCALING','core decision')
    print('host peaks, bytes', [r.pop('tracemalloc_peak_bytes') for r in data['records']])
    return data


def main():
    need(sys.argv[1:] in (['--record'],['--check']), 'use --record or --check')
    files = [Path(p) for p in (__file__,h.__file__,f.__file__,direct.__file__)]
    data = dict(sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files})
    data.update(local=local(), small=census(False), fresh=census(True))
    print(data['small'],data['fresh'])
    data['live'] = harness(f.solve_balanced_s5_pingpong)
    for mode in ('single','plain'):
        data[mode] = harness(lambda x,t,s,m: f.evaluate(x,t,s,m,[0],mode))
    data['matched'] = harness(direct.evaluate)
    data['bare'] = harness(h._baseline_direct_s5)
    encoded = json.dumps(data,sort_keys=True,indent=2)+'\n'
    if sys.argv[1:] == ['--record']:
        with OUT.open('x',encoding='ascii') as fh:
            fh.write(encoded)
    else:
        need(OUT.read_text(encoding='ascii') == encoded,'receipt drift')


if __name__ == '__main__':
    main()
