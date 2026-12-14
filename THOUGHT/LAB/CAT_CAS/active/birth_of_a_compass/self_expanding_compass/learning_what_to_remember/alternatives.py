"""A pair of ordered devices with the same paid transcript and opposite requirements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from itertools import product
from sys import argv

from evidence import check,ident,seal,take,source
from inference import survey
from meter import World,meter
from panels import build

MODEL = 'b2d1ffd9481cc78476f1f5bf9e47d5e9fc3b0f39a49e20083b8f7c8a9108f793'


def realize(payoff,n):
    # Each failed pair gets two fixtures with opposite votes. Its two named
    # actions, and only those, erase the vote for that fixture pair.
    cells = list(product(range(n),repeat=2))
    want = [z for _ in cells for z in (0,1)]
    def column(index,side):
        return [2*k+int(bool(z) and (cell[side]!=index or payoff[cell]))
                for k,cell in enumerate(cells) for z in (0,1)]
    left,right = [[column(i,side) for i in range(n)] for side in (0,1)]
    w = World(left,want,right)
    check(all(w.review(i,j)==w.audit(i,j)==payoff[i,j] for i,j in cells),'Wrong realization')
    return w


def counterexample(mode):
    # The deployed twelfth instruction, on a fresh panel outside all scores.
    program = take('trials.holo',MODEL)['event']['code']
    n,seed,cap = 10,483501,36
    def simulate(w):
        ask,receipt = meter(n,seed,cap,w.review)
        path = survey(n,ask,cap,seed,program)
        return path,receipt()
    baseline = build('ring',n,seed)
    trace,loan = simulate(baseline)
    holes = [(i,[j for j in range(n) if not trace['measured'][i]>>j&1 and
                 trace['known'][i]>>j&1]) for i in range(n)]
    i,available = max(holes,key=lambda entry:len(entry[1]))
    check(len(available)>=2,'No two inferred bits in the same row')
    x,y = available[:2]
    alternatives = []
    for q in (x,y):
        payoff = {(a,b):baseline.review(a,b) for a,b in product(range(n),repeat=2)}
        payoff[i,x] = int(q==x)
        payoff[i,y] = int(q==y)
        w = realize(payoff,n)
        alternative,audit = simulate(w)
        check(trace==alternative and loan==audit,'Paid transcript differs')
        alternatives.append(dict(world=w.digest,selected=q,readings=[w.audit(i,x),w.audit(i,y)]))
    check(alternatives[0]['readings']==[True,False] and
          alternatives[1]['readings']==[False,True],'No conflict')
    print(i,x,y,loan['issued'],trace['derived'],loan['log'],flush=True)
    seal('alternatives.holo',mode,dict(model=MODEL,history=i,menu=[x,y],trial=loan,trace=trace,
                 alternatives=alternatives,n=n,seed=seed,cap=cap,source=source('alternatives.py')))


if __name__=='__main__':
    counterexample(argv[1])
