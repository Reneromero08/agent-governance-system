"""Teach a shift program with a static two-dial family and the earlier sensors.

FRAME: bridge
CONSTRUCTION INPUTS: recovered parity sensor, earlier XOR learner and fresh small dials
VERIFICATION INPUTS: stable shifts, novel clocks and supplied membership checks
CARRIER: catalytic_tape
REPRO: python -B run_turns.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
"""
from random import Random
from evidence import check
from joint_changes import Table
from build_query import response
from turn_program import grow,initial,add


def fit(reader):
    rng = Random(36024498)
    rows = []
    scores = [[0,0] for _ in range(64)]
    for width in range(3,7):
        m = 1<<width
        for i in range(4):
            a,b = [rng.randrange(1,m,2) for _ in range(2)]
            j = rng.randrange(m)
            sensor = rng.randrange(m//2,m)
            labels = [response(reader,sensor,2,(a*x+b*y+j)%m)
                      for y in range(m) for x in range(m)]
            t = Table(2*width,labels,list(range(m*m)))
            start,model = initial(reader,t,width)
            outcomes = {}
            tested = {}
            checks = 0
            def valid(move):
                nonlocal checks
                if move not in tested:
                    for z,old in enumerate(labels):
                        checks += 1
                        x,y = add((z%m,z//m),move,(m,m))
                        if labels[y*m+x]!=old:
                            tested[move] = False
                            break
                    else:
                        tested[move] = True
                return tested[move]
            if start and valid(start):
                for code,score in enumerate(scores):
                    item = grow([code],(m,m),start,valid)
                    score[0] -= item['size']
                    score[1] += item['calls']
                    outcomes[code] = item
            rows.append(dict(width=width,draw=i,parameters=[a,b,j,sensor],model=model,start=start,
                             judgments=[[list(p),v] for p,v in tested.items()],
                             comparisons=checks,outcomes=outcomes))
    best = min(range(len(scores)),key=lambda i:scores[i])
    ties = [c for c,s in enumerate(scores) if s==scores[best]]
    check(scores[best][0]<0,'No inherited joint movement')
    for r in rows:
        choices = r.pop('outcomes')
        r['chosen'] = choices.get(best)
    print('fit',best,'ties',ties,'score',scores[best],'initialized',
          sum(r['chosen'] is not None for r in rows),'checks',sum(r['comparisons'] for r in rows),
          flush=True)
    return [best],dict(examples=rows,scores=scores,ties=ties)
