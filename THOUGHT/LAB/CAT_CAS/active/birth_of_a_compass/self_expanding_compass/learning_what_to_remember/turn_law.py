"""After the frozen transfer, audit the rule with algebra and an independent bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_turns.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
"""
from sys import argv
from evidence import check,source,take,seal
from turn_cold import MODEL
from verify_reader import theorem

LAW = 'c6ad4ec98b434dadf8ae85777246a05ba35322f6b74c3cb82af54b9c011dc7be'
PANEL = '3b7a81079523a6b18309cd60f1073ec4eb1da8abebb65b9af7252b96cb412443'


def main(mode):
    data = take('turns36.holo',PANEL)
    check(data['reader']==MODEL,'Different model')
    proof,lock = theorem('CyclicShift',LAW,['liftPair','orbit','broken'],
                         ('3*u+a*v','2*u+a*v'))
    costs = []
    for r in data['wide']:
        t,k = r['t'],r['k']
        a,c,b = r['params']
        m = 1<<t
        n = m<<k
        x,y = r['plan']['generator']
        check((x>>k)%m==(-a*y)%m and x%(1<<k)==0 and
              (b*x>>k)%m==(-a*y)%m,'Distinguishable')
        if b==1:
            # y=1 makes all dial values distinct. For each one,
            # the low bits and the displayed ports force x uniquely.
            check(y==1 and r['plan']['size']==m and
                  t-1<=r['plan']['calls']<=2*(t-1),'Incorrect scaling')
        else:
            check(b==3 and x==n//2 and y==m//2 and r['plan']['size']==2
                  and r['plan']['calls']==2,'Failed stop')
        if 'trace' in r['plan']:
            for size,proposals in r['plan']['trace']:
                for (dx,dy),result in proposals:
                    if result in ('visible','grow'):
                        check((result=='grow')==all((v*dx+(a*dy<<k))%n==0 for v in (1,b)),
                              'Changed feedback')
        costs.append([t,k,r['plan']['calls']])
    print('checked',len(costs),proof['status'],flush=True)
    seal('lift36.holo',mode,dict(panel=PANEL,proof=proof,lock=lock,costs=costs,
         inputs=source('turn_law.py','turn_cold.py','verify_reader.py')))


if __name__=='__main__':
    main(argv[1])
