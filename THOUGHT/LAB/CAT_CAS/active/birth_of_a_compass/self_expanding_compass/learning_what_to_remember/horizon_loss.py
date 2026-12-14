"""Post-score localization of conditional failures using the exact search volume bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_horizon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to change how the next probe is chosen
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from sys import argv
from evidence import check,source,take,seal
from horizon_audit import volume

PIN = 'ba9e835d9ede36bf4a28c363510619d6579b8275ece6517fcd0fbfdd121377c0'


def main(mode):
    score = take('score24.holo',PIN)
    stats = [[0]*8 for _ in range(2)]
    records = []
    for device in score['records']:
        groups = {}
        for s,d,r in device['family']:
            label = s if s.bit_count()<=2 else 0
            groups[label] = max(groups.get(label,-1),r)
        for b in device['trials']:
            k = b['k']
            count = sum(volume(k,r) for r in groups.values())
            over = int(count>1<<k)
            row = stats[over]
            x,y,z,_,oracle,_ = b['results']
            check(not over or (not any(o[0] for o in b['results']) and
                  (b['limit'] is None or not b['limit'][0])),'Bound violated')
            for i,v in enumerate([1,x[1],y[1],z[1],oracle[1],int(b['limit'] is not None),
                                  b['limit'][0] if b['limit'] else 0,oracle[0]]):
                row[i] += v
            records.append((device['seed'],k,count,over,z[1]-x[1]))
    print('fit and over capacity',stats,flush=True)
    seal('loss24.holo',mode,dict(source=PIN,summary=stats,records=records,
         inputs=source('horizon_loss.py','horizon_audit.py')))


if __name__=='__main__':
    main(argv[1])
