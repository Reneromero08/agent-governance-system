"""Independent pooled read, literal calibration orbits and the retained mutation suite.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_turns.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
"""
from sys import argv
from unittest.mock import patch
from evidence import source,seal,take,ident,check
from joint_cold import latest as previous,MODEL as PARENT
import support_cold
from horizon_writer import programs,response,banks,recover
from extend_writer import decode,projection,widen,live
from turn_fit import fit

MODEL = 'fef79f11e98b03d2471ba0ceee03233ebf0486578ca441d77bd73293ee9439a3'
TRAIN = '994e7bcbae04e1ca41145a69d3db462150297fbb264d418f921e4b25bc803f81'


def readrows(net,stage):
    check(stage==36,'Unsupported stage')
    views = banks(37)
    base = widen(projection(net))
    diff = (response(net,views)-response(base,views))*3/live.UNIT
    raw = diff.view(-1,64).tolist()
    return raw[:13]+[[(a+b)/2 for a,b in zip(raw[13],raw[14],strict=True)]]


def latest():
    item = take('reader36.holo',MODEL)
    check(item['stage']==36 and item['origin']==PARENT and item['views']==2
          and ident(item['weights'])==item['state'],'Bad packet')
    net = recover(item['weights'])
    old = programs(net,35)
    return net,old+[decode(36,readrows(net,36)[-1])]


def literal(row):
    a,b,c,sensor = row['parameters']
    m = 1<<row['width']
    def color(x,y):
        return (((a*x+b*y+c)%m)&sensor).bit_count()%2
    for (i,j),verdict in row['judgments']:
        check(verdict==all(color(x,y)==color(x+i,y+j) for x in range(m) for y in range(m)),
              'Judgment changed')
    if row['chosen'] is None:
        return []
    def orbit(move):
        i,j = move
        return {((k*i)%m,(k*j)%m) for k in range(m)}
    family = orbit(row['start'])
    history = [len(family)]
    for size,attempts in row['chosen']['trace']:
        check(size==len(family),'Size mismatch')
        for shift,verdict in attempts:
            members = orbit(shift)
            if verdict=='grow':
                check(family<members and [shift,True] in row['judgments'],'Unverified growth')
                family = members
                history.append(len(family))
            elif verdict=='visible':
                check([shift,False] in row['judgments'],'Missing negative')
            else:
                check(not family<members,'Hidden growth')
    check(family==orbit(row['chosen']['generator']) and len(family)==row['chosen']['size'],
          'Wrong generator')
    return history


def main(mode):
    # Reuse the unchanged auditor, supplying only the independently decoded
    # rows at the new interface. All previous banks retain their old layout.
    with patch.object(support_cold,'rows',readrows):
        _,reader,event,checks = support_cold.audit(36,MODEL,TRAIN,PARENT,latest,previous)
    code,study = fit(reader[:36])
    check(ident(study)==ident(event['study']) and code==reader[36] and
          event['write']['rank']==[[1,728,720],[2,728,728]],'Training changed')
    orbits = [literal(r) for r in event['study']['examples']]
    print('retention',checks,'families',orbits,flush=True)
    seal('rule36.holo',mode,dict(reader=MODEL,training=TRAIN,orbits=orbits,retention=checks,
         inputs=source('turn_cold.py','support_cold.py','turn_program.py','turn_fit.py','joint_cold.py')))


if __name__=='__main__':
    main(argv[1])
