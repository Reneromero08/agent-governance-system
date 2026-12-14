"""Independent certificate audit after sealing the five-question schedules.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language
"""
from sys import argv
from itertools import product
from evidence import take,source,seal,check
from joint_cold import MODEL
from verify_reader import theorem

LAW = '6db11ebef55d2ac166922b2d9b8559759df641fa84ae20cd53f2b60b3c316fd6'


def main(mode,pin):
    formal,lock = theorem('FiveReadings',LAW,['shared','fixed'],
                          ('distance xs = 5','distance xs = 4'))
    scores = take('cuts35.holo',pin)
    check(scores['reader']==MODEL,'Different reader')
    totals = {}
    for entry in scores['records']:
        family = entry['fixture']['style']
        totals.setdefault(family,dict.fromkeys(entry['grades'],0))
        for k,result in entry['grades'].items():
            words = result['words']
            # Literal ball intersections instead of a distance threshold.
            classes = [set(),set()]
            length = len(entry['plan']['lists'][k])
            for w in set(words):
                classes[w&1].update(s for s in range(1<<length) if (w^s).bit_count()<=2)
            cert = classes[0].isdisjoint(classes[1])
            check(cert==result['complete'],'Ambiguous readings')
            totals[family][k] += int(cert)
    balls = [sum(1<<y for y in range(32) if (x^y).bit_count()<=2) for x in range(32)]
    check(all(bool(balls[a]&balls[b])==((a^b)!=31) for a,b in product(range(32),repeat=2)),
          'Five-reading mutation')
    print('audit',totals,formal['status'],flush=True)
    seal('distance35.holo',mode,dict(scores=pin,totals=totals,balls=balls,proof=formal,lock=lock,
         inputs=source('joint_threshold.py','verify_reader.py','joint_devices.py')))


if __name__=='__main__':
    main(*argv[1:])
