"""Check a cost-only use of the bound against the full preview receipt.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_capacity.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize when a desired guarantee has become impossible
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from sys import argv
from evidence import check,take,source,seal,ident
from capacity_cold import MODEL,literal

SCORE = '11076ee987a705aa79e822050f16b5033f0768c03e4c22286df0b094304f1b69'


def main(mode):
    data = take('score25.holo',SCORE)
    check(data['reader']==MODEL and source(*data['inputs'])==data['inputs'],'Changed trial')
    outcomes = []
    for device in data['records']:
        for t in device['trials']:
            cost = literal(device['family'],t['k'])
            skip = int(cost>1<<t['k'])
            check(cost==t['price'] and skip==t['excluded'],'Wrong exclusion')
            j = 0 if skip else 5
            if skip:
                check(not t['forecasts'][0][0][0] and not t['forecasts'][1][0][0],
                      'Disagreeing forecast')
            check(t['slots'][j]==t['slots'][5] and t['results'][j][:4]==t['results'][5][:4],
                  'Preview decision or cost mismatch')
            record = t['traces'][t['slots'][j]]
            outcomes.append((device['seed'],t['k'],skip,ident(record),t['results'][j]))
    result = list(map(sum,zip(*(r[4] for r in outcomes),strict=True)))
    check(result[:4]==data['total'][5][:4] and result[6]<data['total'][5][6],
          'No cost reduction or changed decision')
    print(len(outcomes),result,data['total'][5],flush=True)
    seal('skipped25.holo',mode,dict(score=SCORE,reader=MODEL,pairs=len(outcomes),
         compared=ident(outcomes),full=data['total'][5],skip=result,
         inputs=source('check_skip.py','capacity_cold.py','capacity_trial.py')))


if __name__=='__main__':
    main(argv[1])
