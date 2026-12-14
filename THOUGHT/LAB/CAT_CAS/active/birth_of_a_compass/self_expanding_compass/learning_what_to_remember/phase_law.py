"""Supplementary arithmetic and receipt audit after the walk trial.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B phase_six.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover equivalent encodings of the island sampler from failed merges
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a pinned software sampler with four choices, synthetic graph families and a supplied rotation
"""
from itertools import product
from sys import argv
from evidence import source,check,take,seal
from joint_cold import theorem

TRIAL = '8e47333f81239edc7c6a11c2580ecc11bfa8392291acb8b9dc96ee5b3a882478'
LAW = 'c12a6e2694af759112c8deefd68030598ed5758cdbed0143a8afb72ee6cde3a2'


def main(mode):
    data = take('phase_six.holo',TRIAL)
    proof,lock = theorem('PhaseWindow',LAW,['emit','turn','salt','draw'],
                          ('p-i','p+i'))
    # If a flip changes any lower bit, even input 0 changes its key
    # modulo 65536. The framed key ignores bits above the two ports.
    # Check all surviving possibilities using a literal addition table.
    table = [[(p+q)%4 for q in range(4)] for p in range(4)]
    pairs = list(product(range(4),repeat=2))
    xor = [[i,j] for i,j in pairs if all(table[p^i][q^j]==table[p][q] for p,q in pairs)]
    add = [[i,j] for i,j in pairs if all(table[(p+i)%4][(q+j)%4]==table[p][q] for p,q in pairs)]
    joint = data['relation']['joint']
    check(joint==[(i<<16)|(j<<32) for i,j in xor if i or j],'Incomplete XOR group')
    rows = [r for panel in data['panels'] for r in panel['trials']]
    check(len(rows)==len({(r['size'],r['truth'],r['seed']) for r in rows})==32,'Duplicates')
    draws = caps = count = 0
    for r in rows:
        x = r['turns']['base'][0]
        for name,(word,frame) in r['turns'].items():
            a = r['arms'][name]
            same = (word+65536*frame-x)%262144==0
            check((a['calls']==r['arms']['base']['calls'])==same,'Unexpected trace class')
            check(a['value'] is not True or r['truth'],'False positive')
            check((a['value'] is None)==(a['ops']==2500001),'Misclassified budget exit')
            draws += a['draws']
            caps += int(a['value'] is None)
            count += 1
    print('groups',xor,add,'calls',count,caps,draws,proof['status'],flush=True)
    seal('phase_law.holo',mode,dict(formal=proof,lock=lock,results=TRIAL,
         calls=count,draws=draws,caps=caps,xor=xor,add=add,
         inputs=source('phase_law.py','joint_cold.py','verify_reader.py')))


if __name__=='__main__':
    main(argv[1])
