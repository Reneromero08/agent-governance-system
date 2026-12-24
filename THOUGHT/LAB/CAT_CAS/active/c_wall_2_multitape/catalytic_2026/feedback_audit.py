"""Independent chronological sweep and local ambiguity witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B feedback_audit.py
MOONSHOT_BRANCH: dirty_feedback
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
Research-Gate: diagnostic verification of existing cases
"""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
sys.path.insert(0,str(CORE))
import core_wall2_harness as h


def check(ok):
    if not ok:
        raise ValueError('evidence mismatch')


def ambiguity(port):
    depth,direction,x,key,y,z = port
    by_position = {}
    # Ordinary tape replay. Record true post-heads on the specified scan.
    for w in range(depth,9):
        for row in product(range(2),repeat=w):
            tape = list(row)
            q = h.S5.id_elem
            log = [[] for _ in tape]
            for layer in range(depth):
                seq = range(w-1,-1,-1) if layer%2 else range(w)
                step = h.S5.step_rl if layer%2 else h.S5.step_lr
                for i in seq:
                    q,tape[i] = step(q,tape[i])
                    log[i].append((q,tape[i]^row[i] if layer == 0 else
                                   (h.S5.nlR if layer%2 else h.S5.nlL)[q]))
            for i,history in enumerate(log):
                if row[i] != x or tape[i] != y or direction != (depth-1)%2:
                    continue
                # Invert each reflection separately. Do not use the solver's
                # accumulated rotation, parity mask update or reverse sweep.
                seed = z
                for q,flip in reversed(history):
                    if flip:
                        seed = ((3 if q%2 else 1) - seed)%8
                if x ^ (seed%2) == key:
                    hits = by_position.setdefault((w,i),{})
                    hits.setdefault(seed,(''.join(map(str,row)),i))
    return max(by_position.values(), key=len)


def main():
    prior = json.loads((HERE/'dirty_feedback.json').read_bytes())
    data = json.loads((HERE/'dirty_inplace.json').read_bytes())
    for name in ('live','single','plain','matched','bare','local'):
        check(prior[name] == data[name])
    for group in ('small','fresh'):
        for key,value in prior[group]['counts'].items():
            check(data[group]['counts'][key] == value)
    for name, digest in data['sha256'].items():
        matches = [p/name for p in [HERE,CORE,CORE/'candidates'] if (p/name).exists()]
        check(len(matches)==1 and sha256(matches[0].read_bytes()).hexdigest()==digest)
    small = data['small']
    port = small['port']
    cases = ambiguity(port)
    check(len(cases)==4 and sorted(cases)==[s for s,r in small['seed_to_label']])
    print('cleanup port',port,'seed -> (input, zero-based column)',cases)
    for entry in ('small','fresh'):
        c = data[entry]['counts']
        check(2*c['corrections']==c['dispatches'])
        check(c['forget_answer_errors']==0)
    # Count packed widths and total logical work independently from the loop.
    for i,w in enumerate((8,16,32,64,128)):
        plain = 7*w + 6*w.bit_length()+68
        for variant,expected in [('bare',w+7),('matched',plain-6*w-37),
                                 ('plain',plain),('single',plain+3),('live',plain+5)]:
            check(data[variant]['records'][i]['peak_bits']==expected)
        visits = w*w*(w+3)//2
        print(w, 'input reads', w*(w+1), 'logical steps', visits,
              'mean live products over complete bank', 3*visits//2)
    # Check the four possible rotation labels really do index the inverse.
    for r,e,s in product(range(4),range(2),range(8)):
        z = ((1-2*e)*s+2*r+e)%8
        check((z^s)%2==e and ((1-2*e)*(z-e-2*r))%8==s)


if __name__ == '__main__':
    main()
