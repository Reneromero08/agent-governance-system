"""Independently reconstruct every finite family and the training witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language
"""
from sys import argv
from evidence import check,take,source,seal
from support_cold import latest as previous,MODEL as PARENT,audit
from verify_reader import read as reopen,theorem
from joint_changes import directions,read,disturb,representative,refine,Table
from joint_fit import fit

MODEL = 'f7992f0f4b4888b761f0ac955e41e989c672929a709b3c17bc3c3a41ebe972f4'
TRAIN = 'bc43e1fa3ed45c54321fd6e7afe4755bbce2e84111914bdfc55d24e38ce9e185'
LAW = 'd2dee062dd2f47c9c6c783e4e817d345ff42548fbe149fcc1021f5088d0af96a'
COUNTER = 'e12a3ac7f87a9618df8d8755897b5899453912a545df7d43428ee07d43880902'


def latest():
    return reopen(35,MODEL,PARENT)


def literal(n,sensors,salt):
    def response(s,j,x):
        hits = (s&x).bit_count()
        return int((hits==s.bit_count(),hits!=0,hits%2,hits==1)[j])
    return [salt^sum(response(s,d,x)<<i for i,(s,d) in enumerate(sensors)) for x in range(1<<n)]


def exact(out,nxt,example):
    # Directly partition all states. No assumption about linearity.
    states = range(len(out))
    colors = list(out)
    while True:
        groups = {}
        new = []
        for x,c in enumerate(colors):
            key = c,colors[nxt[x]]
            new.append(groups.setdefault(key,len(groups)))
        if new==colors:
            break
        colors = new
    rows = example['rows']
    members = {}
    code = [tuple(sum(((x&r)>>i)&1 for i in range(x.bit_length()))%2 for r in rows) for x in states]
    for x,k in enumerate(code):
        members.setdefault(k,set()).add(colors[x])
        check(code[representative(rows,read(rows,x))]==k,'Wrong lift')
    check(len(members)==1<<len(rows) and all(len(v)==1 for v in members.values()),
          'Future behavior lost')
    # Enumerate every actual translation independently of the proposed basis.
    safe = [d for d in states if all(colors[x^d]==colors[x] for x in states)]
    generated = {0}
    for d in directions(rows,len(out)-1):
        generated |= {x^d for x in generated}
    check(len(generated)*len(members)==len(out) and generated<=set(safe),'Invalid generator')
    return dict(behavior=len(groups),periods=len(safe),retained=len(members))


def main(mode):
    _,reader,event,recap = audit(35,MODEL,TRAIN,PARENT,latest,previous)
    code,study = fit(reader)
    from evidence import ident
    check(code==reader[35] and ident(study)==ident(event['study']),'Training drift')
    tests = []
    for item,example in zip(study['training'],study['examples'],strict=True):
        out = literal(*item)
        tests.append(exact(out,list(range(len(out))),example))
    problem = take('machine34.holo',COUNTER)['small'][-1]
    label,n = problem['spec']
    check(label=='parity' and problem['exact']['partitions']==[2],'Different obstruction')
    tab = Table(n,[x.bit_count()%2 for x in range(1<<n)],list(range(1<<n)))
    trial = refine(n,reader[35],reader[34],tab.group,tab.point,tab.challenge)
    prior = refine(n,None,reader[34],tab.group,tab.point,tab.challenge)
    check(trial['support']['mask']==problem['exact']['mask']==(1<<n)-1,'Different baseline')
    grade = exact(tab.out,tab.next,trial)
    moves = list(directions(trial['rows'],(1<<n)-1))
    for d in moves:
        for x in tab.states:
            check(disturb(n,x,d,lambda y:tab.out[y])==tab.out[x],'Changed parity')
    proof,lock = theorem('JointMoves',LAW,['moves','gain','contrast'],
                         ('newBit x \u2260 newBit y','newBit x = newBit y'))
    print('verified',recap,'parity',prior['rows'],trial['rows'],grade,proof['status'],flush=True)
    seal('rule35.holo',mode,dict(reader=MODEL,training=TRAIN,retention=recap,tests=tests,
         parity=trial,baseline=prior,exact=grade,old=COUNTER,loans=len(moves)*len(tab.states),
         proof=proof,lock=lock,inputs=source('joint_cold.py','joint_fit.py','joint_changes.py',
                                           'support_cold.py','verify_reader.py')))


if __name__=='__main__':
    main(argv[1])
