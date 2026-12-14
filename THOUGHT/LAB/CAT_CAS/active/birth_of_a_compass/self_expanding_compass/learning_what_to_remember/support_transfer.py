"""Grade the reader's acquired masks by exhaustive tables at small widths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_support.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use measured dependence to revise the inherited writer and generate smaller searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed response banks and finite deterministic observers with certified group tests
"""
import ast
from random import Random
from sys import argv
import z3 as z
from evidence import check,digest,source,seal
from support_cold import latest,MODEL
from projected_machine import Symbolic,rotor,survey
from hop_bits import OWNERS,FIVE


def sampler():
    check(all(digest(p.read_bytes())==pin for p,pin in OWNERS.items()),'Candidate drift')
    # Extract public mechanics only. The code sampled never sees graph labels.
    text = ast.parse(FIVE.read_text())
    named = {node.targets[0].id:node.value.value for node in text.body if
             isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)
             and isinstance(node.value,ast.Constant)}
    shifts = [node.right.value for node in ast.walk(text) if isinstance(node,ast.BinOp)
              and isinstance(node.left,ast.Name) and node.left.id=='w' and isinstance(node.op,ast.RShift)]
    check(len(set(shifts))==1,'Multiple sample windows')
    return (named['_MASK32'].bit_length(),named['_LCG_A'],named['_LCG_C'],shifts[0])


def infer(program):
    rules = sampler()
    return {str(ds):survey(rotor(*rules,ds),program) for ds in ((4,),(3,4))}


def grade(width,observer,successors,report):
    # Explicitly build the coarsest stable partition, then derive the
    # least coordinate support separately. These need not be the same.
    states = range(1<<width)
    def classify(values):
        codes = {}
        return [codes.setdefault(value,len(codes)) for value in values]
    labels = classify(map(observer,states))
    generations = [max(labels)+1]
    while True:
        refined = classify((labels[x],tuple(labels[y] for y in successors(x))) for x in states)
        if labels==refined:
            break
        labels = refined
        generations.append(max(labels)+1)
    essential = sum(1<<i for i in range(width) if any(
        labels[x]!=labels[x^(1<<i)] for x in states))
    # For these rotors the input shifts by arbitrary salts are generated
    # by repeated addition of one in the same physical coordinates.
    keep = report['mask']
    check(essential==keep and all(labels[x]==labels[x&keep] for x in states),
          'Different exact dependency')
    return dict(partitions=generations,mask=essential,coordinate_states=1<<keep.bit_count())


def small(program):
    rng = Random(58073209)
    for width in range(5,11):
        for style in range(6):
            perm = list(range(width))
            if style%2:
                rng.shuffle(perm)
            a = 4*rng.randrange(1,1<<(width-2))+1
            c = rng.randrange(1,1<<width,2)
            shift = rng.randrange(1,width-1)
            ds = ((2,),(4,),(3,4))[style//2]
            def bits(x):
                return sum(((x>>j)&1)<<i for i,j in enumerate(perm))
            def original(x):
                return sum(((x>>i)&1)<<j for i,j in enumerate(perm))
            def observe(x):
                return tuple((bits(x)>>shift)%d for d in ds)
            def moves(x):
                return (original(a*bits(x)+c),original(bits(x)+1))
            report = survey(rotor(width,a,c,shift,ds,perm),program)
            verify = grade(width,observe,moves,report)
            yield dict(spec=[width,a,c,shift,ds,perm],report=report,exact=verify)
    # A parity observer with an identity transition admits just two
    # classes although every coordinate changes an observation.
    width = 10
    def parity(x):
        y = x
        for i in range(1,width):
            y = y^z.LShR(x,i)
        return [y&1]
    report = survey(Symbolic(width,parity,lambda x:[x]),program)
    exact = grade(width,lambda x:x.bit_count()%2,lambda x:(x,),report)
    yield dict(spec=['parity',width],report=report,exact=exact)


def main(mode):
    _,reader = latest()
    checks = list(small(reader[34]))
    real = infer(reader[34])
    costs = {k:sum(g['report']['arms'][k]['calls'] for g in checks)
             for k in checks[0]['report']['arms']}
    print('small',len(checks),costs,'unsafe',sum(not t['report']['immediate_safe'] for t in checks),
          checks[-1]['exact'],flush=True)
    print('sampler',{k:[v['immediate'],v['mask'],{a:b['calls'] for a,b in v['arms'].items()}]
          for k,v in real.items()},flush=True)
    seal('machine34.holo',mode,dict(reader=MODEL,solver=z.get_version_string(),small=checks,
         real=real,costs=costs,owner=OWNERS[FIVE],
         inputs=source('SUPPORT_TRANSFER.md','projected_machine.py','support_transfer.py',
                       'hop_bits.py','support_probe.py','support_cold.py')))


if __name__=='__main__':
    main(argv[1])
