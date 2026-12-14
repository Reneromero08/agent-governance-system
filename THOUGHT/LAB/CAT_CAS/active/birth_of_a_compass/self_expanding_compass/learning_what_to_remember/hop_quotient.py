"""Check the four-neighbor observable quotient and the original Gen-5 cap behavior.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B hop_bits.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, isolate which bits of a reversible state affect a new observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four fixed synthetic families of directed graphs and a declared register meter
"""
import sys
from evidence import check,source,seal,digest
from hop_bits import OWNERS,FIVE,MASK,LOW,external,factories
from island_check import run
# Resolve the local verifier before inherited readers extend the import path.
from certify import proof as local_proof
from verify_reader import theorem,proof

LAW = 'd0120a331c24dd3d3808a7a843949d758023b2761d2cb448c4b93323d3180d55'


def classes():
    # Evaluate the full generator at one representative of each residue.
    # The Lean argument covers all higher bits for any number of steps.
    paths = []
    for seed in range(LOW+1):
        x,code = seed,0
        for _ in range(14):
            x = (1664525*x+1013904223)&MASK
            code = 4*code+((x>>16)%4)
        paths.append(code)
    counts = [len({z>>(2*i) for z in paths}) for i in range(13,-1,-1)]
    check(counts[-2]<LOW+1==counts[-1],'Different separation length')
    order = sorted(range(LOW+1),key=paths.__getitem__)
    a,b = next((i,j) for i,j in zip(order,order[1:]) if paths[i]//4==paths[j]//4)
    # Second implementation, only 18 bits, built as bytes per stream.
    small = {}
    for seed in range(LOW+1):
        x = seed
        digits = bytearray()
        for _ in range(14):
            x = (1664525*x+1013904223)%262144
            digits.append(x//65536)
        check(int(''.join(map(str,digits)),4)==paths[seed],'Different stream')
        small[bytes(digits)] = seed
    check(len(small)==LOW+1,'Stream collision')
    return dict(counts=counts,near=[a,b,paths[a],paths[b]])


def unmodified():
    # No tracing, altered candidate lines, or graph interface changes.
    h,_ = external()
    _,broom = factories(h)
    env = dict(__name__='original',__file__=str(FIVE))
    exec(compile(FIVE.read_text(),str(FIVE),'exec'),env)
    rows = []
    for seed in range(29780,29785):
        for pos in (True,False):
            graph = broom(2048,pos,seed,depth=64)
            rows.append([seed,pos,run(h,env['solve_stconn'],graph)])
    return rows


def main(mode):
    check(proof is local_proof,'Another proof implementation')
    check(all(digest(p.read_bytes())==pin for p,pin in OWNERS.items()),'Owner drift')
    result,lock = theorem('HopBits',LAW,['reduce','four','reverse','three'],
                          ('65536 % 4','65536 % 8'))
    partition = classes()
    print(result['status'],partition,flush=True)
    raw = unmodified()
    print('unmodified',raw,flush=True)
    seal('hop_quotient.holo',mode,dict(result=result,lock=lock,partition=partition,raw=raw,
         owners={p.name:v for p,v in OWNERS.items()},
         inputs=source('hop_quotient.py','verify_reader.py','hop_bits.py','island_check.py')))


if __name__=='__main__':
    check(not sys.flags.optimize,'Assertions required')
    main(sys.argv[1])
