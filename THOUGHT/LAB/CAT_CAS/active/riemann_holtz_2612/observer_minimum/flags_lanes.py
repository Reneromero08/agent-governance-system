"""Factor a common cost from both pair results using bounded preference flags.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B flags.py --verify
"""
from joint_lanes import PAIR, combine, check
from tight_lanes import looped, specialized

FLIP=0xa000
LIFT=0x2c00

# xmm2 holds the sum without the two flags. xmm3 and xmm0 hold
# the unions with the original and reversed second flag respectively.
FACTORED="""
    movdqa %xmm0,%xmm2
    paddw %xmm1,%xmm2
    pand low23,%xmm0
    pand low23,%xmm1
    psubw %xmm0,%xmm2
    psubw %xmm1,%xmm2
    movdqa %xmm1,%xmm3
    por %xmm0,%xmm3
    pmullw flip25,%xmm1
    psrlw $14,%xmm1
    por %xmm1,%xmm0
    pmullw lift25,%xmm3
    psrlw $13,%xmm3
    paddw %xmm2,%xmm3
    pmullw lift25,%xmm0
    psrlw $13,%xmm0
    paddw %xmm2,%xmm0
"""


def verify_flags():
    check()
    assert len(PAIR.split())-len(FACTORED.split())==14
    flip=[(g*FLIP & 65535)>>14 for g in range(3)]
    lift=[(u*LIFT & 65535)>>13 for u in range(4)]
    assert flip==[0,2,1] and lift==[0,1,2,4]
    # The cost part only enters through its sum. Check every possible
    # high sum with room to carry, both polarities and all legal flags.
    for base in range(0,65532,4):
        for f in range(3):
            for g in range(3):
                assert base+lift[f|g]==combine(base+f,g)
                assert base+lift[f|flip[g]]==combine(base+f,g^3 if g else 0)


def factored(generator):
    source=generator()
    assert source.count(PAIR)==(5 if generator is looped else 48)
    zero='zero23:\n    .zero 16'
    assert source.count(zero)==1
    constants=zero
    for name,n in [('flip25',FLIP),('lift25',LIFT)]:
        constants+='\n'+name+':\n    .short '+','.join([str(n)]*8)
    return source.replace(zero,constants).replace(PAIR,FACTORED)


GENERATORS={'oldloop':looped,'oldcompiled':specialized,
            'loop':lambda:factored(looped),'compiled':lambda:factored(specialized)}
