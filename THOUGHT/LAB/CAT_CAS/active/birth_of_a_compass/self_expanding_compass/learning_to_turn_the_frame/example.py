"""A pair with opposite answers and an identical complete conjugate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from signed_views import SAMPLE,G,ACTIONS,compose,conjugate
from carry import check,ident


def demo():
    frames = [(1,2,-3,4),(2,-3,1,4)]
    check([m[0]*m[1]>0 for m in frames]==[True,False],'Question changed')
    start = ident(frames)
    check([conjugate(SAMPLE,m) for m in frames]==[(2,-3,-1,4)]*2,'Full reply differs')
    for g in G:
        check(len({conjugate(SAMPLE,compose(m,g)) for m in frames})==1,'Right separates')
    swap = ACTIONS[2]
    moved = [compose(swap,m) for m in frames]
    first = [conjugate(SAMPLE,x)[0] for x in moved]
    check(first==[2,1],'Left failed')
    check(ident([compose(swap,x) for x in moved])==start,'Failed return')
    print('Opposite signs of agreement, 384 equal right views, first port after left swap',first)


if __name__=='__main__':
    demo()
