"""Verify spectral labels, discriminant identity and cross-prime eigenlines.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
"""
from matrix import *
def test():
    out=[]
    for i,(r,ref) in enumerate(zip(get("actions"),get("reference"),strict=True)):
        tr=list(map(unpack,ref["traces"]))
        d=(tr[4]-tr[5])/2 if i==2 else (tr[0]-tr[1])/2
        need(d>arb(1)/4,"uniform odd bound")
        block=[]
        for j,h in enumerate(r):
            M=mat(h["matrix"])
            a,b,c,e=M.entries()
            u=(a-e)/2
            v=u*u+b*c
            need(v>0 and not b.contains(0),"split")
            t=v.sqrt()
            roots=[M.trace()/2-t,M.trace()/2+t]
            lines=[(-u-t)/b,(-u+t)/b]
            if lines[0]>0:
                lines.reverse()
                roots.reverse()
            need(lines[0]<0<lines[1],"line orientation")
            need(roots[1].overlaps(tr[2*j]) and roots[0].overlaps(tr[2*j+1]),"traces")
            need(lines[1].overlaps(d) and lines[0].overlaps(-d),"mixing")
            block.append(dict(roots=list(map(box,roots)),lines=list(map(box,lines)),
                              gap=box(2*t),initial="roots" in h))
        out.append(block)
    same=wrong=0
    for i,x in enumerate(out):
        for j,y in enumerate(out):
            for m,n in combinations(range(3),2):
                same_line=unpack(x[m]["lines"][1]).overlaps(unpack(y[n]["lines"][1]))
                if i==j:
                    same+=same_line
                else:
                    wrong+=same_line
    return dict(blocks=out,matched=same,crossed=wrong)
if __name__=="__main__":
    res=test()
    print(res["matched"],res["crossed"])
    record("audit",res)
