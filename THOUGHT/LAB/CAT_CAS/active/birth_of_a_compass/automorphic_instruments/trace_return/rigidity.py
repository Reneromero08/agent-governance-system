"""Retrospective proof charges and catalogue shortcut. No further source cases.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer hidden dimension, reflection and product laws from anonymous trace waves
OFF-FRAME: prime level newspace, small integer weight, real self-adjoint actions, full trace and bounded Fourier tail
"""
from reader import *
def study(p,g,r):
    B=r["B"]
    pairs=dict(zip(combinations_with_replacement(U,2),map(Q,p["pair"]),strict=True))
    G=Mat([[pairs[tuple(sorted((i,j)))] for j in B] for i in B])
    R=G.inv()
    def e(i):
        return i*i*cutoff((-2*arb.pi()/60).exp(),411)+arb(1)/Z
    radius=sum(e(i)*e(j)*arb(abs(R[a,b])) for a,i in enumerate(B)
               for b,j in enumerate(B)).sqrt()
    need(radius<arb("0.000001"),"low budget")
    mat=Mat([[pairs[tuple(sorted([i,j]))] for j in U[:5]] for i in U[:5]])
    x=arb_mat([[arb(p["low"][i-1])/Z] for i in B])
    measured=(x.transpose()*arb_mat(R)*x)[0,0].sqrt()
    loc=[]
    for n in range(32,106):
        q=(-120*arb.pi()/n).exp()
        v=arb_mat([[q**j*3600/n] for j in U[:5]])
        y=(v.transpose()*arb_mat(mat)*v)[0,0].sqrt()
        if not abs(y-measured)>radius+arb("1.3e-6"):
            loc.append(n)
    need(loc==[g["N"]],"norm prediction")
    # Does a lift at an unseen prime preserve the actual rounded records?
    # Use the direct donor centers already known to round uniquely.
    for h in [60,73]:
        eps=1009*17**2*cutoff((-2*arb.pi()*1009/h).exp(),1)
        need(eps<arb("1e-28"),"old level")
    return dict(levels=loc,low_tick_bound=int((radius*Z).upper().ceil().unique_fmpz()))
def check():
    pi=arb.pi()
    need(120*pi/105>arb("3.5") and (-arb("3.5")).exp()<arb(1)/32,"slope domain")
    need((-120*pi/32).exp()>arb(1)/150000 and 120*pi/32>11,"endpoint")
    need(Q(16,119)<Q(14,100) and Q(7,5)*Q(8,32)/(1-Q(27,256))<Q(4,10),"derivative")
    need(arb(10)*arb("3.5")*cutoff(arb(1)/32,6)<arb("1.3e-6"),"five modes")
    need((Q(1)-Q(14,100)-Q(4,10)-Q(14,100)*Q(4,10))/Q(114,100)>Q(35,100),"ratio")
    need(Q(9)*Q(35,100)*Q(10,150000)*Q(360,105**2)>Q(6,10**6),"gap")
    samples=load("packet")
    size=[len(set(tuple(p["pair"][1:1+j]) for p in samples)) for j in (1,2)]
    return dict(labels=size,rows=[study(p,g,r) for p,g,r in zip(samples,load("grade"),load("sealed"),strict=True)])
if __name__=="__main__":
    out=check()
    print(out)
    save("rigidity",out)
