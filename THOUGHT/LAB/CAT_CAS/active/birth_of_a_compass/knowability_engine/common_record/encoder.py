"""Two question-free recording interfaces fitted from the public calibration.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from archive import read,save,pin,need,S,E
from fractions import Fraction as F
import numpy as np
import math
import random

Q=1<<56
T=1<<24
G=1<<32
LANG=("principal","random","real","imag","full")


def direction(x,y):
    z=max(abs(x),abs(y))
    need(z>0,"empty axis")
    return [int(round(float(u/z)*G)) for u in (x,y)]


def learn(block,groups,seed):
    n=len(block[0])
    z=np.array(block,dtype=float).transpose(0,2,1).reshape(160,n).T/S
    X=np.column_stack([np.ones(n),z])
    Y=np.zeros((n,len(groups)))
    for k,g in enumerate(groups):
        Y[g,k]=1
    need(np.all(Y.sum(axis=1)==1),"partition")
    sol,_,rank,_=np.linalg.lstsq(X,Y,rcond=None)
    need(rank==n,"calibration rank")
    W=sol.T
    axes={k:[] for k in LANG[:-1]}
    rng=random.Random(seed)
    for h in range(len(block)):
        _,_,v=np.linalg.svd(W[:,2*h+1:2*h+3],full_matrices=False)
        axes["principal"].append(direction(*v[0]))
        angle=math.tau*rng.random()
        axes["random"].append(direction(math.cos(angle),math.sin(angle)))
        axes["real"].append([G,0])
        axes["imag"].append([0,G])
    def quantize(M):
        return [[int(round(float(v)*Q)) for v in row] for row in M]
    return dict(axes=axes,five=quantize(W[:5]),four=quantize(W[:4]+W[5]/5))


def encode(design,signal):
    # The raw archive is the separately scored full-read control. The streams
    # require current x and y and integer accumulators, without any history.
    packet={name:[] for name in LANG}
    regs={name:[row[0]*S for row in design[name]] for name in ("four","five")}
    for j,(x,y) in enumerate(signal):
        packet["full"].extend((x,y))
        for name,axes in design["axes"].items():
            a,b=axes[j]
            packet[name].append(round(F(a*x+b*y,G)))
        for name,v in regs.items():
            for l,row in enumerate(design[name]):
                v[l]+=row[2*j+1]*x+row[2*j+2]*y
    for name,v in regs.items():
        packet[name]=[round(F(x*T,Q*S)) for x in v]
        need(all(-2*T<=a<2*T for a in packet[name]),"register overflow")
    return packet


if __name__=="__main__":
    data=read("../entropy/menu")
    memberships=[z["parts"] for z in read("../entropy/groups")["groups"]]
    plans=[learn(p,g,212087+i) for i,(p,g) in enumerate(zip(data,memberships,strict=True))]
    save("language",dict(plans=plans,calibration=pin("../entropy/menu.json"),
                         grouping=pin("../entropy/groups.json"),source=pin("encoder.py")))
