"""Search within the frozen menu for one prefix defeating all final choices.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import numpy as np
from geometry import lp,split,raw,mass,operator,load,pin,legal,indices,big,supports,H,emit,groups


def fork(u,v,rows):
    # One fixed source and three rivals. One rival may be selected per ending.
    a,b = supports[u],supports[v]
    A = np.asarray(rows,float)/(1<<68)
    start=len(a)
    N=start+3*len(b)
    M=[np.r_[np.ones(start),np.zeros(N-start)]]
    for j in range(3):
        I=indices(27+j)
        sl=slice(start+j*len(b),start+(j+1)*len(b))
        block=np.zeros((55,N))
        block[0,sl]=1
        block[0,:start]=-1
        block[1:,:start]=A[I][:,a]
        block[1:,sl]=-A[I][:,b]
        M.extend(block)
    rhs=np.zeros(len(M))
    rhs[0]=1
    c=np.zeros(N)
    c[:start]=[-int(t not in b) for t in a]
    sol=lp(c,A_eq=np.array(M),b_eq=rhs)
    if not sol.success or -sol.fun<1/4096:
        return None
    def embed(ind,val):
        w=np.zeros(89)
        w[list(ind)]=val
        return split(w)
    x=embed(a,sol.x[:start])
    answers=raw(x,rows)
    rivals=[]
    for j in range(3):
        y=embed(b,sol.x[start+j*len(b):start+(j+1)*len(b)])
        gap=max(abs(l-r) for l,r in zip(mass(x),mass(y)))
        if gap*4096<H or not all(legal(z,rows[i],answers[i]) for z in (x,y)
                                 for i in indices(27+j)):
            return None
        rivals.append(dict(y=y,gap=gap))
    return dict(pair=[u,v],source=x,common=answers,rivals=rivals)


if __name__=="__main__":
    rows,_=operator()
    controls=load("geometry")["endings"]
    cross=set.intersection(*(set(map(tuple,e["unresolved"])) for e in controls))
    order=sorted(((a,b) for pair in cross for a,b in (pair,pair[::-1])),
                 key=lambda uv:(uv[1]!=big,-len(supports[uv[0]]),uv))
    result=None
    for k,(u,v) in enumerate(order):
        result=fork(u,v,rows)
        if result:
            print("one common fork",u,v,[p["gap"]/H for p in result["rivals"]])
            break
    print("intersect",len(cross),"attempts",k+1,"found",bool(result))
    emit("fork",dict(geometry=pin("geometry"),overlap=len(cross),attempts=k+1,result=result))
