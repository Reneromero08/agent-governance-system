"""Synthesize indistinguishable witnesses and separated answers in actual cusp bases.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide an unknown modular weight with finite precision in the complex gas and on its reflection line
OFF-FRAME: known center coordinates, level one spaces, bounded absolute error, arbitrary complex mixtures
"""
from instrument import *
from independent import alternative,analytic
def menu(rows):
    return {k:M(rows[k][7:])*invert(M(rows[k][:7])) for k in trio}
def gaps(transfers,y):
    scores=[]
    for j in range(7):
        values={k:(transfers[k]*y)[j,0] for k in trio}
        widths={k:1+sum(abs(z) for z in transfers[k].tolist()[j]) for k in trio}
        pressure=[(abs(values[k]-values[h])/(widths[k]+widths[h]),k,h) for k,h in combinations(trio,2)]
        scores.append(min(pressure,key=lambda p:p[0].lower()))
    return scores
def hostile(rows,transfers,y,above,below):
    records=[]
    scores=gaps(transfers,y)
    need(max(v.lower() for v,k,h in scores)>below,"no separating question below")
    for j,(v,k,h) in enumerate(scores):
        need(v<above,"failed upper witness")
        # For each possible question construct two fixed input forms and a common transcript.
        z=(transfers[h]*y)[j,0]-(transfers[k]*y)[j,0]
        unit=z/abs(z)
        candidates=[]
        for a,sign in ((k,1),(h,-1)):
            row=transfers[a].tolist()[j]
            move=sign*unit*v
            err=M([[move*b.conjugate()/abs(b)] for b in row])
            coeff=invert(M(rows[a][:7]))*(y+err)
            observed=M(rows[a])*coeff
            need(all(abs(observed[i,0]-y[i,0])<above for i in range(7)),"prefix")
            candidates.append(observed[7+j,0]+move)
        need(abs(candidates[0]-candidates[1])<R("1e-26"),"witness")
        common=candidates[0].mid()
        need(all(abs(c-common)+v<above for c in candidates),"joint budget")
        records.append(dict(t=freq[7+j],weights=[k,h],cost=fmt(v),
                            answer=[fmt(common.real),fmt(common.imag)]))
    return records

def reader_test(rows,transfers,selector,targets,eps):
    counts=[]
    for y in targets:
        scores=gaps(selector,y)
        j=max(range(7),key=lambda i:scores[i][0].lower())
        need(scores[j][0]>eps,"abstain")
        ok=[]
        for k in trio:
            # Given this selected question, walk toward the closest rival from each source.
            c=(transfers[k]*y)[j,0]
            delta=min([(transfers[m]*y)[j,0]-c for m in trio if m!=k],key=lambda v:abs(v).lower())
            move=delta/abs(delta)*eps*R("0.999999")
            noise=M([[move*b.conjugate()/abs(b)] for b in transfers[k].tolist()[j]])
            coeff=invert(M(rows[k][:7]))*(y+noise)
            actual=M(rows[k])*coeff
            need(all(abs(actual[i,0]-y[i,0])<eps for i in range(7)),"prefix budget")
            reply=actual[7+j,0]+move
            possible=[]
            for m in trio:
                uncertainty=eps*(1+sum(abs(b) for b in selector[m].tolist()[j]))
                residual=abs(reply-(selector[m]*y)[j,0])
                need(residual<uncertainty or residual>uncertainty,"indeterminate")
                if residual<uncertainty:
                    possible.append(m)
            need(possible==[k],"wrong weight")
            ok.append(k)
        counts.append([freq[7+j],ok])
    return counts
if __name__=="__main__":
    forms=alternative()
    data=load("result")
    raw=data["gas"]["hard_input"]
    y=M([[C(R(u).mid(),R(v).mid())] for u,v in raw])
    need(abs(y[0,0]-1)<R("1e-14") and all(abs(y[i,0])<1 for i in range(1,7)),"scale")
    y[0,0]=1
    rows={k:[analytic(k,t,forms[k]) for t in freq] for k in trio}
    transfers=menu(rows)
    high=R("0.475e-6")
    low=R("0.474e-6")
    pairs=hostile(rows,transfers,y,high,low)
    targets=[M([[int(i==j)] for i in range(7)]) for j in range(7)]+[y]
    _,other=matrix_data()
    correct=reader_test(rows,transfers,menu(other),targets,low)
    print(correct,[(p["t"],p["weights"],p["cost"]) for p in pairs])
    save("challenge",dict(split=correct,ties=pairs))
