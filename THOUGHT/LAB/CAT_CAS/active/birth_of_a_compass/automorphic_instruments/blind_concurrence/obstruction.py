"""Post-score obstruction in the dilation space of the level-11 newform.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer complex Euler factors before testing scalar reflection
OFF-FRAME: known primes, at most two exceptional masks, supplied degree cap and gamma family
"""
from check import independent,completed,points,C,need,save,sys,arb,acb,acb_mat,P


def x(s):
    z=acb(2)**(arb(1)/2-s)
    return z+1/z


def challenge():
    # A real quadratic factor from the off-line conjugate pair.
    roots=[x(s) for s in points]
    for j in range(3):
        need(roots[j].imag.contains(0),"real node")
    need(roots[3].conjugate().overlaps(roots[4]) and abs(roots[3].imag)>0,"pair")
    need(all(not a.overlaps(b) for j,a in enumerate(roots) for b in roots[:j]),"distinct")
    def span(s):
        z=acb(2)**(arb(1)/2-s)
        return [z**6*(z+1/z)**j for j in range(6)]
    new=acb(arb(11)/2)
    rows=[span(s) for s in points+[new]]
    need(abs(acb_mat([r[:5] for r in rows[:5]]).det())>0,"five")
    need(abs(acb_mat(rows).det())>0,"six")
    def tilt(s):
        z=acb(2)**(arb(1)/2-s)
        out=z**6
        for a in roots:
            out*=x(s)-a
        return out
    # Expand in z using factors z^2 - x_j z + 1, independent of s.
    cs=[acb(0),acb(1)]
    for a in roots:
        out=[acb(0) for _ in range(len(cs)+2)]
        for j,u in enumerate(cs):
            out[j]+=u
            out[j+1]-=u*a
            out[j+2]+=u
        cs=out
    cs.append(acb(0))
    need(len(cs)==13 and all(v.imag.contains(0) and v.overlaps(cs[12-j]) for j,v in enumerate(cs)),"real reflected")
    row=[]
    raw4=[]
    a,_,_=independent(11,1,0)
    residual=0.
    for p in P:
        chain=[]
        for j,s in enumerate(points):
            z=acb(2)**(arb(1)/2-s)
            u=acb(p)**(-s)
            poly=1 if p==2 else 1+z**12
            delta=acb(0) if p==2 else sum(v*z**m for m,v in enumerate(cs))
            need(abs(tilt(s))<arb("1e-45") and abs(delta)<arb("1e-45"),"zero perturbation")
            base=completed(11,1,0,j)*(1-a[p]*u+int(p!=11)*u*u)
            if p==3:
                need(abs(base)>0,"readable direction")
            value=base*poly
            tick=[int((v.mid()*10**24).floor().unique_fmpz()) for v in (value.real,value.imag)]
            err=abs((poly+delta)*base-acb(*tick)/10**24)
            need(err<arb("1e-18"),"common reply")
            residual=max(residual,float(err.upper()))
            chain.append(tick)
        row.append(chain[:3])
        raw4.append(chain[3])
    request,_=C.plan(row)
    need(request.get("law")==[2,45056],"scale")
    result=C.predict(row,[raw4[P.index(p)] for p in request["ask"]])
    from check import rect,diameter
    for s,k,j in [(points[3],"anchor",3),(points[4],"answer",4)]:
        z=acb(2)**(arb(1)/2-s)
        for shift in (0,1):
            observed=(1+z**12+shift*tilt(s))*completed(11,1,0,j)
            need(rect(result[k]).contains(observed),"shared answer")
    # Direct p=3 deletion on real axis. |normalized coefficient| <= n.
    value=sum(a[i]/arb(i)**new.real for i in range(1,len(a)) if i%3)
    e=arb(0,(arb(len(a)-1)**(-arb(7)/2)*2/7).upper())
    gap=abs((value+acb(e,e))*tilt(new))
    need(gap>arb("1e-7"),"intervention")
    return dict(scale=45056,common_readings=35,worst_tick_residual=residual,
                asked=list(request["ask"]),answer_diameter=diameter(result["answer"]),
                max_perturbation_coordinate=max(float(abs(v).upper()) for v in cs),
                intervention_gap=[float(gap.lower())-1e-12,float(gap.upper())+1e-12])


if __name__=="__main__":
    result=challenge()
    print(result)
    save("obstruction",result,"--check" in sys.argv)
