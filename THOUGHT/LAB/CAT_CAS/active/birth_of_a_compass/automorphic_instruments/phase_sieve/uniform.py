"""Post-test, deterministic interval bounds on observation schedules alone.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read simultaneous good-prime losses in a noisy critical-line phase
OFF-FRAME: known gamma family, bounded conductor and erasures, unit local roots with real sum and determinant
"""
from sieve import design,bases,increments,budget,need,arb,arb_mat,pi,up,record,get,protect,ticks,np
def uniform(info,keep):
    columns,bound,targets,tail,A,F=info
    inds=[j for j in range(len(keep)-1) if keep[j] and keep[j+1]]
    scales=np.array(bound,dtype=float)
    B=np.diff(F,axis=0)[inds]*scales
    G=B.T@B+0.002**2*np.eye(len(scales))
    P=scales[targets,None]*np.linalg.solve(G,B.T)[targets]
    # Difference the interval columns, never floating point rows. Recompute D^T P exactly.
    PA=arb_mat(P.tolist())
    H=arb_mat([[A[j+1,h]-A[j,h] for h in range(len(columns))] for j in inds])
    C=PA*H
    costs={}
    for i,h in enumerate(targets):
        e=[abs(C[i,k]-int(k==h))*u for k,u in enumerate(bound)]
        leak=e[0]+sum(sorted([sum(e[k] for k,(d,_) in enumerate(columns) if d==b).upper()
                        for b in bases()],reverse=True)[:4])
        row=[arb(0) for _ in keep]
        for l,j in enumerate(inds):
            row[j]-=PA[i,l]
            row[j+1]+=PA[i,l]
        radius=leak+sum(map(abs,row))*(arb(2)/10000+tail)
        costs[columns[h]]=radius.upper()
    # Two compatible ideal models differ in each coefficient by at most twice its radius.
    diamLog=2*costs[1,0]
    trace=det=arb(0)
    for b in bases():
        diameter=arb(b).sqrt()*costs[b,1]
        trace=max(trace,diameter.upper())
        det=max(det,(2*diameter+b*costs[b,2]).upper())
    return dict(adjacent=len(inds),log=up(diamLog),trace=up(trace),det=up(det),
                conductor=bool(diamLog<(arb(1024)/1023).log()),support=bool(det<1),
                integral=bool(trace<1))
if __name__=="__main__":
    info=design()
    protect(["angles"],"uniform")
    patterns={tuple(x is not None for x in r) for r in get("angles")}
    panels=[uniform(info,k) for k in sorted(patterns)]
    full=uniform(info,[True]*len(ticks))
    stats={k:max(p[k] for p in panels) for k in ("log","trace","det")}
    print("actual",len(panels),stats,"full",full)
    need(all(x["support"] and x["integral"] and x["conductor"] for x in panels+[full]),"limits")
    record("uniform",dict(patterns=panels,complete=full,worst=stats,
                          columns=len(info[0]),tail=up(info[3])))
