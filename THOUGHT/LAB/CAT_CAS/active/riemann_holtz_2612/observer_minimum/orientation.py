"""Two marked modes. Match complete three-site marginals, then predict signals.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B orientation.py --verify
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from orientation_model import TIMES,matched,states,evolve,reorder,full,marginal,check
from orientation_local import moments,infer,complete_four

HERE=Path(__file__).resolve().parent
LOG=HERE/'orientation.json'
FILES=['ORIENTATION_PLAN.md','orientation.py','orientation_local.py','orientation_model.py',
       'propagation_model.py','singlet.py','singlet_check.py']


def top(D):
    x=abs(D)
    i=np.arange(x.shape[-1])
    x[...,i,i]=-np.inf
    ordered=np.sort(x,axis=-1)
    return np.where(ordered[...,-1]-ordered[...,-2]>1e-9,x.argmax(axis=-1),-1)


def compare(a,b):
    valid=(a>=0)&(b>=0)
    return dict(total=int(a.size),strict=int(valid.sum()),ties=int((~valid).sum()),
                switches=int(((a!=b)&valid).sum()))


def rounded(a):
    return np.where(abs(a)<1e-11,0,a).round(10).tolist()


def local_test(n,a,D,single,paired):
    phi=full(n,a)
    low=np.zeros_like(D)
    for i in range(n):
        for j in range(n):
            sites=list(dict.fromkeys([0,1,i,j]))
            r=len(sites)
            k,l=sites.index(i),sites.index(j)
            rho=marginal(phi,n,sites)
            v,_,h=moments(rho,r)
            if paired:
                check(v[::2,:h],v[1::2,:h])
            if n==4 and r==4:
                check(complete_four(rho),v)
            for second,truth in [(0,single),(.5,D)]:
                estimate,partial=infer(v,r,k,l,second)
                check(estimate,truth[:,:,i,j])
                if not second or r<4:
                    check(partial,estimate)
                if second:
                    low[:,:,i,j]=partial
    return low


def audit(n,a,paired=False):
    D=evolve(n,a)
    one=evolve(n,a,second=0)
    low=local_test(n,a,D,one,paired)
    # Test cyclic site relabeling including both distinguished modes.
    order=[n-1]+list(range(n-1))
    rotated=evolve(n,reorder(n,a,order),1,2)
    check(rotated,D[:,:,order,:][:,:,:,order])
    return D,one,low


def fresh(n):
    a=states(n)
    D,one,low=audit(n,a)
    mask=~np.eye(n,dtype=bool)
    rest=np.eye(n,dtype=bool)
    rest[:2,:]=True
    rest[:,:2]=True
    check((D-low)[:,:,rest],0)
    rows=[]
    for t in range(len(TIMES)):
        residual=(D[t]-low[t])[:,~rest]
        rows.append(dict(four_term_rms=round(float(np.mean(residual**2)**.5),10),
                         responses=D[t][:,mask].size,
                         truncation=compare(top(D[t]),top(low[t])),
                         strict_winners=int((top(D[t])>=0).sum())))
    return dict(first_seed=81000+1000*n,states=len(a),times=rows,
                winners=top(D).tolist(),example=rounded(D[:,0,2,:]))


def collision_test(n):
    a,labels=matched(n)
    D,one,low=audit(n,a,True)
    check(one[:,::2],one[:,1::2])
    check(low[:,::2],low[:,1::2])
    diff=D[:,::2]-D[:,1::2]
    # If the four labels are not distinct, both routes must agree.
    check(diff[:,:,:2,:],0)
    check(diff[:,:,:,:2],0)
    check(diff.diagonal(axis1=2,axis2=3),0)
    results=[]
    group=len(labels)//(n*(n-1))
    for g in range(group):
        start=g*n*(n-1)
        ix=slice(start,start+n*(n-1))
        sub=diff[:,ix]
        plus=D[:,::2][:,ix]
        minus=D[:,1::2][:,ix]
        W=top(plus)
        V=top(minus)
        all_rows=[]
        for t in range(len(TIMES)):
            all_rows.append(dict(winners=compare(W[t],V[t]),
                separated=int((abs(sub[t])>1e-8).sum()),
                maximum_gap=round(float(abs(sub[t]).max()),10)))
        label=labels[start]
        # Save one deterministic witness, preferring pi/2, plus all
        # placement, source and time winner indices for the complete panel.
        example=None
        for condition in ('switch','signal'):
            for t in (2,1,3,4,5):
                if condition=='switch':
                    good=(W[t]!=V[t])&(W[t]>=0)&(V[t]>=0)
                else:
                    good=abs(sub[t]).max(axis=-1)>1e-8
                if good.any():
                    h,i=map(int,np.argwhere(good)[0])
                    entry=2*(start+h)
                    order=labels[start+h]['order']
                    phi=full(n,a[entry:entry+2])
                    j=int(np.argmax(abs(sub[t,h,i])))
                    sites=[0,1,i,j]
                    assert len(set(sites))==4
                    v,_,m=moments(marginal(phi,n,sites),4)
                    example=dict(kind=condition,time=t,order=order,sender=i,receiver=j,
                        plus=rounded(plus[:,h,i]),minus=rounded(minus[:,h,i]),
                        one=rounded(one[:,entry,i]),shared=rounded(v[0,:m]),quartets=rounded(v[:,m:]))
                    break
            if example:
                break
        results.append(dict(p=label['p'],theta=label['theta'],example=example,by_time=all_rows,
             pooled=compare(W[1:],V[1:]),orders=[r['order'] for r in labels[ix]],
             plus=W.tolist(),minus=V.tolist()))
        print(n,label['p'],label['theta'],results[-1]['pooled'],all_rows[2],flush=True)
    return results


def main():
    data=dict(inputs={k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in FILES},
              times=['0','pi/6','pi/2','pi','3pi/2','2pi'],fresh={},matched={})
    for n in (6,8):
        data['matched'][str(n)]=collision_test(n)
    for n in (4,6,8,10):
        item=data['fresh'][str(n)]=fresh(n)
        print('fresh',n,item['times'][2],flush=True)
    doc=json.dumps(data,sort_keys=True,separators=(',',':'))+'\n'
    if sys.argv[1]=='--record':
        with LOG.open('x') as f:
            f.write(doc)
    assert LOG.read_text()==doc
    print('Verified',hashlib.sha256(doc.encode()).hexdigest())


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B orientation.py --verify')
    main()
