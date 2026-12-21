"""Count paths in the ordinary binaries independently of instrumentation.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B flags_bound.py
"""
import json
from flags_guest import RAW,FAMILIES,SERVICE
from joint_bound import walker
from joint_bound import loop
from evolve_audit import trajectory
import late_audit
from deadline import requests,inputs


def limits(fns,rotate,compiled):
    invoke=fns['invoke']([])
    advance=fns['advance23']([True])+invoke
    def movement(layer,rebase):
        branch=[layer!=0]
        if layer==0:
            branch.append(not rebase)
            if rebase:
                branch+=loop(8)
        branch.append(rotate)
        if compiled:
            for which in range(5):
                branch.append(which==layer)
                if which==layer:
                    break
            return advance+fns['move23'](branch)
        if not rotate:
            for special in (3,4,5):
                branch.append(special==layer)
                if layer==special:
                    break
        return advance+fns['move23'](branch+loop(4))
    steps=[movement(i,True) for i in range(6)]
    no_shift=movement(0,False)
    assert steps[0]>=no_shift
    start=fns['advance23']([False])
    end=fns['finish23']([])
    upper=start+7*sum(steps)+end

    def service(kind,pop):
        branch=[not rotate,kind==0]
        if kind:
            branch.append(kind==1)
            for i,k in enumerate(pop):
                branch.append(k==0)
                if k:
                    branch+=loop(k)
                branch.append(i<7)
        return fns['reply23']([])+invoke+fns['read23'](branch)

    maxima=[service(k,[16]*8) for k in range(3)]
    # Across the eight columns the only conditional edges for a mask
    # are skip-empty and repeat-after-clearing-one-set-bit. Verify the
    # additive path length for every possible population of each column.
    lookup={}
    for kind in (1,2):
        base=service(kind,[0]*8)
        extra=[]
        for count in range(17):
            variations=[service(kind,[0]*i+[count]+[0]*(7-i))-base for i in range(8)]
            assert len(set(variations))==1
            extra.append(variations[0])
        assert extra==sorted(extra) and base+8*extra[16]==maxima[kind]
        lookup[kind]=(base,extra)
    def reply(kind,masks):
        if kind==0:
            return maxima[0]
        base,extra=lookup[kind]
        return base+sum(extra[m.bit_count()] for m in masks)
    print('rotate' if rotate else 'fixed','start',start,'layers',steps,'unshifted',no_shift,
          'finish',end,'interval upper',upper,'reply maxima',maxima)
    assert max(maxima)<=5000
    return upper,max(steps),reply,steps,no_shift,start,end


def origins(x):
    # Recover the branch taken at each stage from independent wide scores.
    _,base,_=late_audit.advance(x,64,0,None)
    choices=[]
    for t,field in enumerate(trajectory(x,64)):
        if t==42:
            break
        bias=0
        if t%6==0:
            delta=min(field[:2])-base
            assert delta>=0 and delta%2==0
            bias=max(0,2*delta-128)
            choices.append(bool(bias))
        base=2*base+bias
    assert len(choices)==7 and not choices[0]
    return choices


def audit():
    late_audit.octet,late_audit.upper=late_audit.prepare()
    raw=json.loads(RAW.read_text())
    bounds={}
    for family in FAMILIES:
        funcs={k:walker(raw['functions'][family][k]) for k in SERVICE}
        print(family)
        bounds[family]=[limits(funcs,i,family.endswith('compiled')) for i in (False,True)]
    for family in ('loop','compiled'):
        for i in (0,1):
            limit=bounds[family][i][0]
            assert limit<=7800
            assert bounds['old'+family][i][0]-limit==7*6*4*7
    for b in raw['boots']:
        predicted={}
        spans={}
        for job,x in enumerate(inputs(b['seed'],64)):
            shifts=origins(x)
            hits={(law,ctrl):[] for law in range(5) for ctrl in range(2)}
            for law,ctrl,t,kind,point,masks in requests(b['seed'],64,job):
                hits[law,ctrl].append(t)
                for family in FAMILIES:
                    for i,(_,_,reply,*_) in enumerate(bounds[family]):
                        key=(family,law,ctrl,i)
                        predicted[key]=max(predicted.get(key,0),reply(kind,masks))
            for family in FAMILIES:
                for i,(upper,_,_,steps,short,first,last) in enumerate(bounds[family]):
                    prefix=[first]
                    for shift in shifts:
                        for r,cost in enumerate(steps):
                            prefix.append(prefix[-1]+(short if r==0 and not shift else cost))
                    prefix.append(prefix[-1]+last)
                    assert prefix[-1]<=upper-(steps[0]-short)
                    for (law,ctrl),times in hits.items():
                        key=(family,law,ctrl,i)
                        prev=0
                        for t in [*times,43]:
                            spans[key]=max(spans.get(key,0),prefix[t]-prev)
                            prev=prefix[t]
        for (family,law,ctrl,i),value in predicted.items():
            measured=b[family][0]['counted']['serial'].splitlines()
            row=list(map(int,measured[2+law*3+i].split()))
            step,span,reply=[(row[x-1]<<32)+row[x] for x in range(18+12*ctrl,27+12*ctrl,4)]
            assert span==spans[family,law,ctrl,i]
            assert reply==value and span<=bounds[family][i][0] and step<=bounds[family][i][1]
        assert len(predicted)==20*len(FAMILIES)
    print('All interval and reply peaks match ordinary-code paths')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use python3 -B flags_bound.py')
    audit()
