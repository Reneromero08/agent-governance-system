"""Retain earlier evidence and check the consequence of changing one measurement.

FRAME: readout
OFF-FRAME: prediction from distributed aggregate measurements of archived bits
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_latticework.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use the consequences of an invented measurement to construct another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with anonymous data sources
"""
from collections import defaultdict

import numpy as np
from latticework import learn,compile_layer


def walk(state,x,layer):
    bit,left,right = np.asarray(layer).T
    b = x[np.arange(len(x)),bit[state]]
    return np.where(b,right[state],left[state])


def count(x,y,s):
    # Independently form totals and sums rather than enumerating five-way keys.
    rows = np.zeros((64,16),dtype=int)
    key = (np.arange(len(x))//3854*16+s)*2+y
    np.add.at(rows,key,x)
    total = np.bincount(key,minlength=64)
    return np.stack((total[:,None]-rows,rows),-1).reshape(2,16,2,16,2).transpose(0,1,3,4,2)


def check(mode,x,y,test,pred,program,inputs):
    log = iter(inputs)
    fresh = learn(mode,lambda _: next(log))
    assert next(log,None) is None and fresh==program
    noise = 0
    states = np.zeros(len(x),dtype=int)
    target = np.zeros(len(test),dtype=int)
    mirror = 15-states
    reverse = 15-target
    for i,table in enumerate(inputs):
        assert np.array_equal(count(x,y,states),table)
        noise += int(not np.array_equal(count(x,y,mirror)[:,::-1],table))
        if i==len(inputs)-1:
            break
        layer = fresh['layers'][i]
        flipped = [[j,15-a,15-b] for j,a,b in reversed(layer)]
        states,target = walk(states,x,layer),walk(target,test,layer)
        mirror,reverse = walk(mirror,x,flipped),walk(reverse,test,flipped)
    p = np.bincount(states[y==1],minlength=16)
    n = np.bincount(states,minlength=16)
    forecast = np.rint((p+1)*4096/(n+2)).astype(int)
    assert forecast.tolist()==fresh['forecast'] and np.array_equal(forecast[target],pred)
    return noise+int(not np.array_equal(forecast[::-1][reverse],pred))


def different(a,b):
    return len(np.unique(16*a+b))>min(len(np.unique(a)),len(np.unique(b)))


def proposals(words,x,y,key,layer,prev):
    # Within each stratum the current instruction has a single coordinate.
    # Group low/high records in pairs with opposite outcomes on that edge.
    labels = np.unique(key,return_inverse=True)[1]
    j,left,right = np.asarray(layer).T[:,prev]
    active = np.flatnonzero(left!=right)
    edges = defaultdict(lambda:[[],[]])
    for i in active.tolist():
        b = int(x[i,j[i]])
        low = int(words[i]) ^ (b<<int(j[i]))
        sign = b^int(y[i])
        edges[(int(labels[i]),low,sign)][b].append(i)
    pairs = defaultdict(lambda:[[],[]])
    for (group,_,sign),(a,b) in edges.items():
        if a and b:
            pairs[group][sign].extend(zip(a,b))
    proposals = []
    for group,(ab,ba) in pairs.items():
        if not ab or not ba:
            continue
        # To avoid cancellation, choose a coordinate with opposite constant
        # readings on two pools of edges. Every selected row occurs just once.
        a,b = np.array(ab),np.array(ba)
        u,v = x[a[:,0]],x[b[:,0]]
        na,nb = u.sum(0),v.sum(0)
        capacities = np.stack([np.minimum(len(a)-na,nb),np.minimum(na,len(b)-nb)])
        bit,k = divmod(int(capacities.argmax()),16)
        n = int(capacities[bit,k])
        if n:
            aa,bb = a[u[:,k]==bit][:n],b[v[:,k]!=bit][:n]
            swaps = np.column_stack([aa,bb])
            proposals.append((-n,group,swaps))
    for _,_,moves in sorted(proposals,key=lambda p:p[:2])[:16]:
        yield moves


def certify(x,y,alt,moves,key,history,extra,inputs):
    idx = moves.ravel()
    assert len(idx)==len(set(idx))
    assert (key[moves]==key[moves[:,:1]]).all()
    assert (y[moves]==np.array([0,1,1,0])).all()
    assert (x[moves[:,0]]+x[moves[:,3]]==x[moves[:,1]]+x[moves[:,2]]).all()
    assert np.array_equal(np.flatnonzero(alt!=y),np.sort(idx))
    for state,table in zip(history,inputs,strict=True):
        assert np.array_equal(count(x,alt,state),table)
    assert np.array_equal(count(x,alt,extra),count(x,y,extra))


def causality(x,y,program,inputs):
    words = x@(1<<np.arange(16))
    states = [np.zeros(len(x),dtype=int)]
    keys = [np.arange(len(x))//3854]
    layers = program['layers']
    for layer in layers:
        keys.append(16*keys[-1]+states[-1])
        states.append(walk(states[-1],x,layer))
    best = []
    calls = 0
    starts = []
    for start in range(1,8):
        if 8-start<=len(best):
            break
        extra = states[0]
        chain = []
        for t in range(start,8):
            key = 16*keys[t]+extra
            for moves in proposals(words,x,y,key,layers[t-1],states[t-1]):
                alt = y.copy()
                alt[moves.ravel()] ^= 1
                changed = count(x,alt,states[t])
                assert not np.array_equal(changed,inputs[t])
                counter = compile_layer(changed,'live',t)
                calls += 1
                rival = walk(states[t],x,counter)
                if not different(rival,states[t+1]):
                    continue
                certify(x,y,alt,moves,key,states[:t],extra,inputs[:t])
                # Verify the full prefix again from the alternate bank.
                cold = states[0]
                for i in range(t+1):
                    rebuilt = compile_layer(count(x,alt,cold),'live',i)
                    assert rebuilt==(layers[i] if i<t else counter)
                    cold = walk(cold,x,rebuilt)
                assert np.array_equal(cold,rival)
                chain.append(dict(read=t,switch=moves.tolist(),alternate=counter,
                                  changed_counts=int((changed!=inputs[t]).sum())))
                extra = rival
                break
            else:
                break
        starts.append([start,len(chain)])
        if len(chain)>len(best):
            best = chain
    return dict(depth=len(best),links=best,starts=starts,candidates=calls)
