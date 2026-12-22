"""Propagate all executable prefixes and predict the next partition split.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_continuations.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, falsifying partition closure and reusing experimental continuations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from functools import lru_cache
import numpy as np

from coframe import OPS, pressure, menu
from rival_worlds import add, wiring, candidates


@lru_cache(maxsize=2048)
def gains(net,moves,d,block):
    """Destination-indexed recurrence, slot zero is permanently empty."""
    h = 2*d+1
    idx = np.zeros((1+len(moves),3,d+1),dtype=np.int64)
    for j,move in enumerate((None,)+moves):
        tab = np.array(net if move is None else add(net,*move))
        if block is not None:
            x,a,y = block
            assert tab[x,a]==y and tab[y,a]==x
            tab[x,a] = tab[y,a] = -1
        idx[j,:,1:len(tab)+1] = tab.T+1
    starts = np.zeros_like(idx)
    starts[:,:,1] = 1
    value = np.zeros(len(idx),dtype=np.int64)
    for t in range(h):
        ends = np.take_along_axis(starts,idx,axis=2)
        count = ends.sum(axis=(1,2))
        value += count << (h-1-t)
        starts = ends.sum(axis=1,keepdims=True)-ends
    assert np.all(value>=value[0]) and np.all(count>=count[0])
    return tuple(zip((value[1:]-value[0]).tolist(),(count[1:]-count[0]).tolist()))


def offers(log,machine,d,cut,absorb):
    edges = machine['edges']
    block = None
    view = edges
    if absorb is not None:
        r = log[absorb]
        u,a,v = log[r['parent']]['state'],r['word'][-1],r['state']
        block = (u,OPS.index(a),v)
        view = [dict(row) for row in edges]
        for x in {u,v}:
            del view[x][a]
    # Stopped mass at a censored edge dies instead of becoming a proposal.
    stopped,total = pressure(dict(edges=view),d)
    if block is not None:
        for x in {block[0],block[2]}:
            stopped.pop((x,OPS[block[1]]),None)
    options = menu(log,edges,stopped,cut)
    moves,spans = [],{}
    for w,(i,m) in options.items():
        x,a = log[i]['state'],w[-1]
        if a in edges[x]:
            continue
        start = len(moves)
        moves.extend((x,OPS.index(a),y) for y in candidates(edges,x,a,d))
        assert start<len(moves)
        spans[w] = (start,len(moves))
    scores = gains(wiring(edges),tuple(moves),d,block)
    data = {}
    n = len(edges)
    for w,(l,r) in spans.items():
        x,a,_ = moves[l]
        i,m = options[w]
        fresh = moves[r-1][-1]==n
        old = r-l-int(fresh)
        branch = scores[r-1] if fresh else (0,0)
        back = tuple(sum(p[k] for p in scores[l:l+old])/max(old,1) for k in (0,1))
        scale = total*(2*d+1)
        tokens = [[float(a==k) for k in range(3)]+[x/d,float(x==0),i/(2*d),len(w)/(2*d),1.],
                  [n/d,len(edges[x])/3,old/d,float(fresh),float(old==0),
                   len(options)/(3*d),sum(map(len,edges))/(3*d),1.],
                  [(len(log)-1)/(2*d),m/total,branch[0]/scale,back[0]/scale,
                   branch[1]/total,back[1]/total,(branch[0]-back[0])/scale,1.]]
        data[w] = ((x,a),n,tokens,old,fresh,back,branch)
    return options,data,len(moves)


def choose(model,arm,options,data):
    ps = (model([v[2] for v in data.values()]).detach().tolist()
          if model is not None and data else [.5]*len(data))
    beliefs = {}
    k = int(arm=='terminal')
    ranks = {w:(0,-m,w) for w,(_,m) in options.items()}
    for w,p in zip(data,ps,strict=True):
        _,_,_,old,fresh,back,branch = data[w]
        p = p if old and fresh else float(fresh)
        beliefs[w] = p
        value = p*branch[k]+(1-p)*back[k]
        ranks[w] = (-round(value,8),-options[w][1],w)
    w = min(ranks,key=ranks.get)
    return w,beliefs.get(w)
