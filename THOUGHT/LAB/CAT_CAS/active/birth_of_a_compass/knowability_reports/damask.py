"""Streaming instrument compiler. Only the calibrated response law enters design.

FRAME: readout
OFF-FRAME: one-pass observation of the Repair Geometry sensor
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_damask.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve downstream decisions by revising the measurement itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with the published simulated sensor
"""
import numpy as np

WORDS = np.arange(2048)
BITS = (WORDS[None,:] >> np.arange(11)[:,None]) & 1
N = 2048
MODES = ('live','ward','first','plain','last','full')


def run(table,bits,start=0):
    state = np.full(bits.shape[1],start,dtype=int)
    for step,observations in zip(table,bits,strict=True):
        state = step[2*state+observations]
    return state


def costs(a,b):
    # Price of each proposed merge with the rest of the stream still readable.
    p,q = a[...,0],b[...,0]
    diff = a[...,1:]/p[...,None]-b[...,1:]/q[...,None]
    return np.round((p*q/(p+q)*(diff*diff).sum(-1)).sum(-1),14)


def ward(rows):
    program = np.zeros((11,32),dtype=int)
    state = np.zeros(N,dtype=int)
    for j,bits in enumerate(BITS):
        inputs = 2*state+bits
        size = int(inputs.max()+1)
        labels = np.arange(size)
        if size>16:
            cells = np.zeros((size,1<<(10-j),12))
            np.add.at(cells,(inputs,WORDS>>(j+1)),rows)
            assert np.all(cells[:,:,0]>0)
            edges = np.full((size,size),np.inf)
            lo,hi = np.triu_indices(size,1)
            edges[lo,hi] = costs(cells[lo],cells[hi])
            active = np.ones(size,dtype=bool)
            for _ in range(size-16):
                a,b = divmod(int(edges.argmin()),size)
                assert active[a] and active[b] and a<b
                cells[a] += cells[b]
                labels[labels==b] = a
                active[b] = False
                edges[b,:] = edges[:,b] = np.inf
                others = np.flatnonzero(active & (np.arange(size)!=a))
                edges[np.minimum(others,a),np.maximum(others,a)] = costs(cells[a],cells[others])
            labels = np.unique(labels,return_inverse=True)[1]
        program[j,:size] = labels
        state = labels[inputs]
    return program


def statistics(rows,ids):
    pool = np.stack([np.bincount(ids,x,minlength=16) for x in rows.T],axis=1)
    means = pool[:,1:]/np.where(pool[:,:1]>0,pool[:,:1],1.)
    fisher = pool[:,1:].T @ means
    adjust = np.linalg.inv(np.eye(11)+N*fisher)
    return means,adjust,float(np.trace(adjust)),float(np.trace(fisher))


def revise(seed,rows,plain):
    program = seed.copy()
    y = rows[:,1:]/rows[:,:1]
    stats = statistics(rows,run(program,BITS))
    history = []
    for sweep in range(8):
        inputs = []
        state = np.zeros(N,dtype=int)
        for step,b in zip(program,BITS,strict=True):
            inputs.append(2*state+b)
            state = step[inputs[-1]]
        tail = np.arange(16)[:,None]
        changes = []
        for j in reversed(range(11)):
            centers,a,risk,info = stats
            if plain:
                a = np.eye(11)
            # Every possible destination has a known terminal code for every suffix.
            destinations = tail[:,WORDS>>(j+1)]
            target = y @ a.T
            predictions = centers @ a.T
            squared = ((predictions[destinations]-target[None,:,:])**2).sum(2)
            prices = np.stack([np.bincount(inputs[j],err,minlength=32)
                               for err in squared*rows[:,0]])
            proposal = np.round(prices,16).argmin(0)
            trial = destinations[proposal[inputs[j]],WORDS]
            new = statistics(rows,trial)
            gain = new[3]-info if plain else risk-new[2]
            if gain>1e-12:
                program[j] = proposal
                stats = new
                changes.append([j,gain])
            rest = np.arange(2*tail.shape[1])
            incoming = 2*np.arange(16)[:,None]+rest%2
            tail = tail[program[j,incoming],rest//2]
        assert np.array_equal(run(program,BITS),tail[0])
        history.append(dict(sweep=sweep+1,risk=stats[2],info=stats[3],changes=changes,
                            code=program.astype('u1').tobytes().hex()))
        if not changes:
            break
    return history


def build(law,den):
    rows = np.array(law,dtype=float)/float(den)
    assert np.isclose(rows[:,0].sum(),1.)
    seed = ward(rows)
    _,_,risk,info = statistics(rows,run(seed,BITS))
    return dict(seed=seed.astype('u1').tobytes().hex(),risk=risk,info=info,
                learned=revise(seed,rows,False),plain=revise(seed,rows,True))


def read(code):
    table = np.frombuffer(bytes.fromhex(code),dtype='u1').astype(int).reshape(11,32)
    assert table.max()<16
    return table


def programs(plan):
    return dict(live=read(plan['learned'][-1]['code']),ward=read(plan['seed']),
                first=read(plan['learned'][0]['code']),plain=read(plan['plain'][-1]['code']),
                last=np.tile(np.arange(32)%16,(11,1)))


def estimator(rows,ids):
    means,a,_,_ = statistics(rows,ids)
    return means @ a.T*N


def predict(inc,counts):
    return np.rint(4096*np.clip(counts@inc/N,-1.,1.)).astype(int).tolist()
