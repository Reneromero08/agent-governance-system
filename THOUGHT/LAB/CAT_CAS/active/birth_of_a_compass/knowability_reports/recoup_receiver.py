"""Minimal independent recipient. No model history, calibration labels, fitting code or sender tape.

FRAME: readout
OFF-FRAME: exact loan return across a CatOS model change
CARRIER: catalytic_tape
REPRO: bash audit_recoup.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a learned failure measurement into a portable recovery experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace and coding interface, no hardware or space bound
"""
import struct
import numpy as np


def unpack(packet):
    # Public CAT_CHAT receiver convention for this deployment.
    frame = np.linalg.qr(np.random.default_rng(118090).normal(size=(32,32)))[0]
    words = np.rint(np.frombuffer(packet[:256],'<f8')@frame.T)
    data = b''.join(int(i).to_bytes(5,'little') for i in words)
    if data[:4]!=bytes((1,3,13,3)):
        raise ValueError('expected the frozen 3-question shear program')
    prior = struct.unpack_from('<13I',data,4)
    if prior[:11]!=(5,2,0,129,0,0,0,0,4907,0,0):
        raise ValueError('expected the transferred residual and column score')
    limit = struct.unpack('<d',struct.pack('<II',*prior[-2:]))[0]
    tests = [struct.unpack_from('<BBf',data,56+6*i) for i in range(3)]
    if [t[:2] for t in tests]!=[(0,14),(1,6),(0,7)]:
        raise ValueError('unrecognized predicates')
    pos = 256
    records = []
    while pos<len(packet):
        n, = struct.unpack_from('<I',packet,pos)
        pos += 4
        records.append(packet[pos:pos+n])
        pos += n
    if pos!=len(packet) or len(records)!=2:
        raise ValueError('bad batch')
    return (limit,*[t[2] for t in tests]),records


def symbols(msg):
    n,t = struct.unpack('<II',msg[:8])
    if len(msg)!=8+n+t or t%8:
        raise ValueError('length')
    data = msg[8:8+n]+bytes(8)
    escapes = iter(struct.iter_unpack('<q',msg[8+n:]))
    x = int.from_bytes(data[:4],'big')
    pos = 32
    # Half-open intervals. Each update adapts only the addressed leaf.
    left,right = 0,1<<32
    freq = [[1]*4 for _ in range(4)]
    def one(key):
        nonlocal left,right,x,pos
        row = freq[key]
        width = right-left
        total = sum(row)
        acc = 0
        start = left
        for i,f in enumerate(row):
            acc += f
            stop = left+width*acc//total
            if x<stop:
                break
            start = stop
        if not start<=x<stop:
            raise ValueError('invalid symbol')
        left,right = start,stop
        row[i] += 2
        while True:
            if right<=2**31:
                bias = 0
            elif left>=2**31:
                bias = 2**31
            elif left>=2**30 and right<=3*2**30:
                bias = 2**30
            else:
                break
            x = 2*(x-bias)+((data[pos//8]>>(7-pos%8))&1)
            left,right = 2*(left-bias),2*(right-bias)
            pos += 1
        return (0,1,-1)[i] if i<3 else next(escapes)[0]
    return one


def recover(endpoint,matrices,program,record):
    # endpoint is int64 in Q16 units. matrices come from B only.
    current = endpoint.copy()
    limit,edge,sign,level = program
    half = current.shape[1]//2
    decode = symbols(record)
    table = np.zeros((4,4),dtype=np.int64)
    flips = []
    for j in reversed(range(len(matrices))):
        v = current[:,half:] if j%2 else current[:,:half]
        y = current[:,:half] if j%2 else current[:,half:]
        m = matrices[j]
        z = (v[:,:,None]*m).sum(axis=1)
        q = np.rint(z)
        r = z-q
        strength = np.linalg.norm(m,axis=1)/np.maximum(np.abs(limit-np.abs(r)),1e-12)
        leaf = np.where(np.abs(r).astype('f4')>edge,
                        np.where(r.astype('f4')>sign,2,1),
                        np.where(strength.astype('f4')>level,3,0))
        delta = np.fromiter((decode(a) for a in leaf.ravel().tolist()),
                            dtype=np.int64,count=leaf.size).reshape(y.shape)
        y += delta-q.astype(np.int64)
        label = np.select([delta==0,delta==1,delta==-1],[0,1,2],default=3)
        table += np.bincount((leaf*4+label).ravel(),minlength=16).reshape(4,4)
        for i,k in np.argwhere(delta):
            flips.append([int(i),j,int(k),float(z[i,k]),int(delta[i,k]),int(leaf[i,k])])
    return current,table,flips
