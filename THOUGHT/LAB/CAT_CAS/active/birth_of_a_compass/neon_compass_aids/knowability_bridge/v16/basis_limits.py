"""Check row capacity, sparse correction carries and destructive projection independently.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: bound both normalized-row streams and compare projection, restart and orthogonalization coordinate by coordinate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/basis_limits.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import ctypes as c
import json
import math
from pathlib import Path
import resource
import numpy as np

import basis_build as z
from basis_build import HERE,digest,require,MathUnit,PTR,U32,METHODS

P=134940
SHAPES=(1,31,64,83,P//2,P//2+1,P//2+2,P-1,P)
SEED=0x4b433000


def capacities():
    def max_count(a):
        # At zero shift, |y_i| >= ceil(a*d/16384) is necessary for
        # floor(x)>=a or floor(x)<-a. Maximize over every divisor.
        plain=max((((d+1)**2-1)//((a*d+16383)//16384)**2,d) for d in range(1,65536))
        # With h>0 the true scaled norm is < d+1 and a signed shift
        # changes the magnitude by < 1. (d+1)/(a*d/16384-1) decreases.
        shifted=(32769*16384)**2//(32768*a-16384)**2
        return dict(threshold=a,plain=plain[0],divisor=plain[1],shifted=shifted,cap=max(plain[0],shifted))
    row=[max_count(a) for a in (126,510,128)]
    require(row[0]["cap"]+row[1]["cap"]==18248 and row[2]["cap"]==16640,"Unproved capacity")
    return row


def scaled(v):
    x=v.astype(np.int64)
    norm=max(1,math.isqrt(int(x@x)))
    h=max(0,norm.bit_length()-16)
    inv=16777216//(norm//2**h)
    return h,inv,np.clip((x//2**h*inv)//1024,-32767,32767).astype("<i2")


def code(method):
    old=z.b.ritz.original()
    root=z.section(old,"static uint32_t k2_isqrt64(","static void k2_matvec_int(")
    return ("#include <stdint.h>\n#define LAN_M 36U\n#define LAN_KEEP 8U\n#define K2_MAX_NP 134940U\n"
            "#define K2_MAX_N 520U\n#define K2_MAX_VECS 8U\n#define V16_KEEP_PLAIN 0\n"
            "#define BK_METHOD "+str(METHODS.index(method))+"\n"+root+
            "\n".join((HERE/name).read_text() for name in
                      ("basis_store.h","basis_codec.h","basis_pair.h","basis_limits.h")))


class Call:
    def __init__(self,stack,k):
        u=stack.enter_context(MathUnit(code(k)))
        self.image=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        self.codec=u.function("limits_codec",c.c_int)
        self.load=u.function("limits_load",c.c_int,U32,U32,PTR,U32,U32,PTR)
        self.step=u.function("limits_orth",c.c_int,U32,U32,PTR)
        self.project=u.function("limits_project",c.c_int,U32,PTR,PTR,PTR,PTR,PTR)
        self.bitmap=k.startswith("bitmap")

    def put(self,j,x,h,inv,q):
        actual=np.empty(len(q),dtype="<i2")
        size=self.load(j,len(x),x.ctypes.data,h,inv,actual.ctypes.data)
        expected=0
        if len(x)>P//2:
            if self.bitmap:
                expected=int(np.count_nonzero((q< -128)|(q>127)))
            else:
                expected=sum(int(np.count_nonzero((q< -a)|(q>=a))) for a in (126,510))
        require(size==expected and np.array_equal(q,actual),"Unexpected encoding "+str((j,size,expected)))
        return size


def extreme(engine):
    rows=[]
    for k,d in ((17160,130),(1088,32),(16640,128)):
        x=np.zeros(P,dtype="<i4")
        x[:k]=1
        h,inv,q=scaled(x)
        require(math.isqrt(k)==d and np.count_nonzero(q)==k,"Integer threshold")
        rows.append(engine.put(0,x,h,inv,q))
    # Inputs outside the normalization lemma must still fail without publishing.
    x=np.full(P,32767,dtype="<i4")
    out=np.full(P,-32,dtype="<i2")
    require(engine.load(0,P,x.ctypes.data,0,1024,out.ctypes.data)==-1 and np.all(out==-32),"Overlong row")
    return rows


def orthogonal(q,x):
    y=x.astype(np.int64)
    wraps=0
    for _ in range(2):
        for row in q:
            a=row.astype(np.int64)
            dot=int(a@y)
            factor=((dot//16384+2**31)%2**32)-2**31
            t=y-(a*factor//16384)
            wraps+=int(np.count_nonzero((t< -2**31)|(t>=2**31)))
            y=t.astype("<i4").astype(np.int64)
    return y.astype("<i4"),wraps


def test(engines,n,seed):
    rng=np.random.default_rng(seed)
    q=np.empty((36,n),dtype="<i2")
    peak={k:0 for k in engines}
    for j in range(36):
        raw=rng.integers(-65536,65536,size=n,dtype="<i4")
        if j<6:
            # The first rows share negative and positive exceptions,
            # including the same positions in successive directions.
            raw.fill(0)
            raw[:min(n,10)]=[10000,-20000,1234,-23,1,3,100,256,-255,15999][:min(n,10)]
            if j&1:
                raw[::2]*=-1
        if j==9:
            raw.fill(0)
        h,inv,q[j]=scaled(raw)
        for k,engine in engines.items():
            peak[k]=max(peak[k],engine.put(j,raw,h,inv,q[j]))
    x=rng.integers(-2**31,2**31,size=n,dtype="<i4")
    target,wraps=orthogonal(q,x)
    v=rng.integers(-65536,65536,size=(36,36),dtype="<i4")
    order=rng.permutation(36).astype("<u4")
    dots=v[:,order[:8]].astype(np.int64).T@q.astype(np.int64)
    raw=(dots//4096).astype("<i4")
    norm=np.sum(raw.astype(np.int64)**2,axis=1,dtype="<u8")
    expected=np.stack([scaled(t)[2].astype("<i4")*4 for t in raw])
    for key,engine in engines.items():
        y=x.copy()
        require(engine.step(n,35,y.ctypes.data)==1 and np.array_equal(y,target),"Two-pass residual "+key)
        got=np.empty_like(raw,order="C")
        values=np.empty_like(got)
        length=np.empty(8,dtype="<u8")
        require(engine.project(n,v.ctypes.data,order.ctypes.data,got.ctypes.data,
                               values.ctypes.data,length.ctypes.data)==1 and
                np.array_equal(got,raw) and np.array_equal(values,expected) and np.array_equal(norm,length),
                "Ritz projection "+key)
    return dict(n=n,seed=seed,peaks=peak,wraps=wraps,basis=digest(q.tobytes()),residual=digest(target.tobytes()),
                projection=digest(raw.tobytes()),scaled=digest(expected.tobytes()))


def run():
    with ExitStack() as stack:
        engines={k:Call(stack,k) for k in METHODS}
        require(all(e.codec()==65536 for e in engines.values()),"Signed coverage and truncations")
        limits={k:extreme(engine) for k,engine in engines.items()}
        cases=[test(engines,n,SEED+j) for j,n in enumerate(SHAPES)]
    require(all(r["wraps"] for r in cases[-4:]),"Missing signed-wrap control")
    files=(Path(__file__),*(HERE/k for k in ("basis_search.json","basis_limits.h")))
    return dict(signed=65536,images={k:e.image for k,e in engines.items()},cases=cases,bounds=capacities(),
                boundary=limits,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={f.name:digest(f.read_bytes()) for f in files})


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
