"""Cross-check group decoding and signed floor products at extreme counts.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: exercise aliased endpoints, floor carries, maximum pivot degree and signed low words
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: apply the signed pair product, steer the dirty-tape solver, restore and verify all primary words
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/multiplicity_limits.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from collections import Counter
from contextlib import ExitStack
import ctypes as c
import itertools
import json
from pathlib import Path
import random
import struct

import multiplicity_search as search
from multiplicity_search import b,p,require,HERE,digest

# Expose decoded entries only to these tests.
OBSERVE=r"""
int expand_pairs(unsigned n, int16_t *out) {
    unsigned total=0;
    for (unsigned a=0;a<n;++a) {
        unsigned p=g_k2_piv_off[a],end=g_k2_cur_p[a]&~MULT_FLAG;
        if (end<p || end>g_k2_piv_off[a+1]) return -1;
        while (p<end) {
            if (!g_k2_piv_w[p] && p+1>=end) return -1;
            MPGroup r=mp_get(&p);
            if (r.u>=n || r.v>=n || !(r.plus+r.minus)) return -1;
            if (r.plus+r.minus>3U*K2_MAX_M-total) return -1;
            for (unsigned i=0;i<r.plus+r.minus;++i) {
                out[4*total]=(int16_t)a;
                out[4*total+1]=(int16_t)r.u;
                out[4*total+2]=(int16_t)r.v;
                out[4*total+3]=i<r.plus?1:-1;
                ++total;
            }
        }
        if (total!=g_k2_piv_off[a+1]) return -1;
    }
    return (int)total;
}
"""


def low(v):
    return (v+2**31)%2**32-2**31


def oracle(n,rows,words,exact):
    # Keep orientations and signs separate. Sum over all ordered pairs,
    # subtracting the self occurrence, then halve the doubled result.
    keys=list(itertools.combinations(range(n),2))
    x=dict(zip(keys,words,strict=True))
    y=Counter()
    by=[Counter() for _ in range(n)]
    for r in rows:
        for j in range(3):
            by[r[j]][r[(j+1)%3],r[(j+2)%3],r[3]]+=1
    def coord(i,j):
        return (i,j) if i<j else (j,i)
    for terms in by:
        degree=sum(terms.values())
        if degree<2:
            continue
        weight=max(1,1024//(degree+2) if exact else 512//(degree+4))
        if exact:
            sa=sum(w*x.get(coord(i,j),0)*count for (i,j,w),count in terms.items())
            for (i,j,w),count in terms.items():
                a=coord(i,j)
                y[a]+=2*count*(w*weight*(sa-w*x.get(a,0))//32)
        for (i,j,w),c1 in terms.items():
            for (k,l,s),c2 in terms.items():
                if not exact and {i,j}&{k,l}:
                    continue
                times=c1*(c2-int((i,j,w)==(k,l,s)))
                even=[(i,k,j,l),(i,l,j,k)]
                if not exact:
                    even.append((i,j,k,l))
                for a,b0,h,t in even:
                    u,v=coord(a,b0),coord(h,t)
                    for dest,src in ((u,v),(v,u)):
                        y[dest]+=times*(low(weight*w*s*x.get(src,0))//(16 if exact else 32))
    require(all(y[k]%2==0 for k in keys),"Unpaired sum")
    return struct.pack(f"<{len(keys)}i",*(low(y[k]//2) for k in keys))


def cases():
    r=random.Random(0x4b43a000)
    for d in (1,2,3,7,8,9,16,17,31,127,128,255,256,511,512,1021,1022,1600,3200):
        for n in (1,3,5,19):
            triples={1:[(0,0,0)],3:[(0,1,1),(0,1,2),(0,0,2)],
                     5:[(0,1,2),(0,3,4)],19:[tuple(r.sample(range(19),3)) for _ in range(9)]}[n]
            rows=[]
            for j in range(d):
                a=list(triples[j%len(triples)])
                r.shuffle(a)
                rows.append((*a,r.choice((-1,1))))
            yield n,rows
    yield 5,[(0,1,2,1)]*1600+[(0,3,4,1)]*1600
    yield 520,[(519,0,1,1),(519,3,4,-1),(519,0,1,-1),(519,5,6,1)]*800


def key(row):
    a,u,v,w=row
    return a,min(u,v),max(u,v),w


def run():
    results=[]
    with ExitStack() as stack:
        funcs={}
        images={}
        for method in b.ROUTES:
            u=stack.enter_context(b.MathUnit(b.vectors(method)+OBSERVE))
            funcs[method]=(u.function("setup",c.c_int,b.U32,b.U32,b.PTR),
                           u.function("product",None,b.U32,b.U32,b.PTR,b.PTR,b.PTR,b.U32),
                           u.function("expand_pairs",c.c_int,b.U32,b.PTR))
            images[method]=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        for n,rows in cases():
            m=len(rows)
            size=n*(n-1)//2
            words=[(1,-1,-2147483648,2147483647,3,65535)[j%6] for j in range(size)]
            q=[(-32768,32767,1,-1,3,-7)[j%6] for j in range(size)]
            answers=oracle(n,rows,words,False),oracle(n,rows,[4*x for x in q],True)
            flat=[x for row in rows for x in row[:3]]+[row[3] for row in rows]
            data=struct.pack(f"<{len(flat)}h",*flat)
            want=Counter(key((row[j],row[(j+1)%3],row[(j+2)%3],row[-1])) for row in rows for j in range(3))
            v=struct.pack(f"<{size}i",*words)
            raw=struct.pack(f"<{size}h",*q)
            guard=b"\xa3"*32
            for setup,call,expand in funcs.values():
                require(setup(n,m,data)==1,"Setup")
                records=(c.c_int16*(12*m))()
                require(expand(n,records)==3*m and
                        Counter(map(key,struct.iter_unpack("<4h",bytes(records))))==want,"Incidence recovery")
                for exact,answer in enumerate(answers):
                    buf=(c.c_uint8*(64+size*4)).from_buffer_copy(guard+b"\xcc"*(size*4)+guard)
                    call(n,exact,v,raw,c.byref(buf,32),1)
                    require(bytes(buf)==guard+answer+guard,"Independent arithmetic "+str((n,m,exact)))
            results.append([n,m,digest(data+v+raw),*map(digest,answers)])
    files=(Path(__file__),HERE/"multiplicity_search.json")
    return dict(rows=results,images=images,sources={p.name:digest(p.read_bytes()) for p in files})


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
