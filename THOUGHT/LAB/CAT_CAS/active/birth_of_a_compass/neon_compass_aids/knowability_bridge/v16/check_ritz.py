"""Compare the pinned projection block, in-place code and full-size array model.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compare all retained rows, fixed-point normalization and rank inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite workspace reuse on the pinned kernel
CARRIER: catalytic_tape
GEOMETRY: 36 rows, 8 ranks, up to 134940 coordinate pairs
TAPE-NATIVE LOOP: preserve each steering vector before the existing catalytic solve
REPRO: repository Python -B -W error v16/check_ritz.py
HARDWARE DEPENDENCY: none
"""

import hashlib
import json
import math
import re

import numpy as np
import ritz_build as build
from check_reversible import evaluate
from reversible import HERE, require
from verify_chain import sha


def admission():
    code = build.original()
    readers = code[code.index("static inline uint32_t rd_u32"):code.index("static inline uint16_t rd_u16")]
    return evaluate("""#include <stdint.h>
constexpr unsigned HOLO_CAP10_BYTES=224,K2_MAX_N=520,K2_MAX_M=3200;
"""+readers.replace("static inline","constexpr")+"""
constexpr int admit(unsigned op, const uint8_t *pay, unsigned len) {
    if (len<24U+(op==40?224U:0U)) return 0;
"""+build.ADMISSION+r"""
    return 0;
}
constexpr bool test(unsigned op) {
    uint8_t p[254]={};
    unsigned off=op==40 ? 248:24;
    p[0]=3; p[4]=1;
    p[off]=1; p[off+2]=254; p[off+3]=255; p[off+4]=3;
    if (!admit(op,p,off+6) || admit(op,p,off+5) || admit(op,p,off-1)) return false;
    p[off]=4;
    if (admit(op,p,off+6)) return false;
    p[off]=0;
    if (admit(op,p,off+6)) return false;
    p[off+1]=128;
    if (admit(op,p,off+6)) return false;
    p[off+1]=0; p[off]=1; p[1]=3;
    if (admit(op,p,off+6)) return false;
    p[1]=0; p[5]=128;
    return !admit(op,p,off+6);
}
static_assert(test(14) && test(22) && test(24) && test(29) && test(40));
""")


def compare(n,mode):
    old = build.original()
    sqrt = old[old.index("static uint32_t k2_isqrt64"):old.index("static void k2_matvec_int")]
    header = (HERE/"ritz.h").read_text().replace("_Static_assert","static_assert")
    code = re.sub("^static ","static constexpr ",sqrt+header,flags=re.MULTILINE)
    # Avoid evaluating a left shift of a negative signed operand in the
    # historical code. For these saturated values the product fits exactly.
    block = build.block(old).replace("g_k2_x[i] = v << 2;","g_k2_x[i] = v * 4;")
    return evaluate(f"""#include <stdint.h>
constexpr unsigned Np={n},mode={mode},K2_MAX_NP=Np+3,LAN_M=36,LAN_KEEP=8,K2_MAX_VECS=8;
"""+code+r"""
constexpr bool test() {
    int16_t g_k2_Q[36][K2_MAX_NP]={}, q[36][K2_MAX_NP]={}, g_k2_evecs[8][K2_MAX_NP]={};
    int32_t V[36][36]={}, g_k2_x[K2_MAX_NP]={}, got[K2_MAX_NP]={};
    uint32_t ord[36]={}, z=0xbebbde33U+Np+mode;
    for (unsigned j=0; j<36; ++j) {
        ord[j]=(j*7+13)%36;
        for (unsigned i=0; i<K2_MAX_NP; ++i) {
            z=z*1664525U+1013904223U;
            int16_t value=mode==0?0:mode==1?((i+j)%2?32767:-32768):(int16_t)(z>>16);
            g_k2_Q[j][i]=q[j][i]=value;
        }
        for (unsigned i=0; i<36; ++i) {
            z=z*1664525U+1013904223U;
            V[j][i]=mode==3?(j==i?4096:0):(int16_t)(z>>16);
        }
    }
    uint64_t norms[8]={};
    v16_project(q,V,ord,Np,norms);
"""+block+r"""
        if (norms[rk]!=rn2) return false;
        v16_extract(q,got,Np,rk,norms[rk]);
        for (unsigned i=0; i<Np; ++i)
            if (q[rk][i]!=g_k2_evecs[rk][i] || got[i]!=g_k2_x[i]) return false;
    }
    for (unsigned j=0; j<36; ++j)
        for (unsigned i=0; i<K2_MAX_NP; ++i)
            if ((i>=Np || j>=16) && g_k2_Q[j][i]!=q[j][i]) return false;
    return true;
}
static_assert(test());
""")


def full(n,seed):
    # Host-only arrays include two input copies, full reference, packing and
    # NumPy dot temporaries. None is used to infer a guest peak.
    cols = n*(n-1)//2
    random = hashlib.shake_256(seed.to_bytes(4,"little")).digest(2*36*(cols+36))
    a = np.frombuffer(random,dtype="<i2").reshape(36,cols+36)
    q = a[:,:cols].copy()
    v = a[:,cols:].astype(np.int64)
    order = (7*np.arange(8)+13)%36
    exact = (v[:,order].T@q)>>12
    expected = np.empty((8,cols),dtype="<i2")
    for r,row in enumerate(exact):
        rn = math.isqrt(int(row@row)) or 1
        sh = max(0,rn.bit_length()-16)
        expected[r]=np.clip(((row>>sh)*((16384*1024)//(rn>>sh)))>>10,-32767,32767)
    norms = [0]*8
    for i in range(0,cols,257):
        tile = q[:,i:i+257]
        word = ((v[:,order].T@tile)>>12).astype("<i4")
        for r,w in enumerate(word):
            norms[r]+=int(np.sum(w.astype(np.int64)**2))
            tile[2*r]=w&65535
            tile[2*r+1]=w>>16
    for r,norm in enumerate(norms):
        bits = q[2*r].astype("<u2").astype("<u4")|(q[2*r+1].astype("<u4")<<16)
        signed = bits.view("<i4").astype(np.int64)
        require(np.array_equal(signed,exact[r]),"Ritz split or overwrite error")
        rn = math.isqrt(norm) or 1
        sh = 0
        while rn>>sh>65535:
            sh+=1
        q[r] = np.clip(((signed>>sh)*(16777216//(rn>>sh)))>>10,-32767,32767)
    require(np.array_equal(expected,q[:8]),"Ritz values changed")
    return dict(n=n,pairs=cols,seed=seed,retained_words=8*cols,sha256=sha(q[:8].tobytes()))


def main():
    controls = [(1,0),(1,1),(3,2),(17,1),(36,3),(105,2),(253,2),(511,2),(1024,2)]
    inputs = [dict(cols=n,mode=mode,source=compare(n,mode)) for n,mode in controls]
    stats = [full(n,0x14f022+n) for n in (17,144,520)]
    old,new = build.compiler(False),build.compiler(True)
    require(old["arrays"]==dict(g_k2_Q=9715680,g_k2_evecs=2159040) and
            new["arrays"]==dict(g_k2_Q=9715680),"Unexpected allocation")
    print(json.dumps(dict(scope="32-bit assembly, C++20 expression checks and NumPy model only",
        original=old,candidate=new,admission_sha256=admission(),admission_cases=40,
        cases=inputs,compiler_rank_words=8*sum(n for n,_ in controls),host=stats,
        sources={f:sha((HERE/f).read_bytes()) for f in ("ritz.h","ritz_build.py","check_ritz.py",
                 "seal_build.py","check_reversible.py","reversible.py","verify_chain.py")}),
        indent=2,sort_keys=True))


if __name__=="__main__":
    main()
