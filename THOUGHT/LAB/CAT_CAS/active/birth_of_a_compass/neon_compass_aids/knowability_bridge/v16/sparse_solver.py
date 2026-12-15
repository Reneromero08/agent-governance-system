"""Compile the optional extended OP11 arithmetic and an uninterrupted cavity control.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compare both eigenvectors and complete numerical readouts across the original size boundary
BRANCH_STATUS: OPEN
OFF_MOONSHOT: private numerical experiment with explicit extra storage
CARRIER: catalytic_tape
GEOMETRY: 4096 words per tape plus one extra word per variable beyond 4000 on each path
TAPE-NATIVE LOOP: verify primary closure and recalculate the selected witness and deliberate diagnostic perturbations
REPRO: repository Python -B -W error v16/check_sparse_solver.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

import ctypes as c
import hashlib
import math
import os
import re
import struct
import subprocess

import power_pairs as p
from power_pairs import HERE,MathUnit,PTR,U32,digest,section,ritz,require,np
from phase_build import replace


def source(control=False):
    src=ritz.original()
    cavity=section(src,"static const int16_t TANH_Q15_LUT","static void run_op_wall4_bethe_rbp(")
    cavity=replace(cavity,"#define CAV_MAX_VARS    600U","#define CAV_MAX_VARS    32767U")
    cavity=replace(cavity,"#define CAV_MAX_CLAUSES 4096U","#define CAV_MAX_CLAUSES 65536U")
    require(cavity.count("tape[i]")==10,"Cavity geometry drift")
    sqrt=section(src,"static uint32_t k2_isqrt32(","static uint32_t k2_isqrt64(")
    orient=section(src,"static uint32_t k2_orient_and_score_evec(","static void run_op_wall4_standalone(")
    if control:
        at="#define SP_AT(i) (i)\n"
    else:
        at="#define SP_AT(i) ((i)<4000U?(i):(i)+96U)\n"
        cavity=cavity.replace("tape[i]","tape[SP_AT(i)]")
    code=p.source()+"\n#define K2_MAX_N 32767U\n"+at+sqrt+cavity+orient
    if not control:
        return code+(HERE/"sparse_solver.h").read_text()
    # Same original cavity algorithm, distinct contiguous addressing,
    # independent combination of the two attempts and the two diagnostics.
    stage=section(src,"    /* Stage C: 3-Temp Q15 Async Bethe","    uint8_t sha_after[32];")
    initial=section(src,"    /* Unpack ONLY raw public 3-CNF clauses","    /* Build pivot CSR")
    initial=replace(initial,"const uint8_t *cur = pay + 24U;","const int16_t *cur = raw;")
    initial=replace(initial,"    for (uint32_t i = 0U; i < n_vars; i++) g_k2_deg[i] = 0U;","")
    initial=replace(initial,"        g_k2_deg[v0]++; g_k2_deg[v1]++; g_k2_deg[v2]++;","")
    for i in range(3):
        initial=replace(initial,f"rd_i16(cur + {2*i}U)",f"cur[{i}]")
    initial=replace(initial,"cur += 6U;","cur += 3U;")
    return code+r"""
void control(uint32_t n_vars,uint32_t m_cl,const int16_t *raw,
             const int32_t *first_u,const int32_t *second_u,
             volatile uint32_t *tape,volatile uint32_t *kill_tape,uint32_t bethe_steps,
             uint32_t bp_steps,uint32_t *out,int8_t *witness) {
"""+initial+stage+r"""
    out[0]=bethe_u; out[1]=final_u;
    for (uint32_t i=0;i<n_vars;++i) witness[i]=clean_best[i];
    uint32_t ki=0,kb=0,ks=0;
    cav_run_on_dirty_tape(kill_tape,n_vars,m_cl,bethe_steps,bp_steps,1,0,&ki,&kb,&out[2]);
    cav_run_on_dirty_tape(kill_tape,n_vars,m_cl,8U,0U,0,1,&ki,&kb,&ks);
}
"""


def build(stack,control=False):
    unit=stack.enter_context(MathUnit(source(control)))
    if control:
        fn=unit.function("control",None,U32,U32,PTR,PTR,PTR,PTR,PTR,U32,U32,PTR,PTR)
    else:
        fn=unit.function("sp_solve",c.c_int,U32,U32,PTR,U32,PTR,U32,PTR,PTR,U32,PTR,
                         PTR,PTR,U32,U32,U32,PTR,PTR,PTR)
    return fn,dict(source=unit.source_sha256,assembly=unit.assembly_sha256)


def layout():
    code=source()
    ritz.compile_unit(code)
    opts=[x for x in ritz.flags() if x!="-Werror"]
    proc=subprocess.run(["gcc","-pipe",*opts,"-Wstack-usage=1","-S","-o","-","-x","c","-"],input=code,
                        text=True,capture_output=True,check=True,cwd=HERE,env=dict(os.environ,LC_ALL="C"),timeout=60)
    symbols={k:int(v) for k,v in re.findall(r"\.comm\s+(\w+),(\d+)",proc.stdout)}
    frames={}
    for part in proc.stderr.split("In function ")[1:]:
        name=part.splitlines()[0].split("'")[1]
        size=re.search(r"stack usage (?:is|might be) (\d+) bytes",part)
        if size:
            frames[name]=int(size[1])
    require("sp_solve" in frames and symbols["g_cav_base"]==32767*4,"Static workspace")
    return dict(source=digest(code.encode()),assembly=digest(proc.stdout.encode()),symbols=symbols,
                static=sum(symbols.values()),frames=frames)


def score(rows,signs):
    vals=signs[np.abs(rows).astype(np.int64)-1]
    return int(np.count_nonzero(~np.any(vals*np.sign(rows)>0,axis=1)))


def extremes(n,rows,oracle,stream,mat,trace):
    """Independently reconstruct symmetric pairs using integer triangular row lengths."""
    idx=np.abs(rows).astype(np.int64)-1
    deg=np.bincount(idx.ravel(),minlength=n)
    inv=np.fromiter((262144//math.isqrt(4096*(int(d)+4)) for d in deg),dtype=np.int64)
    offsets=np.cumsum(np.arange(n,-1,-1,dtype=np.int64))-n
    i=np.searchsorted(offsets,oracle.keys,side="right")-1
    j=oracle.keys-offsets[i]+i+1
    y=((np.clip(oracle.x,-240,240)*inv[i]//4096)*inv[j])//4096
    require(np.array_equal(mat[:,0],oracle.keys) and np.array_equal(mat[:,1],y)
            and np.array_equal(mat[:,2],(i<<16)+j),"Huber coefficients")
    keys=np.arange(oracle.size,oracle.size+2*n,dtype=np.uint32)
    seeds=np.empty(2*n,dtype=np.int32)
    require(stream(oracle.size+2*n,len(keys),keys.ctypes.data,seeds.ctypes.data)==len(keys),"Initial vectors")
    results=[]
    diag=0
    for mode in range(2):
        x=seeds[mode*n:(mode+1)*n].astype(np.int64)
        for step in range(24):
            z=diag*x
            np.add.at(z,i,y*x[j])
            np.add.at(z,j,y*x[i])
            z//=1024
            require(n*int(np.abs(z).max())**2<2**63,"Vector bound")
            norm=max(1,math.isqrt(int(z@z)))
            if mode==0 and step==23:
                u=max(1,math.isqrt(int(x@x)))
                h=max(norm.bit_length(),u.bit_length(),16)-16
                diag=(-1 if int(z@x)>=0 else 1)*((1280*(norm>>h))//max(1,u>>h))
            sh=max(0,norm.bit_length()-15)
            x=((z//(1<<sh))*(16777216//(norm>>sh)))//4096
            require(np.array_equal(trace[24*mode+step],x),"Extreme vector iteration")
        energy=(np.sign(rows)*np.where(x[idx]>=0,1,-1)).prod(axis=1).sum()
        if energy<0:
            x=-x
        results.append((score(rows,np.where(x>=0,1,-1)),x.astype("<i4")))
    return results,diag


class Solve:
    def __init__(self,entries,n,rows,tape,diagnostic,bethe=16,bp=16):
        require(3<=n<=32767 and rows.dtype==np.int16 and rows.shape==(len(rows),3)
                and rows.flags.c_contiguous and len(rows)<=65536,"Input geometry")
        self.n=n
        self.rows=rows
        self.tape=tape
        self.kill=diagnostic
        self.bethe=bethe
        self.bp=bp
        self.length=max(4096,n+96)
        require(len(tape)==len(diagnostic)==self.length*4,"Tapes")
        self.a=p.Compact(entries[0],n,rows,tape[:16384])
        self.t,self.d=(p.Guard(self.length*4) for _ in range(2))
        c.memmove(self.t.addr,tape,len(tape))
        c.memmove(self.d.addr,diagnostic,len(diagnostic))
        self.out=(U32*12)()
        self.w=p.Guard(n)
        self.trace=p.Guard(n*48*4)
        self.fn=entries["solve"]

    def invoke(self,trace=True,length=None):
        a=self.a
        return self.fn(*a.args,a.terms.addr,a.cells.addr,a.cap,a.meta,self.t.addr,self.d.addr,
                       self.length if length is None else length,self.bethe,self.bp,self.out,self.w.addr,
                       self.trace.addr if trace else None)

    def result(self):
        for b in (*self.a.buffers,self.t,self.d,self.w,self.trace):
            b.verify()
        require(c.string_at(self.t.addr,len(self.tape))==self.tape and
                c.string_at(self.a.lit.addr,self.rows.nbytes)==self.rows.tobytes(),"Primary or input mismatch")
        perturbed=c.string_at(self.d.addr,len(self.kill))
        require(perturbed!=self.kill and perturbed[16000:16384]==self.kill[16000:16384]
                and self.out[6]==1,"Diagnostic")
        w=np.frombuffer(c.string_at(self.w.addr,self.n),dtype=np.int8)
        require(np.all(np.abs(w)==1) and score(self.rows,w)==self.out[4],"Bad witness")
        a,b=self.out[8:10]
        require(min(a,b)==self.out[4] and self.out[10+int(b<a)]==self.out[3] and
                (not a)==(b==0xffffffff),"Selection")
        return w,perturbed

    def check(self,entries,oracle,answer):
        witness,perturbed=answer
        trace=np.ctypeslib.as_array((c.c_int32*(48*self.n)).from_address(self.trace.addr)).reshape(48,-1)
        results,diag=extremes(self.n,self.rows,oracle,entries["stream"],self.a.state(),trace)
        scores=[r[0] for r in results]
        require(list(self.out[:3])==scores+[min(scores)] and self.out[7]==diag&0xffffffff,"Raw scores")
        first=int(scores[1]<scores[0])
        v1,v2=results[first][1],results[1-first][1]
        # Run the exact legacy cavity on consecutive words, without the protected hole.
        def contiguous(raw):
            buf=raw[:16000]+raw[16384:]
            return (p.U8*len(buf)).from_buffer_copy(buf)
        t,d=contiguous(self.tape),contiguous(self.kill)
        w=(c.c_int8*self.n)()
        out=(U32*3)()
        entries["control"](self.n,len(self.rows),self.rows.ctypes.data,v1.ctypes.data,v2.ctypes.data,
                           t,d,self.bethe,self.bp,out,w)
        require(tuple(out)==tuple(self.out[3:6]) and bytes(w)==witness.tobytes()
                and bytes(t)==bytes(contiguous(self.tape)) and bytes(d)==bytes(contiguous(perturbed)),
                "Contiguous control")
        return [digest(v.tobytes()) for _,v in results]

    def accounting(self):
        return dict(input=self.a.lit.size,pivots=self.a.work.size,terms=self.a.terms.size,cells=self.a.cells.size,
                    primary=self.t.size,diagnostic=self.d.size,meta=12,report=48,witness=self.n,
                    trace=self.trace.size,unused_test_tape=self.a.tape.size,unused_test_stats=12,
                    guards=64*(len(self.a.buffers)+4))
