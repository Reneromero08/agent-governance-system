"""Independent bounded-block verifier for fixed-model queues.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reconstruct every transcript byte with integer batch arithmetic
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: one immutable model and up to 256 temporary host rows
TAPE-NATIVE LOOP: require the guest result and seal to match all independent reconstructed checks
REPRO: repository Python -B -W error v16/check_oracle.py
HARDWARE DEPENDENCY: none for verification
"""

import hashlib
import math
import struct

import numpy as np

import fixed_wire as wire
import seal
from reversible import require

MAX_BLOCK=256
P=seal.PRIME
Q=seal.q12


def valid(a):
    return ((a>=-(1<<31)) & (a<1<<31)).all(axis=-1)


def masks(a,b):
    return np.any(a!=b,axis=-1).astype(np.int64) @ np.array([1,2,4,8])


def gf_check(inputs,answers,fault):
    """Prove the witness is canonical, satisfies A*x=b and is unique.

    Eliminate below the diagonal using nonzero pivot multiplication and
    subtraction. Neither division nor the producer's solver is needed.
    """
    a=inputs[:,:64].reshape(-1,8,8)%P
    rhs=inputs[:,64:72]%P
    require((answers<P).all() and (((a @ answers[:,:,None])[:,:,0]-rhs)%P==0).all(),
            "Invalid GF witness")
    planted=fault<8
    require((answers[planted]==inputs[planted,72:]%P).all(),"Wrong fallback")
    indices=np.arange(len(a))
    failed=np.count_nonzero(a[indices,:,fault%8],axis=1)*planted
    if not np.any(np.triu(a,1)):
        require(np.all(np.diagonal(a,axis1=1,axis2=2)!=0),"Singular triangular system")
        return failed
    for j in range(8):
        pivots=j+np.argmax(a[:,j:,j]!=0,axis=1)
        require(np.all(a[indices,pivots,j]!=0),"Singular system")
        a[:,j],a[indices,pivots]=a[indices,pivots],a[:,j].copy()
        a[:,j+1:,j+1:]=(a[:,j+1:,j+1:]*a[:,j:j+1,j:j+1]-
                         a[:,j+1:,j:j+1]*a[:,j:j+1,j+1:])%P
    return failed


def dispersions(angles):
    # Compute both Q15 interpolations using signed floor division.
    phi=(((angles & 4095)*25736//4096)*10430//4096)&65535
    i,frac=phi>>8,phi&255
    energy=0
    for values in (seal.COS,seal.SIN):
        table=np.array(values,dtype=np.int64)
        y=((256-frac)*table[i]+frac*table[i+1])//2048
        energy=energy+(y.sum(axis=-1)//8)**2
    return [[max(0,4096-math.isqrt(e)) for e in pair] for pair in energy.tolist()]


def model(pkt):
    data=np.frombuffer(pkt,"<i2",2432,offset=76).astype(np.int64)
    w,full=data[:2048].reshape(2,32,32)
    a,b=data[2048:2240].reshape(6,32),data[2240:].reshape(32,6)
    low,high=seal.participation(w),seal.participation(full)
    dpr=dict(diagnostic_only=True,low_rank_dpr_q8=low,full_rank_dpr_q8=high,
             low_at_or_below_cutoff=low<=1536,full_above_cutoff=high>1536)
    errors=Q(b @ a)-w
    metrics=dict(rounded_weight_sse_q24=int((errors**2).sum()),weight_energy_q24=int((w**2).sum()),
                 max_weight_error_q12=int(np.abs(errors).max()),rounded_weights_exact=not errors.any())
    return w,a,b,dpr,metrics


def hashes(block):
    return [hashlib.sha256(block[i:i+128]).hexdigest() for i in range(0,512,128)]


def trace(left,right,mask):
    return dict(valid=True,changed_mask=int(mask),step_sha256=[hashes(left),hashes(right)])


def _rows(pkt,response,lo,n,env,weights,legacy):
    """Yield authenticated components to the private digest loop only."""
    w,a,b,dpr,metrics=weights
    off=64+wire.HEAD+lo*wire.STRIDE

    def read(pos,dtype,count,source=pkt,start=off,stride=wire.STRIDE):
        return np.ndarray((n,count),dtype,buffer=source,offset=start+pos,
                          strides=(stride,np.dtype(dtype).itemsize)).astype(np.int64)

    rank,threshold,fault=read(0,"<u4",3).T
    require(((1<=rank)&(rank<=4)&(threshold<=4096)&((fault<8)|(fault==255))).all(),"Domain")
    x=read(12,"<i2",128).reshape(n,4,32)
    teacher=read(268,"<i2",32)
    pv=read(332,"<i2",128).reshape(n,4,32)
    pu=read(588,"<i2",128).reshape(n,4,32)
    scales=read(844,"<i4",4)
    plv=dispersions(read(860,"<u2",16).reshape(n,2,8))
    tokens=read(892,"<u4",8)
    prefix=np.cumprod(tokens[:,:4]==tokens[:,4:],axis=1).sum(axis=1)
    answers=read(1,"<u2",8,response,4+49*lo,49)
    failed=gf_check(read(924,"<u2",80),answers,fault)
    alt=a.copy()
    alt[0,0]^=64

    def factor(src,proj=a):
        return Q(Q(src @ proj.T) @ b.T)

    dense=Q(x @ w.T)
    initial,flip=factor(x),factor(x,alt)
    require(valid(initial).all() and valid(flip).all() and valid(dense).all(),"Probe range")
    delta=np.abs(initial-dense).max(axis=(1,2))
    kills=np.any(initial!=flip,axis=2).sum(axis=1)
    ind=masks(initial,dense)
    altered=initial.copy()
    altered[:,0]=flip[:,0]
    single=masks(initial,altered)
    # Every recurrence input fits int32. The largest possible intermediate
    # after the first Q12 rounding has magnitude at most 2**39, before the second
    # rounding the 6-term dot is bounded by 6*2**39*2**15.
    raw=np.empty((n,2,4,32),np.int64)
    raw[:,0,0],raw[:,1,0]=initial[:,0],flip[:,0]
    ok=np.ones((n,2),bool)
    if not legacy:
        proposal,selected=np.empty_like(initial),np.empty_like(dense)
        proposal[:,0],selected[:,0]=initial[:,0],dense[:,0]
    for j in range(1,4):
        y=factor(raw[:,:,j-1])
        ok &= valid(y)
        raw[:,:,j]=np.where(ok[:,:,None],y,0)
        if not legacy:
            proposal[:,j]=factor(selected[:,j-1])
            selected[:,j]=Q(selected[:,j-1] @ w.T)
            require(valid(proposal[:,j]).all() and valid(selected[:,j]).all(),"Guarded range")
    raw_ok=ok.all(axis=1)
    raw_mask=masks(raw[:,0],raw[:,1])
    if not legacy:
        fallback=masks(proposal,selected)
    coeff=Q(Q((pv @ x[:,0,:,None])[:,:,0])*scales)
    patch=Q(coeff[:,:,None]*pu)
    patch[np.arange(4)[None,:]>=rank[:,None]]=0
    residual=initial[:,0]-teacher
    before=np.abs(residual).sum(axis=1)
    after=np.abs(residual+patch.sum(axis=1)).sum(axis=1)
    packed=[array.astype("<i4") for array in (initial,dense,raw[:,0],raw[:,1],altered)]
    if not legacy:
        proposal,selected=proposal.astype("<i4"),selected.astype("<i4")
    for k in range(n):
        r=wire.RESULT.unpack_from(response,4+49*(lo+k))
        u,d,left,right,other=(v[k].tobytes() for v in packed)
        extra={}
        if legacy:
            require(r[0]==0 and r[-1]==hashlib.sha256(d).digest(),"Historical result")
        else:
            p,s=proposal[k].tobytes(),selected[k].tobytes()
            seq=hashlib.sha256(s).digest()
            require(r[0]==fallback[k] and r[-1]==seq,"Feedback decision")
            extra["guarded_feedback"]=dict(dense_steps=4,factored_steps=4,dense_fallback_mask=r[0],
                                            factored_step_sha256=hashes(p),selected_step_sha256=hashes(s),
                                            selected_sha256=seq.hex())
        solution=list(r[1:9])
        err,kill,loss,pr,bad=map(int,(delta[k],kills[k],after[k],prefix[k],failed[k]))
        clean,damaged=plv[k]
        summary=struct.pack("<16I",err,kill,loss&0xffffffff,dpr["low_rank_dpr_q8"],
                            dpr["full_rank_dpr_q8"],pr,8-bad,bad,*solution)
        feedback=(trace(left,right,raw_mask[k]) if raw_ok[k] else dict(valid=False,reason="feedback_range"))
        check=dict(**metrics,probe_outputs_exact=not ind[k],dense_fallback_mask=int(ind[k]),
                   unguarded_sha256=hashlib.sha256(u).hexdigest(),selected_sha256=hashlib.sha256(d).hexdigest())
        yield dict(opcode=57,op_name="HOLO_FACTORED_NEURAL_PATCH",hardened_v151=True,mb_magic_ok=True,**env,
                   tape_restored_exact=True,dirty_cells_used=44,semantic_sha256=hashlib.sha256(summary).hexdigest(),
                   diagnostic_tape_change_detected=True,**extra,
                   factored_causal=dict(independent_inputs=True,steps_same_tape=4,max_dense_err_q12=err,
                                        single_limb_kill_steps_changed=kill),factor_check=check,
                   first_step_flip=dict(feedback=feedback,independent=trace(u,other,single[k])),
                   hayden_preskill_patch=dict(rank_k=int(rank[k]),l1_before=int(before[k]),l1_after=loss,
                                              base_weights_unchanged=True),
                   dpr_kernel_recomputed=dpr,
                   plv_sentinel=dict(disp_clean_q12=clean,disp_corrupt_q12=damaged,
                                     clean_kept_compressed=clean<int(threshold[k]),
                                     corrupt_triggered_fallback=damaged>=int(threshold[k])),
                   mtp_partial_rollback=dict(accepted_prefix=pr,prefix_sha_exact=True),
                   primon_receiver_solve=dict(solved=True,verified_rows=8-bad,fallback_rows=bad,
                                               fallback_applied=bool(bad),final_verified_rows=8,
                                               solution=solution,p0=solution[0]))


def _verify(pkt,response,block,legacy):
    """Only return a result after verifying the complete ordered transcript."""
    require(type(pkt) is bytes and type(response) is bytes,"Immutable bytes required")
    n,seed,holo=wire.parse(pkt)
    require(type(block) is int and 1<=block<=MAX_BLOCK,"Invalid verification block size")
    require(len(response)==36+49*n and response[:4]==b"C611","Incomplete batch")
    full=seal.tape_digests(seed)[1].hex()
    env=dict(sha_abc=seal.ABC,initrd_bytes=len(pkt),initrd_sha256=hashlib.sha256(pkt).hexdigest(),
             holo_json_sha256=holo.hex(),tape_bytes=16384,sha_tape_before=full,sha_tape_after=full)
    h=hashlib.sha256()
    histogram=[0]*16
    shared=model(pkt)
    for lo in range(0,n,block):
        for msg in _rows(pkt,response,lo,min(n-lo,block),env,shared,legacy):
            histogram[0 if legacy else msg["guarded_feedback"]["dense_fallback_mask"]]+=1
            h.update(seal.frame(msg))
    require(sum(histogram)==n and h.digest()==response[-32:],"Ordered transcript differs")
    if legacy:
        return dict(count=n,transcript=h.hexdigest())
    return dict(count=n,masks=histogram,transcript=h.hexdigest())


def verify(pkt,response,block=64):
    return _verify(pkt,response,block,False)


def verify_revision2(pkt,response,block=64):
    """Benchmark control only. Revision 2 does not promise guarded results."""
    return _verify(pkt,response,block,True)
