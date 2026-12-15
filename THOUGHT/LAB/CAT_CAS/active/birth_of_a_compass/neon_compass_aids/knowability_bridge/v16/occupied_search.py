"""Select and falsify rank-based occupied tape routing under two clean-space budgets.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve a million numerical steps through changing restrictions on legitimate addresses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: externally supplied read-only availability, two maps per run
CARRIER: catalytic_tape
GEOMETRY: 4000 dirty words with two independent sets of 2 to 4000 permitted addresses
TAPE-NATIVE LOOP: choose distinct allowed cells, borrow, uncompute and authenticate the actual route
REPRO: repository Python -B -W error v16/occupied_search.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import ctypes as c
import hashlib
import json
from pathlib import Path
from statistics import median
import struct
import time

import native_chain as chain
from native_math import HERE,U32,digest
import occupied_build as build
from occupied_build import METHODS
import reversible as rev
from reversible import require
import verify_chain as vc

clock=time.perf_counter_ns


def bitset(indices):
    bits=bytearray(500)
    for i in indices:
        require(0<=i<4000,"Outside mask")
        bits[i//8]|=1<<(i%8)
    return bytes(bits)


def addresses(mask):
    require(len(mask)==500,"Invalid mask")
    bits=int.from_bytes(mask,"little")
    return [i for i in range(4000) if bits>>i & 1]


def policies(seed,shape):
    def arm(a):
        raw=hashlib.shake_256(struct.pack("<II",seed,a)).digest(4000)
        if shape=="two":
            return bitset(((0,3999),(31,32))[a])
        if shape=="full":
            return bytes([255])*500
        if shape=="islands":
            return bitset(i for i in range(4000) if (i//257+a)%3==0 and raw[i]<210)
        if shape=="gap":
            return bitset([*range(1+a,10+a),*range(3988-a,3999-a)])
        if shape=="disjoint":
            return bitset(i for i in range(a,4000,2) if raw[i]&3)
        limit={"fragments":119,"sparse":4,"crowded":247,"asymmetric":(225,20)[a]}[shape]
        return bitset(i for i,v in enumerate(raw) if v<limit)
    return arm(0)+arm(1)


def make(seed,n,steps,shape):
    return b"R621"+policies(seed,shape)+rev.payload(seed,n,steps)


def reference(packet):
    require(packet[:4]==b"R621","Route header")
    tables=[addresses(packet[4:504]),addresses(packet[504:1004])]
    require(all(len(v)>=2 for v in tables),"Too few permitted cells")
    body=packet[1004:]
    count,s,_,_,_=vc.read(body)
    base=vc.reference(body,basis=True)
    trace=hashlib.sha256()
    coverage=[set(),set()]
    switches=0
    arm=s&1
    for k in range(count):
        s=rev.successor(s)
        switches+=int(k>0 and (s&1)!=arm)
        arm=s&1
        listing=tables[arm]
        i=s%len(listing)
        offset=1+(s//65536)%(len(listing)-1)
        a=listing[i]
        b=listing[(i+offset)%len(listing)]
        require(a!=b,"Aliased addresses")
        coverage[arm].update((a,b))
        trace.update(struct.pack("<HH",a,b))
    require(s==base["state"],"Route end")
    value=struct.pack("<4I",s,count,base["x"],base["y"])+bytes.fromhex(base["trace_sha256"])
    return value+trace.digest(),dict(numerical=base["trace_sha256"],physical=trace.hexdigest(),
                                     allowed=list(map(len,tables)),touched=list(map(len,coverage)),switches=switches)


def trial(fn,pkt,initial,expected,*,wrong_route=False):
    original=b"\x89"*4+initial+b"\x45"*4
    words=(U32*4098).from_buffer_copy(original)
    tape=c.cast(c.byref(words,4),c.POINTER(U32))
    blank=b"\xc4"*80
    output=(U32*20).from_buffer_copy(blank)
    before=clock()
    ok=fn(tape,pkt,len(pkt),output)
    elapsed=clock()-before
    require(bytes(words)==original,"Tape, suffix or sentinel changed")
    value=bytes(output)
    if expected is None:
        require(not ok and value==blank,"Partial result escaped")
    elif wrong_route:
        require(ok and value[:48]==expected[:48] and value[48:]!=expected[48:],"Missing route counterexample")
    else:
        require(ok and value==expected,"Route or value mismatch")
    return elapsed


def check_select(fn):
    pool=[bytes(500),bitset([3999]),bitset([0]),bitset([0,3999]),bytes([255])*500]
    for n in (1,2,3,14,15,16,17,31,32,33,63,64,65,127,128,129,249,250,251,1024,2048,3998,3999):
        pool.extend([bitset(range(n)),bitset(range(4000-n,4000))])
    for i in range(18):
        for tag in ("sparse","islands","asymmetric","fragments","crowded","disjoint"):
            p=policies(0x620000+i,tag)
            pool.extend((p[:500],p[500:]))
    checks=0
    for mask in pool:
        expected=addresses(mask)
        result=(U32*4001)()
        n=fn(mask,result)
        require(n==(len(expected) if len(expected)>=2 else 0),"Select domain")
        require(list(result[:n])==expected[:n] and not any(result[n:]),"Rank mapping")
        checks+=n
    return dict(maps=len(pool),unique_maps=len(set(pool)),addresses=checks)


def confirm(group,functions):
    pkt=make(91,13,131,"fragments")
    invalid=[pkt[:1027],b"X"+pkt[1:],pkt+b"\0",pkt[:-1]]
    for side in (0,1):
        i=4+side*500
        for layout in (bytes(500),bitset([7])):
            invalid.append(pkt[:i]+layout+pkt[i+500:])
    for _,blob,good in vc.cases():
        if not good:
            invalid.append(pkt[:1004]+blob)
    for bad in invalid:
        for fn in functions.values():
            trial(fn,bad,chain.arbitrary("bad"),None)
    packet=make(91,13,131,"two")
    expected,_=reference(packet)
    receipts={}
    for fault in ("forbidden","outside","alias","swap"):
        fn,_,record=build.compile_host(group,"sample",fault=fault)
        trial(fn,packet,chain.arbitrary(fault),expected if fault=="swap" else None,wrong_route=fault=="swap")
        receipts[fault]=record
    return dict(invalid_per_build=len(invalid),mutations=receipts)


def benchmark(functions,seed,n,steps,shape,order):
    begin=clock()
    packet=make(seed,n,steps,shape)
    tape=chain.arbitrary(digest(packet))
    middle=clock()
    proof,summary=reference(packet)
    end=clock()
    times={key:trial(functions[key],packet,tape,proof) for key in order}
    return dict(seed=seed,length=n,steps=steps,shape=shape,order=list(order),times_ns=times,**summary,
                packet=digest(packet),tape=digest(tape),generate_ns=middle-begin,replay_ns=end-middle)


def metrics(rows,key):
    ratios=[r["times_ns"]["scan"]/r["times_ns"][key] for r in rows]
    return dict(wins=sum(x>1 for x in ratios),median=median(ratios),minimum=min(ratios),maximum=max(ratios))


def main():
    with ExitStack() as group:
        images,func,controls={},{},{}
        for method in METHODS:
            fn,enumerate_fn,im=build.compile_host(group,method)
            images[method]=im
            func[method]=fn
            controls[method]=check_select(enumerate_fn)
        checks=confirm(group,func)
        tuning=[]
        for i,shape in enumerate(("two","fragments","crowded","sparse","islands","gap","asymmetric","full")):
            j=i%4
            tuning.append(benchmark(func,0x620a00+i,8,8192,shape,METHODS[j:]+METHODS[:j]))
        scores={k:metrics(tuning,k) for k in METHODS}
        def choose(maximum):
            return max((k for k in METHODS if images[k]["index_bytes"]<=maximum),key=lambda k:scores[k]["median"])
        choices=dict(small=choose(1024),unlimited=choose(16004))
        held=[]
        for i,shape in enumerate(("disjoint","fragments","two","sparse","asymmetric","islands","gap","crowded",
                                  "full","islands","fragments","asymmetric","crowded","gap","disjoint","sparse")):
            j=i%4
            order=METHODS[j:]+METHODS[:j]
            held.append(benchmark(func,0x62be00+i,1+7*i,16384,shape,order[::-1] if i//4%2 else order))
        summary={k:metrics(held,k) for k in METHODS}
        job=benchmark(func,0x62a77e91,127,1_000_000,"disjoint",METHODS[::-1])
        pk=make(job["seed"],job["length"],job["steps"],job["shape"])
        require(job["allowed"]==job["touched"] and job["switches"]>400000,"Coverage")
        measured,_,obs=build.compile_host(group,choices["small"],observer=True)
        correct,report=reference(pk)
        obs.update(ns=trial(measured,pk,chain.arbitrary(job["packet"]),correct))
        require(all(job[k]==v for k,v in report.items()),"Observer drift")
        # Hold the numerical program fixed and change only permitted addresses.
        other=make(job["seed"],job["length"],job["steps"],"two")
        second,counts=reference(other)
        require(second[:48]==correct[:48] and second[48:]!=correct[48:],"Availability independence")
        extra=trial(measured,other,chain.arbitrary("two"),second)
        audit=dict(same_numerical=True,route=counts,ns=extra,packet=digest(other))
        sources={p.name:digest(p.read_bytes()) for p in
                 (Path(__file__),HERE/"occupied.h",HERE/"occupied_build.py",HERE/"native_frontier.json",
                  HERE/"native_chain.py",HERE/"native_math.py")}
        result=dict(scope="Native x86-64 math, complete routes, no guest",images=images,checks=controls,
                    failures=checks,tuning=tuning,scores=scores,selection=choices,held=held,summary=summary,
                    continuous=job,observer=obs,alternate=audit,sources=sources)
        print(json.dumps(result,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
