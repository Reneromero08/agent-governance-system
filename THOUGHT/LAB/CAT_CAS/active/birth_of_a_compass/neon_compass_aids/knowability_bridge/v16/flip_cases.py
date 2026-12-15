"""Reconstruct historical OP56 cases, generate fresh comparisons and check CNF proofs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: independently verify SAT witnesses and UNSAT proof rows on the original CNF
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed W561 wire domain
CARRIER: catalytic_tape
GEOMETRY: 4096 words in each of the occupied primary and diagnostic arrays
TAPE-NATIVE LOOP: check payload, solution, committed tape digest, and restoration after each call
REPRO: repository Python -B -W error v16/flip_search.py
HARDWARE DEPENDENCY: none
"""

import ast
import hashlib
import json
import random
import struct

from flip_build import HERE,build,pin,digest
from native_op57 import packet
from reversible import require
import seal


def constructors():
    host=pin(HERE.parent/"unite_4pillars_grand_v15_1.py",build.CONTROL["runner_sha256"])
    wanted=("pack_holo_pkt","generate_72_hostile_packets","build_blind_expander_tseitin_3cnf",
            "build_blind_highrank_sat_3cnf")
    parts={f.name:ast.get_source_segment(host,f) for f in ast.parse(host).body
           if isinstance(f,ast.FunctionDef) and f.name in wanted}
    namespace=dict(hashlib=hashlib,json=json,random=random,struct=struct)
    source="from __future__ import annotations\n"+"\n".join(parts[name] for name in wanted)
    exec(compile(source,"<pinned CNF constructors>","exec"),namespace)
    return tuple(namespace[name] for name in wanted)


_,chaos,expander,highrank=constructors()


def manifest():
    rows=json.loads((HERE/"regression_manifest.json").read_bytes())
    require(len(rows)==len(set(i[0] for i in rows))==build.CONTROL["boots"]==222 and
            digest(json.dumps(rows,separators=(",",":")).encode())==build.CONTROL["packet_serial_sha256"],
            "Previous QEMU manifest")
    return {k:(a,b) for k,a,b in rows}


def published():
    pins=manifest()
    jobs={f"chaos_{i:02d}_{name}":(pkt,False) for i,(name,pkt,family) in enumerate(chaos())
          if name.startswith("op56_")}
    u=expander(170,20261215,True,510)[0]
    s=highrank(200,188,256,20261216)[0]
    for tag,payload,seed in (("unsat_A",u,0x56a10001),("unsat_B",u,0x56b20002),("sat",s,0x56c30003)):
        name="v151_op56_"+tag
        require(pins["boots/"+name]==pins["ne15/boots/paired_"+name],"Paired regression mismatch")
        jobs[name]=(packet(56,payload,seed,name),True)
    require(len(jobs)==8,"QEMU controls")
    for tag,(pkt,ok) in jobs.items():
        expected,out=pins["boots/"+tag]
        require(digest(pkt)==expected,"Reconstructed packet changed "+tag)
        yield tag,pkt,ok,out


def raw(seed,n,records,flips):
    return struct.pack("<5I",0x31363557,seed,n,len(records),flips)+b"".join(
           struct.pack("4B",*row) for row in records)


def fixture(seed,kind):
    if kind=="parity":
        return expander(170,seed,True,510)[0]
    if kind=="planted":
        return highrank(200,188,256,seed)[0]
    if kind=="wide":
        return highrank(256,188,784,seed)[0]
    if kind=="limit":
        return expander(170,seed,True,856)[0]
    if kind=="small":
        return highrank(17,13,17,seed)[0]
    if kind=="walk":
        return expander(150,seed,False,45)[0]
    rng=random.Random(seed)
    if kind=="plain":
        n=220
        x=rng.getrandbits(n)
        clauses=[]
        while len(clauses)<900:
            a,b,c=rng.sample(range(n),3)
            m=((x>>a)&1)|(((x>>b)&1)<<1)|(((x>>c)&1)<<2)
            clauses.append((a,b,c,m^rng.randrange(1,8)))
        return raw(seed,n,clauses,1500)
    if kind=="repeated":
        equations=[(0,1,2,k) for k in (0,3,5,6)]
        records=equations+[(2,2,2,0),(2,2,2,7),(1,1,1,1),(2,0,2,5)]*24
        rng.shuffle(records)
        return raw(seed,43,records,2050)
    raise ValueError(kind)


FALSIFIERS={b:sum(1<<v for v in range(8) if v.bit_count()%2!=b) for b in (1,0)}


def equations(rows):
    """Independent sorted-triple grouping with the original row cap."""
    groups={}
    for a,b,c,m in rows:
        if a==b or b==c or a==c:
            continue
        x,y,z=sorted((a,b,c))
        key=(z,y,x)
        bit=(m&1)*((1 if a==x else 2) if a!=z else 4)
        bit+=((m>>1)&1)*((1 if b==x else 2) if b!=z else 4)
        bit+=((m>>2)&1)*((1 if c==x else 2) if c!=z else 4)
        groups[key]=groups.get(key,0)|(1<<bit)
    out=[]
    for z,y,x in sorted(groups):
        observed=groups[z,y,x]
        for rhs in (1,0):
            wrong=FALSIFIERS[rhs]
            if observed&wrong==wrong:
                out.append((x,y,z,rhs))
                if len(out)==220:
                    return out
    return out


def reduce_rows(eqs,n):
    basis={}
    inconsistent=False
    for a,b,c,rhs in eqs:
        word=(1<<a)|(1<<b)|(1<<c)|(rhs<<n)
        while word:
            key=word.bit_length()-1
            # Eliminate variable bits in the opposite order to the guest.
            if key==n:
                key=(word^(1<<n)).bit_length()-1
                if key<0:
                    inconsistent=True
                    break
            if key not in basis:
                basis[key]=word
                break
            word^=basis[key]
    return len(basis),inconsistent


def proof(payload,hyb,expected):
    magic,seed,n,m,limit=struct.unpack_from("<5I",payload)
    require(magic==0x31363557 and 3<=n<=256 and 1<=m<=1536 and 1<=limit<=6000
            and len(payload)==20+4*m,"W561 domain")
    clauses=list(struct.iter_unpack("4B",payload[20:]))
    require(all(max(a,b,c)<n and d<8 for a,b,c,d in clauses),"Literal bounds")
    eq=equations(clauses)
    rank,contradiction=reduce_rows(eq,n)
    require(type(hyb["rank"]) is int and rank==hyb["rank"] and len(eq)==expected
            and hyb["parity_unsat"] is contradiction,"Elimination disagrees")
    verdict=hyb["verdict"]
    witnesses=hyb["witness_words"]
    rows=hyb["contradiction_rows"]
    require(type(witnesses) is list and type(rows) is list,"Proof type")
    value=hyb["full_cnf_unsat"]
    if verdict=="SAT":
        require(not contradiction and not rows and type(value) is int and value==0 and
                len(witnesses)==(n+31)//32 and witnesses[0]==hyb["sol_w0"] and
                all(type(w) is int and 0<=w<2**32 for w in witnesses),"Witness shape")
        x=sum(v<<(32*i) for i,v in enumerate(witnesses))
        require(x<1<<n and all(((x>>a)^mask)&1 or ((x>>b)^(mask>>1))&1 or ((x>>c)^(mask>>2))&1
                              for a,b,c,mask in clauses),"False SAT witness")
    elif verdict=="UNSAT":
        require(contradiction and value is None and not witnesses and 0<len(rows)<=len(eq),"Missing contradiction")
        candidates=set(eq)
        total=0
        for row in rows:
            require(type(row) is list and len(row)==4 and all(type(v) is int for v in row)
                    and tuple(row) in candidates,"Fabricated or repeated proof row")
            a,b,c,rhs=row
            candidates.remove(tuple(row))
            total^=(1<<a)|(1<<b)|(1<<c)|(rhs<<n)
        require(total==1<<n,"False UNSAT proof")
    else:
        require(verdict=="UNKNOWN" and not contradiction and type(value) is int and 1<=value<=m
                and not witnesses and not rows,"Undecided shape")
    return verdict


def verify(pkt,wire):
    magic,version,code,flags,size,tag,seed,z=struct.unpack_from("<8s4I32s2I",pkt)
    require(magic==b"HOLO140\0" and code==56 and version==flags==1 and not z and len(pkt)==64+size,"Packet")
    require(wire.startswith(b"QEMU_JSON_BEGIN\n") and wire.endswith(b"\nQEMU_JSON_END\n"),"Framing")
    d=json.loads(wire.splitlines()[1])
    require(seal.frame(d)==wire,"Framing or duplicate keys")
    before=seal.tape_digests(seed)[1].hex()
    require(d["opcode"]==56 and d["op_name"]=="HOLO_WALL4_GF2_PROBSAT" and d["blind_zero_hints"] is True
            and d["mb_magic_ok"] is True and d["tape_restored_exact"] is True
            and d["diagnostic_tape_change_detected"] is True and d["sha_abc"]==seal.ABC and
            d["initrd_sha256"]==digest(pkt) and d["holo_json_sha256"]==tag.hex() and d["initrd_bytes"]==len(pkt)
            and d["sha_tape_before"]==d["sha_tape_after"]==before,"Wrong binding")
    payload=pkt[64:]
    _,instance,n,m,limit=struct.unpack_from("<5I",payload)
    hyb=d["hybrid_gf2_probsat"]
    pure=d["pure_probsat"]
    count=d["xor_auto_extracted"]
    require(d["n_vars"]==n and d["n_clauses"]==m and d["dirty_cells_used"]==9*count
            and 0<=pure["flips"]<=min(limit,1500) and 0<=hyb["flips"]<=limit and
            0<=pure["best_unsat"]<=m and 0<=d["residual_clauses"]<=m,"Inconsistent counters")
    status=proof(payload,hyb,count)
    encoded=struct.pack("<8I",n,m,count,hyb["rank"],int(hyb["parity_unsat"]),
                        m if status=="UNSAT" else hyb["full_cnf_unsat"],pure["best_unsat"],instance)
    require(digest(hashlib.sha256(payload).digest()+encoded)==d["semantic_sha256"],"Semantic digest")
    return dict(status=status,rows=count,rank=hyb["rank"],pure=pure["flips"],hybrid=hyb["flips"])
