"""Write an independently trained time policy through inferred symmetries of Reader 59.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
from functools import lru_cache
import subprocess
import sys
import json
from source60 import HERE,require,seal,fetch,hashes,previous,OLD


def inputs():
    return dict(parent=previous(),school=hashes("source60.py","train60.py","schedule60.py"),
                writer=hashes("anonymous60.py","backend60.py","writer60.py"))


def digits(code):
    require(0<=code<2**32,"out of space")
    return [(code>>(4*i))&15 for i in range(8)]


def encode(nums):
    require(len(nums)==8 and all(0<=n<16 for n in nums),"unreadable")
    return sum(v<<(4*i) for i,v in enumerate(nums))


def fit(mode):
    proc = subprocess.run([sys.executable,"-I","-B",str(HERE/"train60.py")],
                          input=b"[]",capture_output=True)
    require(proc.returncode==0,proc.stderr[:700])
    lesson = json.loads(proc.stdout)
    print("learned",digits(lesson["code"]),lesson["tries"],lesson["end"],flush=True)
    seal("school60",dict(lesson=lesson,source=OLD,inputs=inputs()),mode)


def discover():
    from backend60 import parent,design,reopen
    wr,old = parent()
    net = reopen(wr["weights"])
    x,perm,prompts,groups,rank,ops,_,_ = design(net,old,wr["addresses"],601)
    require(len(groups)==len(ops)==8 and rank==1016,"unexpected capacity")
    return wr,old,x,perm,prompts,groups,ops


def decode(writer,source):
    from backend60 import read,reopen,point,write,m,readouts,mask
    from backend60 import vector
    wr,old,x,perm,prompts,groups,ops = source
    raw = writer["snapshot"]
    require(m.ident(raw)==writer["state"] and wr["state"]==writer["parent"],"digest")
    values,err = read(raw,perm,prompts,ops)
    code = encode(values)
    net = reopen(raw)
    original = reopen(wr["weights"])
    ids = wr["addresses"]
    drift = float((readouts(net,old,ids)-readouts(original,old,ids)).abs().max())
    require(drift==0. and m.project(net).export()==m.project(original).export(),"old response")
    y = vector(net)[mask(net)].numpy()[perm]
    write(net,perm,point(y,groups,values,True))
    require(net.export()==wr["weights"],"rollback")
    return code,err


def install(mode):
    from backend60 import read,reopen,point,write,m
    school,tag = fetch("school60")
    require(school["source"]==OLD and school["inputs"]==inputs(),"school")
    source = discover()
    wr,old,x,perm,prompts,groups,ops = source
    net = reopen(wr["weights"])
    code = school["lesson"]["code"]
    values = digits(code)
    u = point(x,groups,values)
    write(net,perm,u)
    raw = net.export()
    writer = dict(parent=wr["state"],snapshot=raw,state=m.ident(raw))
    result,err = decode(writer,source)
    require(result==code and err<.01,"bad transmission")
    stale = read(wr["weights"],perm,prompts,ops)[0]
    require(stale!=values,"stale")
    try:
        decode(dict(writer,snapshot=wr["weights"]),source)
    except (ValueError,AssertionError,RuntimeError):
        pass
    else:
        raise ValueError("stale accepted")
    print("write",values,[len(g["sites"]) for g in groups],int((x!=u).sum()),err,flush=True)
    seal("reader60",dict(writer=writer,school=tag,source=OLD,inputs=inputs(),
                        margin=err.hex(),changed=int((x!=u).sum())),mode)


@lru_cache(None)
def load():
    from nineteenth59 import load as earlier
    *cfg,sha = earlier()
    obj,key = fetch("reader60")
    require(sha==OLD==obj["source"] and obj["inputs"]==inputs(),"inheritance")
    code,err = decode(obj["writer"],discover())
    require(err.hex()==obj["margin"],"changed measurement")
    print("cold policy",digits(code),flush=True)
    return code,*cfg,key


if __name__=="__main__":
    fit(sys.argv[1])
    install(sys.argv[1])
