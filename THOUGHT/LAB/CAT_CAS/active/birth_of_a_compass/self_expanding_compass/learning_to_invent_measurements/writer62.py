"""Test an entire program byte and bind the selected measurement generator.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: unseen fields, full compatible families, withheld phase shifts, absolute receipts and cost controls
CARRIER: catalytic_tape
REPRO: python -B run62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fields, bounded phase changes and explicitly priced collective measurements
"""
from collections import Counter
from functools import lru_cache
import json
import subprocess
import sys
from source62 import HERE,require,seal,fetch,hashes,OLD


def carrier():
    from writer61 import inputs
    return dict(parent=inputs(),overlay=hashes("source62.py","stack62.py","writer62.py"))


@lru_cache(None)
def hardware():
    from stack62 import setup
    return setup()


def test(mode):
    from stack62 import move,inspect,decode,m
    config = hardware()
    parent,src,table,low,mid,n = config
    counts = Counter()
    words = []
    for code in range(256):
        raw,changed = move(parent["snapshot"],src,mid,code)
        result,reads,rolled = inspect(config,raw)
        require(code==result and changed==rolled,"joint")
        same,c = decode(raw,src,table,True)
        rev,r = decode(raw,src,table,False,True)
        words.append([code,m.ident(raw),changed,reads,c,r])
        counts.update(words=1,changed=changed,protected=1016,reads=reads,controls=c+r,
                      commute=int(same==(low,mid,code)),reverse=int(rev==(low,mid,code)),
                      scale=int(bool(rev) and rev[1:]==(mid,code)))
        if (code+1)%64==0:
            print("physical",dict(counts),flush=True)
    require(len({x[1] for x in words})==256 and not counts["commute"] and not counts["reverse"],
            "identity")
    seal("physical62",dict(parent=OLD,files=carrier(),prior=n,counts=counts,words=words),mode)


def inputs():
    return hashes("source62.py","machine62.py","induct62.py")


def teach(mode):
    r = subprocess.run([sys.executable,"-IB",str(HERE/"induct62.py")],input=b"[]",capture_output=True)
    require(r.returncode==0,r.stderr[:1600])
    study = json.loads(r.stdout)
    print("learned",study["code"],study["survivors"],study["cost"],flush=True)
    seal("school62",dict(study=study,files=inputs()),mode)


def install(mode):
    from stack62 import move,inspect,m
    physical,tag = fetch("physical62")
    school,key = fetch("school62")
    require(physical["files"]==carrier() and physical["parent"]==OLD and school["files"]==inputs(),
            "provenance")
    code = school["study"]["code"]
    config = hardware()
    parent,src,_,low,mid,_ = config
    raw,n = move(parent["snapshot"],src,mid,code)
    result,reads,rolled = inspect(config,raw)
    require(n==rolled and result==code and physical["words"][code][:4]==[code,m.ident(raw),n,reads],
            "image")
    print("written",hex(code),n,reads,flush=True)
    seal("reader62",dict(parent=OLD,carrier=tag,school=key,writer=dict(snapshot=raw,state=m.ident(raw)),
                         changed=n,reads=reads),mode)


@lru_cache(None)
def load():
    from stack62 import inspect,m
    data,key = fetch("reader62")
    physical,tag = fetch("physical62")
    school,school_key = fetch("school62")
    require(data["parent"]==physical["parent"]==OLD and physical["files"]==carrier()
            and data["carrier"]==tag and data["school"]==school_key and school["files"]==inputs(),"drift")
    config = hardware()
    image = data["writer"]
    require(m.ident(image["snapshot"])==image["state"],"digest")
    code,reads,count = inspect(config,image["snapshot"])
    require(code==school["study"]["code"] and [count,reads]==[data["changed"],data["reads"]],"read")
    print("cold",hex(config[3]),hex(config[4]),hex(code),count,reads,flush=True)
    return code,config[4],key


if __name__=="__main__":
    mode = sys.argv[1]
    test(mode)
    teach(mode)
    install(mode)
