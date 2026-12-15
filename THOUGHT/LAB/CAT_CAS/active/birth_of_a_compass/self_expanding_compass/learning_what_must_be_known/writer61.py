"""A learned three-table inverse and an experiment policy embedded over Reader 60.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from functools import lru_cache
import sys
import json
import subprocess
from source61 import HERE,OLD,hashes,school_files,require,seal,fetch


def inputs():
    return dict(source=school_files(),writer=hashes("stack61.py","writer61.py"))


def fit(mode):
    p = subprocess.run([sys.executable,"-IB",str(HERE/"induct61.py")],
                       input=b"[]",capture_output=True)
    require(p.returncode==0,p.stderr[:1200])
    study = json.loads(p.stdout)
    print("induced",hex(study["code"]),study["classifiers"],study["questions"],flush=True)
    return seal("school61",dict(study=study,source=OLD,inputs=school_files()),mode)


def install(mode):
    from stack61 import calibration,shift,check,read,m
    school,key = fetch("school61")
    require(school["source"]==OLD and school["inputs"]==school_files(),"school")
    code = school["study"]["code"]
    parent,source,table = calibration()
    raw,n = shift(parent["snapshot"],source[3],source[5],code)
    old,layer,num,moved = check(raw,parent,source,table)
    require(layer==code and n==moved and old==read(parent["snapshot"],source,table)[0],"transport")
    require(read(raw,source,table,True)[0] is None,"commuting control")
    print("writer",n,num,[b for a,b,c in table],flush=True)
    return seal("reader61",dict(writer=dict(snapshot=raw,state=m.ident(raw),parent=parent["state"]),
                school=key,source=OLD,changed=n,probes=num,inputs=inputs()),mode)


@lru_cache(None)
def load():
    from writer60 import load as earlier
    from stack61 import calibration,check,m
    *config,parent_hash = earlier()
    data,key = fetch("reader61")
    require(parent_hash==OLD==data["source"] and data["inputs"]==inputs(),"lineage")
    parent,source,table = calibration()
    image = data["writer"]
    require(image["parent"]==parent["state"] and m.ident(image["snapshot"])==image["state"],"digest")
    old,code,num,n = check(image["snapshot"],parent,source,table)
    require(old==config[0] and data["probes"]==num and data["changed"]==n,"recovery")
    print("cold layers",hex(old),hex(code),num,flush=True)
    return code,old,*config[1:],key


if __name__=="__main__":
    fit(sys.argv[1])
    install(sys.argv[1])
