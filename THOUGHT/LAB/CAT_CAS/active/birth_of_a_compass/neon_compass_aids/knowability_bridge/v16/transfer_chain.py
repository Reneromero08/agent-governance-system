"""Replay the existing million calls using the selected transfers.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve every prior steering decision with direct inputs and no per-variable tape offsets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/transfer_chain.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import json
from types import FunctionType

import cavity_chain as old
import transfer_tune as tune
from transfer_build import cb,cg,DENSE,g,z,require,replace,digest,read,HERE

PARENT="9e673a24ed6a3101270609b67cd7071543777b522992ec27d682c11beb82b261"


def source(key):
    raw=cb.math_source()
    for name,new in (("g_cav_best","old_best"),("g_cav_ntemps","old_ntemps"),
                     ("cav_count_unsat","old_count"),("cav_run_on_dirty_tape","old_run")):
        raw=raw.replace(name,new)
    method,style=tune.settings(key)
    body=tune.specialize(tune.leaf.engine(method),style)
    s=tune.source(g.SMALL,key,True)
    require(body in s,"Instrumented kernel drift")
    # The reference consumes its decoded columns. Feed the candidate a
    # separate signed payload made from exactly the same generated rows.
    chain=replace(old.CHAIN,"    old_ntemps=g_cav_ntemps=1;","""    int16_t input[54];
    old_ntemps=g_cav_ntemps=1;""")
    mark="                g_cav_s[j][i]=(int8_t)s;"
    chain=replace(chain,mark,mark+"\n                input[3U*j+i]=(int16_t)(s*(1+g_cav_v[j][i]));")
    call="        cav_run_on_dirty_tape(tape+off,9,18,3,9,0,0,&a,&b,&f);"
    chain=replace(chain,call,"        tr_body=(const uint8_t *)input;\n"+call+"\n        tr_body=0;")
    return "#include <stdint.h>\n"+raw+old.OBS+body+"\n"+chain


def run():
    parent=json.loads(z.build.pin(HERE/"cavity_chain.json",PARENT))
    for k,v in parent["sources"].items():
        z.build.pin(HERE/k,v)
    variants={}
    for label,key in tune.selected().items():
        # Bind only the source factory in a private namespace. Do not
        # modify the imported module or copy its verification algorithm.
        env=dict(vars(old),source=lambda method=key:source(method))
        result=FunctionType(old.run.__code__,env)()
        fields=("calls","stages","sweeps","live","offsets","seed","matched_samples","changes","state","trace","tape")
        require(all(result[k]==parent[k] for k in fields),"Feedback changed")
        variants[label]=dict(key=key,**result)
    files=("transfer_chain.py","cavity_chain.json","cavity_chain.py","transfer_tune.json","transfer_tune.py")
    return dict(variants=variants,sources={k:digest((HERE/k).read_bytes()) for k in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
