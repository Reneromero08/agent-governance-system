"""Retrospective attribution on sealed trajectories only. No new policy or score.

FRAME: readout
OFF-FRAME: prediction from distributed aggregate measurements of archived bits
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B latticework_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use the consequences of an invented measurement to construct another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with anonymous data sources
"""
from collections import Counter
import json

from audit_latticework import ROOT,KIND,open_record,bank,archive,unpack,np
from verify_latticework import proposals,count,walk,compile_layer,certify,different

PACKET = 'ac86c3969a1ab726d7ee4b7160b4f0af4a7e0b11c71ef0dcb3eee346a6019189'


def trajectory(x,program):
    states = [np.zeros(len(x),dtype=int)]
    for layer in program['layers']:
        states.append(walk(states[-1],x,layer))
    return states


def depth(x,y,mode,arms,other):
    record = arms[mode]
    layers = record['program']['layers']
    answers = list(map(unpack,record['log']))
    states = trajectory(x,record['program'])
    # Condition every switch on the entire other address itinerary if requested.
    competitor = trajectory(x,arms[other]['program']) if other else []
    fixed = [np.arange(len(x))//3854]+competitor
    words = x@(1<<np.arange(16))
    longest = []
    for start in range(1,8):
        if 8-start<=len(longest):
            break
        path = []
        extra = states[0]
        for t in range(start,8):
            keys = np.column_stack(fixed+states[:t]+[extra])
            grouping = np.unique(keys,axis=0,return_inverse=True)[1].ravel()
            for moves in proposals(words,x,y,grouping,layers[t-1],states[t-1]):
                changed = y.copy()
                changed[moves.ravel()] ^= 1
                response = count(x,changed,states[t])
                assert not np.array_equal(response,answers[t])
                alternate = compile_layer(response,mode,t)
                diff = walk(states[t],x,alternate)
                if not different(diff,states[t+1]):
                    continue
                certify(x,y,changed,moves,grouping,states[:t],extra,answers[:t])
                for s in competitor:
                    assert np.array_equal(count(x,y,s),count(x,changed,s))
                path.append(t)
                extra = diff
                break
            else:
                break
        if len(path)>len(longest):
            longest = path
    return len(longest)


def main():
    payload = open_record((ROOT/'latticework.holo').read_bytes(),PACKET,KIND)
    ledger = json.loads((ROOT/'latticework_ledger.json').read_bytes())
    seen = set()
    for k,base,ext in [('latticework-python','EIGEN_HOLO','.py'),('latticework-lean','CAT_CAS','.lean')]:
        runs = [('live',None),('pooled',None),('live','pooled'),('pooled','live')]
        lengths = {r:[] for r in runs}
        for (paths,raw),packet,c in zip(archive(base,ext,seen),payload[k],ledger[k],strict=True):
            assert packet['files']==paths
            x,y = bank(raw[:4])
            for mode,other in runs:
                size = depth(x,y,mode,packet['arms'],other)
                lengths[mode,other].append(size)
            assert lengths['live',None][-1]==c['proof']['depth']
        for r,v in lengths.items():
            print(k,r,sorted(Counter(v).items()),sum(n>=2 for n in v),flush=True)


if __name__=='__main__':
    main()
