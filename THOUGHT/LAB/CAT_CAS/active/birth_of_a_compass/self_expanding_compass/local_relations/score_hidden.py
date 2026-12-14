"""Score only the previously frozen characters on an independent, labelled circuit.

FRAME: readout
OFF-FRAME: independent logical scoring on already sealed equivalence families
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a hidden distinction between specified alternatives from the geometry of anonymous interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: classical simulation of detector responses in finite binary codes with an explicit locality assumption
"""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import sys
import zlib

from fixtures import build,settings,shuffle
from families import Family,check,unpack,indices
from stim_audit import actions,independent_rank,replay
from verify_span import verify

ROOT = Path(__file__).resolve().parent
PIN = "ad6858bb2daa5c57423f8445e51412040ee99eecd092b668db9821a4b18a394f"


def one(index,key,row):
    public = unpack(row["columns"],row["width"])
    n = len(public)
    target = build(key,strip=False)
    actual = actions(target)
    _,coords = shuffle(index,n,row["width"])
    inverse = {j:i for i,j in enumerate(coords)}
    lookup = defaultdict(list)
    for j,(x,bit) in enumerate(actual):
        anon = sum(1<<inverse[b] for b in indices(x))
        lookup[anon].append(j)
    mask = None if row["character"] is None else int(row["character"],16)
    rank,joint = independent_rank(actual,target.num_detectors)
    check(row["width"]==target.num_detectors and n==row["observations"],"Wrong shape")
    note = dict(key=key,observations=n,rank=rank,joint=joint,order=row["order"],shape=row["shape"])
    if set(lookup)!=set(public) or any(len(t)!=1 for t in lookup.values()) or len(lookup)!=n:
        return dict(**note,status="alignment_failed",physical=len(actual),unique=len(lookup))
    ids = [lookup[v][0] for v in public]
    label = sum(actual[j][1]<<k for k,j in enumerate(ids))
    cert,scans = verify(public,row,rank,mask)
    note.update(local_witnesses=cert,audit_pairs=scans)
    local = json.loads(zlib.decompress(bytes.fromhex(row["cert"])))
    violates = [rec for rec in local if sum((label>>j)&1 for j in rec)%2]
    if violates:
        note["local_counterexample"] = violates[0]
    f = Family(public,2)
    hits = Counter()
    chosen = Random(771915+index).sample(range(len(f.free)),min(64,len(f.free)))
    obs = []
    predicted = []
    for i in range(len(f.free)):
        word = f.generator(i)
        z = sum(1<<j for j in word)
        effect = (label&z).bit_count()%2
        bit = None if mask is None else (mask&z).bit_count()%2
        hits.update(basis=1,positive=effect,same=1-effect,weight=int(len(word)%2==effect),
                    learned=int(bit==effect),predicted_positive=int(bit==1),exact=1)
    check((hits["positive"]>0)==(joint>rank),"Logical rank disagreeing with basis")
    if mask is not None:
        check(hits["predicted_positive"]>0,"Trivial map")
        # A second check. Two maps agree on K iff their difference is
        # in the detector row span, which does not increase the rank.
        rank2,joint2 = independent_rank([(c,(label>>j ^ mask>>j)&1) for j,c in enumerate(public)],
                                       target.num_detectors)
        check(rank==rank2 and (joint2==rank)==(hits["learned"]==hits["basis"]),"Rank check")
        note["difference_rank"] = joint2-rank2
        # A different, unobserved label on precisely the same H. Its
        # value on this short relation changes. H alone cannot exclude it.
        if local:
            s = sum(1<<j for j in local[0])
            other = mask^(1<<local[0][0])
            check((mask&s).bit_count()%2==0 and (other&s).bit_count()%2==1,"Negative control")
            note["indistinguishable_relabelling"] = local[0]
    # Replay translated pairs, including a nonempty common reference.
    rng = Random(599981+index)
    for i in chosen:
        base = set(rng.sample(range(n),min(7,n)))
        word = set(f.generator(i))
        obs.extend([sorted(base),sorted(base^word)])
        z = sum(1<<j for j in word)
        predicted.append(((label&z).bit_count()%2,None if mask is None else (mask&z).bit_count()%2))
    det,log = replay(target,ids,obs)
    for j,(expected,guess) in enumerate(predicted):
        check((det[2*j]==det[2*j+1]).all(),"Unexpected detector discrepancy")
        truth = int(log[2*j]!=log[2*j+1])
        check(truth==expected,"Replay disagrees")
        hits.update(replays=1,replay_positive=truth,replay_correct=int(guess==truth))
    if mask is None:
        status = "abstained"
    else:
        status = "verified" if hits["learned"]==hits["basis"] else "incorrect"
    return dict(**note,status=status,counts=dict(hits))


def main(mode):
    check(mode in ("record","check"),"Bad mode")
    raw = (ROOT/"predictions.holo").read_bytes()
    check(sha256(raw).hexdigest()==PIN,"Unsealed prediction")
    rows = json.loads(raw)["geometry"]["coordinates"]["rows"]
    totals = Counter()
    scored = Counter()
    outcomes = []
    for index,(key,row) in enumerate(zip(settings(),rows,strict=True)):
        result = one(index,key,row)
        print(index,key,result["status"],result.get("local_counterexample"),flush=True)
        outcomes.append(result)
        totals.update([result["status"]])
        totals.update(observations=result["observations"],relations=result.get("local_witnesses",0),
                      lookups=row["work"]["lookups"],independent_pairs=result.get("audit_pairs",0))
        if result["status"] in ("verified","incorrect"):
            scored.update(result["counts"])
    body = dict(input=PIN,totals=dict(totals),issued=dict(scored),rows=outcomes)
    data = (json.dumps(body,sort_keys=True,indent=2)+"\n").encode()
    dest = ROOT/"scores.json"
    if mode=="record" and not dest.exists():
        with dest.open("xb") as out:
            out.write(data)
    check(dest.read_bytes()==data,"Score drift")
    print(totals,scored,sha256(data).hexdigest(),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
