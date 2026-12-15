"""Reconstruct rival sets from paid readings, independently of bit packing.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from links47 import require,fetch,historical,window,pick,LONG,PRIMARY,seal
from run47 import FIRST,N,trials,WIDTH
from acquire47 import context,lookup
from eighth47 import load
from scalar47 import certify,witness


def scalar(rows):
    family = []
    for d in range(1,57):
        for p in (1,-1):
            cycle = [0]*d
            for t,s in rows:
                if not s:
                    continue
                j = t%d
                sign = s if (t//d)%2==0 else p*s
                if cycle[j] and cycle[j]!=sign:
                    break
                cycle[j] = sign
            else:
                family.append(dict(p=p,cycle=cycle))
    return family


def expand(r,t):
    return r["cycle"][t%len(r["cycle"])]*r["p"]**((t//len(r["cycle"]))%2)


def reveal(laws,rows):
    for t in range(3680,3808):
        pair = witness(laws,t)
        if pair:
            for v,w in zip((-1,1),pair,strict=True):
                require(expand(w,t)==v and all(not s or expand(w,j)==s for j,s in rows),
                        "spurious witness")
            return [t,*pair]
    return None


def inspect(book,ctx,params,plan,entry):
    out,note,calls,_ = lookup(book,ctx,params[2],plan,"target",None)
    require(out==entry["rows"]["active"] and note==entry["notes"]["active"],
            "different acquisition")
    xs,selected,_,trail,sign,_ = ctx
    rows = [(t-416,s) for t,s in enumerate(xs)]
    paid = [(t,sign(a,s,f)) for t,a,s,f in calls]
    history = rows[note["start"]:]+paid
    initial = scalar(rows[note["start"]:]) if selected else []
    live = scalar(history) if selected else []
    require(len(initial)==note["initial"] and len(live)==note["live"] and
            sum(r["cycle"].count(0) for r in live)==note["remaining"],"different family")
    proposal = out[0]
    answer = certify(live)
    if proposal:
        p,cycle = proposal
        require(answer==tuple(cycle[i%len(cycle)]*p**(i//len(cycle)) for i in range(1,129)),
                "forecast not forced")
    else:
        require(answer is None,"missed certificate")
    return rows+paid,history,live,trail,calls


def verify(mode):
    data,hash_ = fetch("predict47")
    plan,params,ref = load()
    require(ref==data["controller"] and plan==(1,3,1),"instruction drift")
    code,rule,*_ = historical()
    c = Counter()
    unresolved = []
    false_audit = []
    for i,bag in enumerate(data["archive"]):
        seed = FIRST+10*i
        material = window(seed,code,rule,WIDTH)
        for name,sides in trials(seed):
            entry = bag[name]
            _,book = pick(material,sides[LONG-WIDTH:LONG])
            ctx = context(book,params)
            rows,history,live,trail,calls = inspect(book,ctx,params,plan,entry)
            c["cases"] += 1
            c["released"] += int(bool(entry["rows"]["active"][0]))
            c["empty"] += int(not live)
            # Only this retrospective audit sees actual signs. Earlier than
            # the selected suffix the regime can be different.
            for (t,s),(a,site,fee) in zip(rows,[*trail,*(r[1:] for r in calls)],strict=True):
                truth = 2*sides[LONG-WIDTH+416+t]-1
                c["observed"] += 1
                c["kept"] += int(bool(s))
                c["retained_error"] += int(bool(s) and s!=truth)
                c["opportunity"] += int(2*a-33==truth)
                if name=="late" and t>=3615 and entry["rows"]["rotate"][0]:
                    rot = entry["rows"]["rotate"][0]
                    reference = expand(dict(p=rot[0],cycle=rot[1]),t-3679)
                    if 2*a-33==truth and truth!=reference:
                        c["late_exposure"] += 1
                        c["late_erasure"] += int(not s)
            if name in (*PRIMARY,"alias","triple","change") and not entry["rows"]["active"][0]:
                other = reveal(live,history)
                require(bool(live)==bool(other),"missing dispute")
                fallback = scalar([(t,x) for t,x in rows if t>=-224])
                row = dict(index=i,name=name,initial=entry["notes"]["active"]["initial"],
                           live=len(live),rival=other,alternative=len(fallback),
                           remaining=sum(r["cycle"].count(0) for r in fallback),
                           holes=[[len(r["cycle"]),r["p"],[j for j,v in enumerate(r["cycle"]) if not v]]
                                  for r in live])
                unresolved.append(row)
                print("refusal",i,name,row["holes"],"fixed suffix",len(fallback),row["remaining"],
                      "disagreement",other[0] if other else None,flush=True)
            if name=="late" and entry["rows"]["rotate"][0]:
                # Identify the earliest observed difference between these buyers.
                orig,meta,alt,_ = lookup(book,ctx,params[2],(1,3,0),"rotate",None)
                require(orig==entry["rows"]["rotate"] and meta==entry["notes"]["rotate"],"rotate")
                first = next((u[0] for u,v in zip(calls,alt) if u!=v),None)
                false_audit.append(dict(index=i,first=first,last=calls[-1],rotated=alt[-1]))
    require(c["cases"]==9*N,"missing case")
    print("audit",dict(c),false_audit)
    seal("audit47",dict(source=hash_,counts=c,disputes=unresolved,audit=false_audit),mode)


if __name__=="__main__":
    import sys
    verify(sys.argv[1])
