"""Apply the native revision, rollback and fixed search ablations to unseen structures.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use previous corrections to predict what disagreement will expose an inadequate reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite directed record families with a supplied physical veto in software
"""
import sys

from student import check,decode,digest,envelope,ident,old,open_record,prior,reopen,ROOT,save,transition
from choosing_a_counterexample.worlds import transfer
from objects import insert,represent,search,symbols
from learn import decode as labels,inspect

KIND = "compass.diagnostic_transfer.v1"


def offer(g,incumbent,selected,codes):
    u,m = incumbent
    j,k = selected
    left = represent(g,u)
    right = represent(g,j)
    a,ca,_ = search(left[0],codes[-1])
    b,cb,hops = search(right[0],codes[-1])
    c,cc,_ = search(right[0],codes[0])
    d = insert(right[0],range(len(right[0])))
    e = insert(right[0],sorted(range(len(right[0])),key=lambda i:len(right[0][i])))

    def emit(view,mask,picks):
        flags = labels(symbols(view,picks),mask)
        reason,where = inspect(g,flags)
        return [reason,where,hex(sum(v<<i for i,v in enumerate(flags)))]

    check(left[1:]==right[1:] and len(left[0])==len(right[0]),"Changed jobs or measurements")
    return dict(answers=dict(rollback=emit(left,m,a),student=emit(right,k,b),short=emit(right,k,c),
                             initial=emit(right,k,d),fewest=emit(right,k,e)),
                work=dict(jobs=len(left[0]),slots=left[3],records=len(g[1]),before=ca+1,after=cb+1,
                          short=cc+1,old_pairs=sum(map(len,left[0])),pairs=sum(map(len,right[0])),
                          longest=max(hops,default=0)))


def seal(body):
    return envelope(KIND,body,[transition({},body,"apply_native_choice",0)],
                    "retain the closed directed family or veto an invalid proposal")


def main(mode,pin):
    check(mode in ("record","check"),"Bad mode")
    weights,selected = reopen(pin)
    before,programs,_,_,_ = prior()
    incumbent = decode(before)
    check(incumbent==programs[-1] and selected!=incumbent,"Rollback failed")
    codes = old.decode(weights)
    check(codes==old.decode(before),"Changed search")
    rows = []
    for label,g in transfer():
        row = offer(g,incumbent,selected,codes)
        rows.append(dict(label=label,key=ident(g),**row))
    body = dict(ancestor=pin,student=selected,rollback=incumbent,search=codes,rows=rows,
                source=digest((ROOT/"predict_new.py").read_bytes()))
    raw = seal(body)
    check(seal(open_record(raw,digest(raw),KIND))==raw,"Unstable carrier")
    save("plans.holo",raw,mode=="record")


if __name__=="__main__":
    main(*sys.argv[1:])
