"""Post-grade subgroup diagnosis. Never load this module during induction.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
from random import Random
from transfer48 import require,fetch,historical,pick,window,LONG
from run48 import schedules,FIRST,N
from grade48 import CORE
from buyer48 import WINDOW
from ninth48 import load
from instrument48 import read


def main():
    data,sha = fetch("predict48")
    scores,ref = fetch("results48")
    why,tag = fetch("disputes48")
    require(sha==why["source"]==scores["source"]==
            "544fea15ebaf1ccd8df799ebcd8ca71b66ebd2cf526cef584f628b64aae0b04a" and
            ref=="f00473a1e9ce5ca2470dcee719f41a7cad9d78d99c5158f48860ab80451522ca" and
            tag=="a8497b1dc31d01fd3b4ef1628d1d0758f8661d63875981fb94d45858ae1b879c",
            "wrong bank")
    by_size = defaultdict(Counter)
    novel = set()
    visits = 0
    require(len(data["archive"])==N,"bag loss")
    for i,entry in enumerate(data["archive"]):
        seed = FIRST+i*10
        # Reconstruct the hidden nominal size draw in sessions39.session.
        # Actual row lengths jitter. This diagnostic is unavailable to a buyer.
        rng = Random(seed)
        rng.choice(("front","back"))
        size = rng.randint(7,11)
        counter = by_size[size]
        counter.update(scores["by_bag"]["core"][i])
        counter.update(bags=1)
        for kind,sides in schedules(seed):
            row = entry[kind]
            ack = row["notes"]["active"]
            for t,x in ack["new"]:
                visits += 1
                require(2*sides[LONG-WINDOW+t]-1==x,"new sign incorrect")
                novel.add((i,t,x))
            if kind in CORE:
                counter.update(new=len(ack["new"]),known=ack["nonblank"],paid=ack["used"]+1)
                meta = why["records"][i][kind]["active"]
                require(meta["known"]==ack["nonblank"] and meta["cost"]==ack["used"]+1,
                        "different active observations")
        require(entry["alias"]["notes"]["active"]==entry["change"]["notes"]["active"],
                "delayed buyer saw earlier change")
    print("added signs",visits,"unique (bag,tick,sign)",len(novel))
    for k,v in sorted(by_size.items()):
        print(k,dict(v))
    # Inspect every interrupted error. Observe only after the run and grading.
    learner,_,params,ref = load()
    require(ref==data["controller"],"reader")
    code,rule,*_ = historical()
    for i,name,out in scores["misses"]:
        if not out["active"][1]:
            continue
        seed = FIRST+10*i
        sides = dict(schedules(seed))[name]
        _,book = pick(window(seed,code,rule,WINDOW),sides[LONG-WINDOW:LONG])
        row,info,calls,_ = read(book,*learner,params,256,"compiled",48200+i)
        require(row==data["archive"][i][name]["rows"]["active"] and
                info==data["archive"][i][name]["notes"]["active"],"wrong transcript")
        p,word = row[0]
        def disagrees(t):
            j = t-(WINDOW-1)
            return 2*sides[LONG-WINDOW+t]-1 != word[j%len(word)]*p**((j//len(word))%2)
        errors = [t for t,a,s,f in calls if disagrees(t)]
        tail = [t for t in errors if t>=WINDOW-1-learner[1][2]]
        print("error",i,name,"law",len(word),p,"wrong on purchased ticks",errors,
              "missed in tail",tail,"wrong future signs",sum(map(disagrees,range(WINDOW,WINDOW+128))))


if __name__=="__main__":
    main()
