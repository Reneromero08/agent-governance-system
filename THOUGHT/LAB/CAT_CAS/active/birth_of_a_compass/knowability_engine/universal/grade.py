"""Score decisions and verify the full fixed-pair adversarial transcripts.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from core import S, E, F, load, emit, pin, require, dot, channels
from collections import Counter, defaultdict


def grade(raw,plan,signals,truth,answers):
    A = channels(raw)
    replies = Counter()
    rivals = defaultdict(list)
    costs = Counter()
    worst = dict(adaptive=F(0),fixed=F(0))
    for n,(packet,case,out) in enumerate(zip(signals,truth,answers,strict=True)):
        x = list(map(F,case["mass"]))
        require(sum(x)==1 and min(x)>=0 and sum(v>0 for v in x)<=3,"physical")
        for h,row in enumerate(A):
            require(2*(abs(dot(row,x)-F(packet[h//2][h%2]))+F(1,S))<F(1,E),"legal")
        j = out["adaptive"]["second"]
        replies[j] += 1
        costs["boxes"] += out["adaptive"]["boxes"]
        if "-" in case["kind"]:
            rivals[case["kind"]].append(n)
            require("1"+str(j) != case["kind"][:2], "wrong branch")
        for tag,p in out.items():
            y = list(map(F,p["mass"]))
            require(sum(y)==1 and min(y)>=0 and sum(v>0 for v in y)<=3,"answer")
            dist = max(abs(u-v) for u,v in zip(x,y))
            require(dist<=F(plan[tag])<F(1,8192),"accuracy")
            worst[tag] = max(worst[tag],dist)
            for name in ("intersections","triangles"):
                costs[tag+"_"+name] += p[name]
    gaps = []
    for key,(i,j) in rivals.items():
        diff = [a+1 for a,(u,v) in enumerate(zip(signals[i],signals[j])) if u!=v]
        require(diff==list({1,2,3}-set(map(int,key[:2]))), "common reply")
        gap = max(abs(F(u)-F(v)) for u,v in zip(truth[i]["mass"],truth[j]["mass"]))
        require(gap >= F(1,3), "fixed lower")
        gaps.append(gap)
    require(set(replies)=={2,3} and len(rivals)==sum(len(p["boxes"]) for p in plan["pairs"].values()),
            "coverage")
    print(len(truth), "decisions", replies, "max ppm",
          {k:float(v*10**6) for k,v in worst.items()},costs,flush=True)
    return dict(replies=dict(replies),cases=len(truth),rival_pairs=len(gaps),
                fixed_pair_gap=min(gaps),max_error=worst,work=dict(costs))


if __name__ == "__main__":
    names = ("dictionary","policy","observed","truth","answers")
    data,plan,samples,truth,answers = map(load,names)
    require(truth["observed"] == answers["observed"] == pin("observed"),"release")
    emit("grade",dict(pins={name:pin(name) for name in names},
         **{d:grade(*(u[d] for u in (data,plan,samples,truth,answers))) for d in ("gas","cycle")}))
