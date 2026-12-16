"""Exploratory. Separate missing prior information from a true record overlap.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify274.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish spatial drift from a detector fault with one arbitrary reading
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived odd Picard fits and prior windows only
OFF-FRAME: calibrated log channels and synthetic interventions on the same measurements
"""
from itertools import combinations
from flint import ctx
from score274 import read_fields, contrasts, combine, tick, E, T
from switch274 import contrast, intervals
from peel227 import need, save, mode, encoded


def local(read):
    # Use a separate adaptive comparison at each height so that the
    # individual C_h estimates have full protection, even at unequal gaps.
    rows = [[contrast(*read(i)) for _ in range(2)] for i in range(2)]
    ans = intervals(rows, [1,-1], E)
    if ans[1]-ans[0] > 4*E:
        j = max(range(2), key=lambda i:abs(rows[i][0]-rows[i][1]))
        rows[j].append(contrast(*read(j)))
        ans = intervals(rows, [1,-1], E)
    need(ans[1]-ans[0] <= 4*E, "local budget")
    return ans


def vector(w):
    # Outward charge one tick per log contrast. All field boxes are included.
    return tuple(tick(v) for k in (1,2) for v in contrasts(w,k))


def distance(a,b):
    return max(abs(x-y) for x,y in zip(a,b,strict=True))


def match(profiles, observations):
    # Does a catalogue single remain possible? The reader has no pair index.
    return [i for i,p in enumerate(profiles) if all(
        lo-4 <= 2*z <= hi+4 for z,(lo,hi) in zip(p,observations))]


def test_reader(x,n):
    calls, recovered = 0,[]
    for k,c in enumerate(x):
        def read(i):
            nonlocal calls
            calls += 1
            bias = (k%2)*T//4
            common = (n+calls)*773
            a = common + (1-2*i)*c+bias
            if calls == 1+n%20:
                a += (-1 if n%2 else 1)*(10**25 if n%3 else E)
            f = E//2 if (n+calls)%5 < 2 else -E//2
            return a+f,common-f
        interval = local(read)
        need(interval[0] <= 2*c <= interval[1], "truth excluded")
        recovered.append(interval)
    return recovered,calls


def run():
    ctx.prec = 288
    ctx.threads = 1
    waves = read_fields()
    single = [vector(w) for w in waves]
    need(len(single)==76, "catalogue")
    for i,p in enumerate(single):
        z,_ = test_reader(p,i)
        need(i in match(single,z), "single rejected")
    data = {}
    for n,(a,b) in enumerate(combinations(range(76),2)):
        x = vector(combine(waves[a],waves[b]))
        intervals_,calls = test_reader(x,n)
        for count in (2,4):
            row = data.setdefault(str(count//2), dict(
                detected=0, overlap=0, own_component=0, strongest_overlap=None,
                closest=None, replay_rejected=0, recovered_beyond_drift=0,
                calls_max=0, example45=None, margin_ticks=10**20))
            row["calls_max"] = max(row["calls_max"],calls if count==4 else 0)
            d,i = min((distance(x[:count],p[:count]),j) for j,p in enumerate(single))
            row["margin_ticks"] = min(row["margin_ticks"],abs(d-2*E)-2)
            # Sign of this test is the same for the Arb values and rounded
            # vectors. Extra ticks allow the optional contaminated replay.
            need(abs(d-2*E)>10, "unresolved finite-radius comparison")
            drift = max(abs(x[j]-x[j+1]) for j in range(0,count,2))
            record = dict(pair=[a,b], single=i, distance=d, mixed=x[:count],
                          pure=single[i][:count], drift=drift)
            if (a,b)==(4,5):
                row["example45"] = record
            hits = match(single,intervals_[:count])
            row["replay_rejected"] += int(not hits)
            if d>2*E:
                need(not hits, "separable record not rejected")
                row["detected"] += 1
                row["recovered_beyond_drift"] += int(drift<=4*E+100)
                continue
            need(drift<=4*E+100, "disjoint guarantees")
            row["overlap"] += 1
            row["own_component"] += int(min(distance(x[:count],single[k][:count])
                                            for k in (a,b)) < 2*E-2)
            # Opposite height offsets. The midpoint is compatible with both
            # explanations at both polarities, repeated indefinitely.
            eps = (2*E-d-2)//2
            need(eps>0, "nontrivial fault")
            for j,(u,v) in enumerate(zip(x[:count],single[i][:count])):
                for sign in (1,-1):
                    fault = (1-2*(j%2))*eps
                    honest, damaged = sign*u, sign*v+fault
                    need(abs(honest-damaged)+2 < 2*E, "no shared record")
            record["bias_amplitude"] = eps
            for key in ("closest","strongest_overlap"):
                if row[key] is None or d < row[key]["distance"] and key=="closest" or (
                    key=="strongest_overlap" and drift>row[key]["drift"]):
                    row[key] = record
    for key,row in data.items():
        if key=="1":
            row.pop("calls_max")
        print(key, {k:v for k,v in row.items() if isinstance(v,int)}, row["closest"])
    return dict(scale=T, max_contrast_error=E, results=data)


if __name__ == "__main__":
    create = mode()
    save("catalogue274.json",encoded(run()),create)
