"""Design one fixed bank from old failures. No feedback from actual observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify275.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a robust measurement code from the unresolved records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: changed mixing of the same spatial inputs under bounded error
"""
from itertools import combinations
import json
import sys
import numpy as np

# A small design cushion. All accepted settings face independent
# integer and ball certification on the actual error box afterwards.
ETA = 2.01e-6
FACTOR = np.exp(0.0480001)


def guard(event, args):
    if event in {"open", "exec", "compile", "builtins.input"} or event.startswith(
        ("os.", "socket.", "ctypes.", "subprocess.", "import")
    ):
        raise PermissionError(event)


def forecast(data):
    single = np.asarray(data["single"], dtype=float)/float(data["scale"])
    a,b = np.asarray(data["cases"]).T
    worlds = np.vstack((single,single[a]+single[b])).T.copy()
    n = len(single)
    need = (worlds.shape[1]-n)*n
    codes = {}
    for i,j in combinations(range(len(worlds)),2):
        u,v = worlds[i],worlds[j]
        x,y = np.abs(u+v),np.abs(u-v)
        if np.min(np.minimum(x,y)) <= 2*ETA:
            continue
        # Corners move either the sum or the difference, never both.
        lo = np.minimum((x-2*ETA)/y, x/(y+2*ETA))
        hi = np.maximum((x+2*ETA)/y, x/(y-2*ETA))*FACTOR
        apart = ((lo[n:,None] > hi[None,:n]) | (hi[n:,None] < lo[None,:n]))
        word = int.from_bytes(np.packbits(apart, bitorder="little").tobytes(),"little")
        codes[i,j] = word
    return need,codes


def update(counts, word):
    zero,one,two = counts
    return (zero & ~word, (one & ~word)|(zero & word), (two & ~word)|(one & word))


def deficits(order, codes, n):
    state = ((1<<n)-1,0,0)
    for p in order:
        state = update(state,codes[p])
    return tuple(x.bit_count() for x in state)


def design(data):
    n,codes = forecast(data)
    state = ((1<<n)-1,0,0)
    used,chosen,path = set(),[],[]
    while any(state):
        open_mask = state[0]|state[1]|state[2]
        best = None
        score = (0,0,0)
        for p,w in codes.items():
            if used.intersection(p):
                continue
            cost = ((w & open_mask).bit_count(),(w & state[0]).bit_count(),
                    (w & state[1]).bit_count())
            if cost>score:
                score,best = cost,p
        if best is None:
            break
        used.update(best)
        chosen.append(best)
        state = update(state,codes[best])
        path.append(dict(taps=best, votes=score[0], below_three=[x.bit_count() for x in state]))
    if not any(state):
        for p in reversed(chosen.copy()):
            sub = [r for r in chosen if r!=p]
            if not any(deficits(sub,codes,n)):
                chosen = sub
    return dict(targets=n, mixtures=len(data["cases"]), legal=len(codes), path=path,
                pairs=chosen, unresolved=deficits(chosen,codes,n))


if __name__=="__main__":
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise SystemExit("Require -I -B")
    payload = json.loads(sys.stdin.buffer.read())
    sys.addaudithook(guard)
    print(json.dumps(design(payload),indent=2))
