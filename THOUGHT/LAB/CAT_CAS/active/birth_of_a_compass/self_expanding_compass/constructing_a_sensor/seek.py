"""Use counterexamples on generated systems to choose an observation program without hidden targets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, let the reader construct a stable measurement from imperfect access and its own counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear measurement families, synthetic development and classical simulator transfer
"""
from collections import Counter
from random import Random
from spaces import LANGUAGE,check,interpret,parity,read


def closure(bank):
    members = {0}
    for a in bank:
        members |= {a^x for x in members}
    return sorted(members)


def quiet(bank,x):
    return all(not parity(a,x) for a in bank)


def exercise(n,D,N,A):
    # A direct finite game. Find a change no offered reading can
    # distinguish, then check whether a legal instrument could do so.
    visible = set(closure(A))
    stable = [s for s in sorted(visible) if quiet(N,s)]
    pairs = [(x,next((s for s in stable if parity(x,s)),None))
             for x in range(1<<n) if quiet(D,x)]
    def judge(expr):
        out = interpret(expr,n,dict(D=D,N=N,A=A))
        for y in out:
            if y not in visible:
                return ["missing_tap",y]
            for v in N:
                if parity(y,v):
                    return ["unstable",y,v]
        for x,s in pairs:
            if s is not None and quiet(out,x):
                return ["overlooked",x,s]
        return None
    return judge


def environments():
    rng = Random(4871036)
    for n in range(3,9):
        for j in range(8):
            D = [rng.randrange(1,1<<n) for _ in range(j%(n-1))]
            changes = [x for x in range(1,1<<n) if quiet(D,x)]
            N = [rng.choice(changes) for _ in range((2*j+1)%n)]
            # Invertible changes of coordinates, with no target chosen.
            A = [1<<i for i in range(n)]
            for _ in range(4*n):
                a,b = rng.sample(range(n),2)
                A[a] ^= A[b]
            yield [n,D,N,A]


def challenge(systems):
    # Turn off individual ports, then successively longer prefixes
    # and the whole bank. No oracle for what the missing bit means.
    for n,D,N,A in systems:
        for i in range(len(A)):
            yield [n,D,N,A[:i]+A[i+1:]]
        for j in range(2,len(A)+1):
            yield [n,D,N,A[j:]]


def seek(systems,incumbent,prior):
    live = list(LANGUAGE)
    traces = []
    errors = Counter()
    control = Counter()
    attempts = 0
    for i,system in enumerate(systems):
        test = exercise(*system)
        previous = test(incumbent)
        if previous:
            errors[previous[0]] += 1
        if test("D"):
            control["detectors_only"] += 1
        if test("A"):
            control["all_taps"] += 1
        failures = {}
        for p in live:
            verdict = test(p)
            attempts += 1
            if verdict:
                failures[p] = verdict
        if failures:
            live = [t for t in live if t not in failures]
            traces.append(dict(system=i,input=system,rejected=failures,remaining=len(live)))
    shortest = [p for p in live if len(p)==len(live[0])]
    check(len(shortest)==1 and errors and incumbent not in live,"No justified change")
    chosen, = shortest
    check(all(exercise(*s)(chosen) is None for s in prior),"Regression")
    return dict(population=len(systems),incumbent=incumbent,errors=dict(errors),
                controls=dict(control),history=traces,live=live,chosen=chosen,tests=attempts)


def train():
    base = list(environments())
    first = seek(base,"D",[])
    disabled = list(challenge(base))
    second = seek(base+disabled,first["chosen"],base)
    return [first,second]


if __name__=="__main__":
    print(len(LANGUAGE))
    for report in train():
        print({k:v for k,v in report.items() if k!="history"})
        print("elimination",[(r["system"],r["remaining"]) for r in report["history"]])
