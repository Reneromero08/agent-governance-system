"""Invent a purchase rule in isolation and use exactly its eight symbols.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from schedule60 import school,simulate,COUNT


def design():
    scenes,work = school(608993)
    cache = {}
    def score(code):
        if code not in cache:
            gains = [simulate(code,s) for s in scenes]
            fractions = [100000*g//s[1] for (g,n),s in zip(gains,scenes,strict=True)]
            cache[code] = sum(fractions),min(fractions),-sum(n for g,n in gains)
        return cache[code]
    # Start by taking every possible test, then revise thresholds at
    # progressively finer scales. Converge at each resolution.
    code = 0
    steps = []
    for width in (8,4,2,1):
        while True:
            options = [code]
            for i in range(COUNT):
                old = (code>>(4*i))&15
                for change in (-width,width):
                    if 0<=old+change<16:
                        options.append(code+(change<<(4*i)))
            new = max(options,key=score)
            steps.append([width,code,score(code),len(cache)])
            if new==code:
                break
            code = new
    flat = max([j*0x11111111 for j in range(16)],key=score)
    return dict(code=code,steps=steps,flat=flat,constant=score(flat),original=score(0),
                end=score(code),exams=len(scenes),tries=len(cache),
                opportunities=sum(len(s[0]) for s in scenes)*len(cache),work=work)


if __name__=="__main__":
    if sys.stdin.read().strip()!="[]":
        raise ValueError("no demonstrations accepted")
    print(json.dumps(design()))
