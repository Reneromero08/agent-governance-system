"""Find influential actions and learn every minimal intervention from one-bit replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh learn246.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover influential assumptions from anonymous intervention results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
import json
import sys


def bits(mask):
    while mask:
        b = mask & -mask
        yield b
        mask ^= b


def subsets(mask):
    j = mask
    while True:
        yield j
        if not j:
            return
        j = (j-1)&mask


class Frontier:
    """Represent two closed families by their boundary elements."""
    def __init__(self,baseline,query):
        self.yes = {0} if baseline else set()
        self.no = set() if baseline else {0}
        self.query = query
        self.seen = {0:baseline}

    def known(self,s):
        if any(s&t==t for t in self.yes):
            return True
        if any(s&t==s for t in self.no):
            return False
        return None

    def read(self,s):
        answer = self.known(s)
        if answer is not None:
            return answer
        y = self.query(s)
        if type(y) is not bool:
            raise ValueError("The teacher returns one bit")
        self.seen[s] = y
        if y:
            self.yes = {k for k in self.yes if k&s!=s}|{s}
        else:
            self.no = {k for k in self.no if k&s!=k}|{s}
        return y

    def split(self,lo,hi):
        # Search for an adjacent change along a chain. An individual
        # action can be pivotal with other actions already engaged.
        while (hi^lo).bit_count()>1:
            delta = list(bits(hi^lo))
            mid = lo|sum(delta[:len(delta)//2])
            if self.read(mid):
                hi = mid
            else:
                lo = mid
        return lo,hi


def discover(size,initial,ask):
    universe = (1<<size)-1
    known = 0
    trace = []
    proofs = []
    found = []
    success = {}
    trials = {}

    def read(i,s):
        y = ask(i,s)
        trace.append([i,s,int(y)])
        return y

    for i,free in enumerate(initial):
        f = Frontier(free,lambda s:read(i,s))
        while not free:
            before = known
            # Check the two extreme completions of each setting on known
            # buttons. Agreement covers every combination of the others.
            points = sorted(subsets(known),key=lambda t:(t.bit_count(),t))
            for lo in points:
                hi = lo|(universe^known)
                if f.known(lo) is True or f.known(hi) is False:
                    continue
                # Reuse frequencies solely to choose which end to ask first.
                high_first = 2*success.get(lo,0)<trials.get(lo,0)
                if high_first:
                    if not f.read(hi) or f.read(lo):
                        continue
                elif f.read(lo) or not f.read(hi):
                    continue
                a,b = f.split(lo,hi)
                bit = a^b
                if bit&known or bit.bit_count()!=1 or f.known(a) or not f.known(b):
                    raise ValueError("Broken split")
                found.append(dict(action=bit.bit_length()-1,row=i,off=a,on=b,
                                  at=len(trace),direct=a in f.seen and b in f.seen))
                known |= bit
                break
            if known==before:
                for s in points:
                    trials[s] = trials.get(s,0)+1
                    success[s] = success.get(s,0)+int(f.known(s))
                break
        proofs.append([sorted(f.yes),sorted(f.no)])
    return dict(actions=[b.bit_length()-1 for b in bits(known)],witnesses=found,
                frontier=proofs,trace=trace)


if __name__=="__main__":
    def query(i,s):
        print(json.dumps([i,s]),flush=True)
        return json.loads(input())
    # Only a width and an anonymous initial bit vector cross this boundary.
    width,initial = json.loads(input())
    result = discover(width,initial,query)
    print(json.dumps(result,sort_keys=True),flush=True)
