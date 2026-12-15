"""Distill an arm program from the images of two possible completions. No books.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B pair45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a measurement rule by simulating opposing answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
import json
import sys


def bits(p,turn,visit):
    # Seven Boolean inputs. No feature crosses are provided.
    return int(p<0) | (turn&7)<<1 | (visit&7)<<4


def act(terms,p,turn,visit):
    x = bits(p,turn,visit)
    return 16+(sum((x&m)==m for m in terms)&1)


def design(support,phases,work):
    """Choose experiments under two rival completions before either has answered."""
    examples = {}
    for p in phases:
        for calendar in range(1,256):
            visits = [i for i in range(8) if (calendar>>i)&1]
            counts = (0,0)
            for v,q in enumerate(visits):
                choices = []
                for arm,visible in support.items():
                    # Does this hypothetical world have any possible nonempty
                    # output through that arm's inherited observation filter?
                    new = tuple(c+int(y*p**q in visible) for y,c in zip((-1,1),counts))
                    choices.append((min(new),new,arm))
                    work["worlds"] += 2
                # Lexicographic tie break on the coverage vector, then arm.
                _,counts,a = max(choices)
                key = bits(p,q,v)
                if examples.setdefault(key,a-16)!=a-16:
                    raise ValueError("features cannot express this policy")
    return sorted(examples.items())


def distill(examples,work):
    """Eliminate monomials over GF(2), lower degree first. Stop at consistency."""
    basis = {}
    goal = sum(y<<i for i,(_,y) in enumerate(examples))
    result = 0
    for m in sorted(range(128),key=lambda x:(x.bit_count(),x)):
        v = sum(int(x&m==m)<<i for i,(x,_) in enumerate(examples))
        work["truth_cells"] += len(examples)
        program = 1<<m
        while v:
            k = v.bit_length()-1
            if k not in basis:
                basis[k] = (v,program)
                break
            col,mask = basis[k]
            v ^= col
            program ^= mask
            work["reductions"] += 1
        while goal and goal.bit_length()-1 in basis:
            col,mask = basis[goal.bit_length()-1]
            result ^= mask
            goal ^= col
            work["reductions"] += 1
        if not goal:
            return [i for i in range(128) if (result>>i)&1]
    raise ValueError("no consistent classifier")


def compile_policy(support):
    work = Counter()
    examples = design(support,(-1,1),work)
    terms = distill(examples,work)
    for x,y in examples:
        if sum(x&m==m for m in terms)%2!=y:
            raise ValueError("wrong projection")
    return dict(terms=terms,examples=examples,work=work)


if __name__=="__main__":
    print(json.dumps(compile_policy({int(k):v for k,v in json.load(sys.stdin).items()})))
