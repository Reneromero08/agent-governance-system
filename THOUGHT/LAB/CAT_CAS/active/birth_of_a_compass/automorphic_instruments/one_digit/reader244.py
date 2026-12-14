"""Learn a minimum fixed-width refinement from incompatible words on stdin.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh fit244.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a rank message from ambiguous pairs and certify its cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed four-packet recorder on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from collections import deque
from hashlib import sha256
from itertools import combinations, permutations
import json
import sys


def color(vertices, edges, n):
    """Exact coloring. First-use color order removes only color renamings."""
    nbr = {v:set() for v in vertices}
    for a,b in edges:
        if a == b:
            return None
        nbr[a].add(b)
        nbr[b].add(a)
    marks = {}
    def visit(used):
        if len(marks)==len(nbr):
            return True
        def key(v):
            return len({marks[w] for w in nbr[v] if w in marks}),len(nbr[v]),-v
        v = max(nbr.keys()-marks.keys(),key=key)
        blocked = {marks[w] for w in nbr[v] if w in marks}
        for c in range(min(used+1,n)):
            if c not in blocked:
                marks[v] = c
                if visit(max(c+1,used)):
                    return True
                del marks[v]
        return False
    return marks if visit(0) else None


def obstruction(size,edges):
    """An odd cycle certifies more than two labels, even outside this language."""
    adj = [set() for _ in range(size)]
    for a,b in edges:
        adj[a].add(b)
        adj[b].add(a)
    paths = {}
    for start in range(size):
        if start in paths:
            continue
        paths[start] = [start]
        queue = deque([start])
        while queue:
            i = queue.popleft()
            for j in sorted(adj[i]):
                if j not in paths:
                    paths[j] = paths[i]+[j]
                    queue.append(j)
                elif (len(paths[i])-len(paths[j]))%2==0:
                    a,b = paths[i],paths[j]
                    k = 0
                    while k+1<min(len(a),len(b)) and a[k+1]==b[k+1]:
                        k += 1
                    return a[k:]+b[k+1:][::-1]
    return []


def comparison_order(n):
    # No position gets a shorter code. Use the same tie-break on every fit.
    def key(pair):
        return sha256(("Study244/"+str(pair)).encode("ascii")).digest()
    return sorted(combinations(range(n),2),key=key)


def fit(n,examples):
    words = list(permutations(range(n)))
    index = {w:i for i,w in enumerate(words)}
    edges = sorted({tuple(sorted((index[tuple(a)],index[tuple(b)]))) for a,b in examples})
    if any(i==j for i,j in edges):
        raise ValueError("A recorder word cannot distinguish itself")
    size = len(words)
    chi = next(c for c in range(1,size+1) if color(range(size),edges,c) is not None)
    width = (chi-1).bit_length()
    odd = obstruction(size,edges)
    if bool(odd)!=(width>1):
        raise ValueError("Invalid binary certificate")
    clique = next((q for q in combinations(range(size),chi)
                   if all(e in edges for e in combinations(q,2))),())
    moves = comparison_order(n)
    answers = {p:[int(w[p[0]]<w[p[1]]) for w in words] for p in moves}
    misses = [(p,sum(answers[p][a]==answers[p][b] for a,b in edges)) for p in moves]
    base = dict(edges=edges,symbol_min=chi,bits=width,odd_cycle=odd,clique=clique,
                comparison_failures=misses,solutions=[p for p,m in misses if not m])
    # Exhaustively enumerate subsets, then allow arbitrary processing of the
    # comparison results. The transmitted code can be shorter than the view.
    trials = []
    for count in range(len(moves)+1):
        tested = 0
        for choices in combinations(moves,count):
            tested += 1
            view = [sum(answers[p][i]<<k for k,p in enumerate(choices)) for i in range(size)]
            if any(view[a]==view[b] for a,b in edges):
                continue
            graph = {(view[a],view[b]) for a,b in edges}
            paint = color(set(view),graph,1<<width)
            if paint is None:
                continue
            # Keep the natural orientation of a one-comparison answer.
            if count==1:
                paint = {v:v for v in view}
            code = [paint[v] for v in view]
            if not all(code[u]!=code[v] for u,v in edges):
                raise ValueError("Invalid refinement")
            return dict(base,reads=choices,lookup=sorted(paint.items()),code=code,
                        trials=trials+[tested],symbols_used=len(set(code)))
        trials.append(tested)
    raise ValueError("Comparisons do not separate permutations")


if __name__=="__main__":
    # A batch is only a transport optimization. Every call starts from zero.
    for row in sys.stdin:
        n,examples = json.loads(row)
        print(json.dumps(fit(n,examples),sort_keys=True),flush=True)
