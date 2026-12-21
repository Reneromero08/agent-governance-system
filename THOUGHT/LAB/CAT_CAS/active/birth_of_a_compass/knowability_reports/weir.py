"""Build new questions from the part that the current feedback leaves behind.

FRAME: readout
OFF-FRAME: inferring a reachable interference space and constructing a complete correction
CARRIER: catalytic_tape
REPRO: python3 -B audit_weir.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating measurements from the geometry of failed controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact linear software bench, no hardware claim
"""
from collections import deque
from fractions import Fraction as Q


class Limit(Exception):
    pass


def learn(prior,measure,mode):
    cache = {'':1}
    basis = ['']
    orth = [{0:Q(1)}]
    energy = [Q(1)]
    queue = deque([''])
    history = []
    work = [0,0,0]  # dot terms, coefficient updates, divisions

    def echo(w,t):
        key = w+t[::-1]
        key = min(key,key[::-1])
        if key not in cache:
            if len(cache)>10000 or len(key)>128:
                raise Limit
            cache[key] = measure(key)
        return cache[key]

    def challenge(w):
        residual = Q(echo(w,w))
        old = {}
        coord = {}
        for j,vec in enumerate(orth):
            if not residual and mode!='direct':
                break
            for i in vec:
                if i not in old:
                    old[i] = echo(w,basis[i])
            overlap = sum(coeff*old[i] for i,coeff in vec.items())
            work[0] += len(vec)
            if overlap:
                weight = overlap/energy[j]
                work[2] += 1
                residual -= overlap*weight
                for i,coeff in vec.items():
                    coord[i] = coord.get(i,0)-weight*coeff
                    work[1] += 1
            assert residual>=0
        if residual:
            if len(basis)>=256:
                raise Limit
            coord[len(basis)] = Q(1)
            basis.append(w)
            orth.append({i:c for i,c in coord.items() if c})
            energy.append(residual)
            queue.append(w)
        return str(residual)

    old_words = set(prior)
    status = 'closed'
    try:
        while queue:
            parent = queue.popleft()
            options = sorted((parent+a for a in '0123'),key=lambda w:w not in old_words)
            for w in options:
                before = len(cache)
                left = challenge(w)
                history.append([w,left,len(cache)-before])
    except Limit:
        status = 'unresolved'
    return dict(status=status,words=basis,trace=history,work=work,
                orth=[[[i,str(x)] for i,x in vec.items()] for vec in orth],
                energy=list(map(str,energy)))


def feedback(obj,sense,add):
    # Read each raw covector once. Combine the resulting rank-one
    # corrections before executing the stock preparations.
    words = obj['words']
    signal = [sense(w) for w in words]
    changes = [Q(0)]*len(words)
    for pairs,norm in zip(obj['orth'],obj['energy'],strict=True):
        v = [(i,Q(x)) for i,x in pairs]
        factor = sum(x*signal[i] for i,x in v)/Q(norm)
        for i,x in v:
            changes[i] -= x*factor
    for w,d in zip(words,changes,strict=True):
        if d:
            add(w,d)
