"""Search for finite symmetries and their measuring operations in anonymous coordinates.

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
import numpy as np


def generators(x,J):
    # Whiten the measurement axes by discarding their singular values.
    # A rotation of the right kernel changes no comparison of its rows.
    _,singular,vh = np.linalg.svd(J,full_matrices=True)
    rank = int(np.count_nonzero(singular>1.e-10))
    null = vh[rank:].T
    norms = np.linalg.norm(null,axis=1)
    todo = set(int(j) for j in np.flatnonzero(norms>1.e-7))
    groups = []
    while todo:
        pivot = max(todo,key=lambda j:norms[j])
        projected = null@(null[pivot]/norms[pivot])
        indices = np.array(sorted(j for j in todo
                     if abs(projected[j])>=(1-1.e-8)*norms[j]))
        todo.difference_update(indices.tolist())
        # Try local coordinates with constant velocity or velocity
        # proportional to the current state. Fit the signs, then verify
        # the entire snapped tangent really is invisible.
        proposals = []
        for law,base in enumerate((np.ones_like(x),x)):
            b = base[indices]
            if not np.all(b):
                continue
            sign = np.sign(b*projected[indices])
            tangent = b*sign
            error = np.linalg.norm(J[:,indices]@tangent)/np.linalg.norm(tangent)
            proposals.append((float(error),law,sign))
        if proposals:
            error,law,sign = min(proposals,key=lambda p:p[:2])
            if error<1.e-9:
                # Fix orientation without relying on a matrix address.
                sign *= sign[np.argmax(abs(x[indices]))]
                groups.append(dict(law=law,sites=indices.tolist(),sign=sign.astype(int).tolist()))
    groups.sort(key=lambda g:-max(abs(x[g["sites"]])))
    return groups,rank


def point(x,groups,message,inverse=False):
    y = x.copy()
    for g,digit in zip(groups,message,strict=True):
        sites = g["sites"]
        direction = np.array(g["sign"])*(-1 if inverse else 1)
        if g["law"]:
            # Reversible dyadic scale. Half turns are their own inverse.
            y[sites] = np.ldexp(y[sites],direction*((digit%8)-4))*(-1 if digit>=8 else 1)
        else:
            y[sites] += direction*(digit-8)/8
    return y


def probe(g,K):
    # Ranking by the response of two infinitesimal interventions in
    # opposite order. Constant shifts have velocity 1 and scalings x.
    # [x^a d/dx, x^b d/dx] is zero for a=b, otherwise +/-d/dx.
    sites = g["sites"]
    velocities = (0,1)
    law = g["law"]
    i,j,v = max(((i,j,v) for i in range(len(K)) for j in sites for v in velocities),
                key=lambda ijv:abs(K[ijv[0],ijv[1]]*(ijv[2]-law)))
    return [i,j,v]


def predicted(x,g,device,r):
    # Pull a local unit intervention at the moved coordinate back
    # through the candidate transformation. Compare all symbol levels.
    i,j,v = device
    s = g["sign"][g["sites"].index(j)]
    if g["law"]:
        c = (-1 if r>=8 else 1)*2.**(s*(r%8-4))
        return (x[j]*c)**v/c
    return (x[j]+s*(r-8)/8)**v


def instrument(x,K,groups):
    result = []
    for g in groups:
        device = probe(g,K)
        i,j,v = device
        levels = [predicted(x,g,device,r) for r in range(16)]
        delta = min(abs(a-b) for t,a in enumerate(levels) for b in levels[:t])
        if delta and abs(K[i,j])>1.e-8:
            result.append(dict(group=g,device=device,levels=levels,
                               slope=float(K[i,j]),gap=float(delta)))
    return result


def measure(ops,oracle,reverse=False,commute=False):
    # No parameter access in the decoder. Each scalar response comes
    # from the observation interface on a temporary copy.
    answer = []
    errors = []
    for op in ops:
        i,j,v = op["device"]
        eps = (-1 if reverse else 1)*2.**-17
        a = oracle(i,j,v^int(commute),eps)
        b = oracle(i,j,v^int(commute),-eps)
        estimate = (a-b)/(2*(2.**-17)*op["slope"])
        errors_by_value = [abs(estimate-z) for z in op["levels"]]
        gap = min(errors_by_value)/op["gap"]
        answer.append(int(errors_by_value.index(min(errors_by_value))) if gap<.25 else -1)
        errors.append(float(gap))
    return answer,max(errors,default=0.)
