"""Reconstruct the sealed decisions with unpooled physical likelihoods.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
from hashlib import sha256

import numpy as np

from trust_source import borrow, check, journal
from audit_clock import clock, orient
from audit_transfer import reference
from freeze_teams import raw_data
from learner_repair import Q, SCALE
from score_validation import G, tag

UNITS = Q*16
ORDER = ("equal", "local", "trust", "half", "fixed", "supervised", "online", "static", "pair")


def incoming(codes):
    # Build the routing permutation in complete blocks, independently.
    out = []
    for i, code in enumerate(codes):
        pair, pos = divmod(i, 192)
        side, t = divmod(pos, 96)
        if (32 <= t < 64) == (pair % 2 == 0):
            out.append(codes[192*pair+96*(1-side)+t])
        else:
            out.append(code)
    check(sorted(codes) == sorted(out), "Packet histogram")
    return out


def posterior(mass, grid):
    return np.rint(Q*np.average(grid, axis=0, weights=mass)).astype(np.int64)


def update(w, ratio, share):
    factors = np.linspace(1, ratio, 21)
    w = w*factors
    return share/21+(1-share)*w/sum(w)


def reproduce(j, device, locked, codes, policy):
    grid, ids, table = reference()
    _, _, inc = clock()
    panel, s = device["panel"], device["action"]
    t = tag(panel)[0]
    check(panel == locked["panel"] == 1500000+j, "Wrong receiver")
    meter = sha256()
    actions = np.zeros((3072, len(ORDER), 11), dtype=np.int64)
    trajectory = np.zeros((3072, 5))
    future = np.zeros((3072, 11), dtype=np.int64)
    outgoing = []
    n = 40 if j else 288
    locs = [np.flatnonzero(ids == q) for q in range(71)]
    for i, code in enumerate(codes):
        e = 4000+i
        data, bill = borrow(raw_data(e, j, s)[:n], [792413, e, j])
        meter.update(journal(bill))
        sign, z = orient(panel, s, data)
        ell = table[z]
        if sign < 0:
            ell = ell[:, ::-1]
        actions[i, 0] = 16*posterior(np.exp(ell[:40].sum(0)), grid)
        if not j:
            ll = ell.sum(0)
            mass = np.exp(ll-ll.max())
            outgoing.append(int(np.argmax(np.bincount(ids, weights=mass))))
            actions[i, 1:] = 16*posterior(mass, grid)
            continue
        # Only the audit sees the final eight responses. Never feed these
        # into either weight update or the concentrated policies.
        future[i] = sign*inc[z[32:]].sum(0)
        if i % 96 == 0:
            memory = [np.ones(21)/21 for _ in range(3)]
        prior = [np.dot(w, np.arange(21))/20 for w in memory]
        selected = locs[code]
        mass = np.exp(ell[:32].sum(0))
        short = np.exp(ell[0]+ell[1])
        ratio, two = [v[selected].sum()*2772/(len(selected)*v.sum()) for v in (mass, short)]
        trajectory[i] = [*prior, ratio, two]
        actions[i, 1] = 16*posterior(mass, grid)
        actions[i, 2] = 16*posterior(mass[selected], grid[selected])
        for r, k in zip([.5, *prior], [3, 6, 7, 8], strict=True):
            weights = (1-r)*mass
            weights[selected] += 2772*r/len(selected)*mass[selected]
            actions[i, k] = 16*posterior(weights, grid)
        v = actions[i, 3]//16
        ix = sum(c < int(v@G@v) for c in policy["cutoffs"])
        actions[i, 4] = v*policy["fits"]["fixed"]["steps"][0]
        actions[i, 5] = v*policy["fits"]["adaptive"]["steps"][ix]
        memory = [update(w, f, h) for w, f, h in
                  zip(memory, [ratio, ratio, two], [1/32, 0, 1/32], strict=True)]
    check(locked["tape"] == meter.hexdigest(), "Changed acquisition")
    check(locked["broadcasts"] == outgoing, "Packet mismatch")
    local = actions@t
    check(locked["first"] == local[0].tolist(), "Wrong axes")
    check(locked["decisions"] == sha256(local.astype("<i4").tobytes()).hexdigest(),
          f"Physical decisions at {j}")
    state = np.rint(trajectory*100000).astype("<i4")
    check(locked["states"] == sha256(state.tobytes()).hexdigest(), f"State check at {j}")
    return actions, trajectory, future


def projected(actions, future, ppb):
    # Compare online with fixed half using the reserved readings only.
    # Dot products with the Gram matrix fit int64. Larger products use Python ints.
    u, v = actions[:, 3], actions[:, 6]
    d = (v-u)@G
    check(int(abs(G).sum())*4*UNITS**2 < 2**63, "Gram bound")
    cost = ((u+v)*d).sum(1)
    signal = (future.astype(object)*d).sum(1)
    bias = abs(d).sum(1)*(2.0*UNITS*ppb/10**9)
    return 2*UNITS*signal.astype(float)/(8*SCALE)-cost, bias
