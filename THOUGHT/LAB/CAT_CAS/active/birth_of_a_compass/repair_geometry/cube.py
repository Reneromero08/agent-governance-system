"""Determine the complete uncertainty set and the first informative intervention.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
"""
from collections import Counter
from fractions import Fraction as F
from math import factorial

import numpy as np

from repair_source import HOME, PINS, check, seal, source_hashes, verify
from blind_maps import candidates, design, exact_rank, fibers, image_table, kernel, masks, response
from world_repair import lower, orbit, physical


def rank_mod(a, prime=1000003):
    a = np.asarray(a, dtype=np.int64).copy() % prime
    k = 0
    for j in range(a.shape[1]):
        rows = np.flatnonzero(a[k:, j])
        if len(rows):
            i = k+int(rows[0])
            a[[i, k]] = a[[k, i]]
            a[k] = (a[k]*pow(int(a[k, j]), -1, prime)) % prime
            a[k+1:] = (a[k+1:]-a[k+1:, j, None]*a[k]) % prime
            k += 1
    return k


def recover(data):
    family = candidates(11, data)
    table = image_table(11, family)
    for s, row in data.items():
        uniform = {k: F(len(v), len(family)) for k, v in fibers(table[s]).items()}
        check(row == uniform, "Uniform point does not fit observations")
    basis, edges, eq = kernel(table, data)
    check(np.all(abs(basis).sum(axis=1) == 1), "Coordinates must be disjoint")
    return family, table, basis, edges, eq


def independent(family, table, measured):
    # The Gram matrix sums agreement of the image sets over all old
    # probes. Rank mod a prime lower bounds rank over the rationals.
    gram = np.zeros((len(family),)*2, dtype=np.int64)
    for s in measured:
        gram += table[s, :, None] == table[s, None, :]
    return rank_mod(gram)


def coordinates(family, basis, edges):
    # Only the audit sees the physical interpretation of a learned axis.
    where = {f: j for j, f in enumerate(family)}
    true = np.zeros_like(basis)
    keys = {}
    for parity, offset, f in physical():
        true[where[f], offset] = 1-2*parity
        wiring = [(i-offset) % 11 for i in f]
        keys[where[f]] = (offset, sum(int(wiring[2*i] != 2*i) << i for i in range(4)))
    check(len(keys) == len(family) and len(set(keys.values())) == len(family), "Physical cover")
    wanted = [(i, j) for i in range(len(family)) for j in range(i+1, len(family))
              if keys[i][0] == keys[j][0] and (keys[i][1]^keys[j][1]).bit_count() == 1]
    check(edges == wanted, "Incorrect switch adjacency")
    check(np.all(np.abs(basis.T @ true).sum(axis=1) == 16) and
          np.all(np.abs(basis.T @ true).max(axis=0) == 16), "Wrong learned directions")
    return true


def search(table, basis):
    best, menu = design(11, table, basis, full=True)
    dim = basis.shape[1]
    by_weight = []
    all_quotient = set()
    discard = orbit()
    sensitive = []
    for k in range(12):
        gain = Counter()
        for s in masks(11, k):
            rank, norm = menu.get(s, (0, 0))
            _, _, collapsed = response(discard[table[s]], basis)
            reduced = exact_rank(collapsed)
            all_quotient.update(tuple(row) for row in collapsed.tolist() if any(row))
            gain[rank, reduced] += 1
            if rank:
                sensitive.append(s)
                check(rank == dim and reduced == 1, "Partial rank")
                check(all(len(set(row)) == 1 for row in collapsed.tolist()), "Phase dependence")
        by_weight.append(dict(weight=k, total=len(masks(11, k)),
                              ranks=[[a, b, m] for (a, b), m in sorted(gain.items())]))
    check(exact_rank(np.array(sorted(all_quotient))) == 1, "Total quotient rank")
    predicted = [s for s in range(2048)
                 if all(((s >> (2*j)) & 3) in (1, 2) for j in range(4))]
    check(set(sensitive) == set(predicted), "Missing intervention")
    return best, by_weight, sensitive


def example(table, basis, best):
    labels, mass, change = response(table[best], basis)
    # This perturbation preserves total parity frequency exactly.
    fault = np.array([1, -1]*5+[0], dtype=np.int64)
    diff = change @ fault
    _, _, reduced = response(orbit()[table[best]], basis)
    check(np.any(diff) and not (reduced @ fault).any(), "Fault must require phase")
    witnesses = []
    for j in range(change.shape[1]):
        ix = np.flatnonzero((mass == 1) & (change[:, j] == 1))
        if not len(ix):
            ix = np.flatnonzero((mass == 1) & (change[:, j] != 0))
        row = int(ix[0])
        witnesses.append([j, int(labels[row]), int(change[row, j])])
    check(len({x[1] for x in witnesses}) == len(witnesses), "Repeated witness")
    return dict(visible_cells=len(labels), singletons=int((mass == 1).sum()),
                isolating_cells=witnesses, balance=fault.tolist(),
                total_variation=str(F(int(abs(diff).sum()), 4*len(basis))),
                after_forgetting=0)


def run(write=False):
    g = verify()
    data, receipt = lower()
    family, table, basis, edges, eq = recover(data)
    rank = independent(family, table, data)
    dim = basis.shape[1]
    check(rank+dim == len(family), "Nullity mismatch")
    true = coordinates(family, basis, edges)
    best, menu, sensitive = search(table, true)
    files = [*PINS, "repair_source.py", "blind_maps.py", "world_repair.py", "cube.py"]
    record = dict(hashes=source_hashes(HOME, files), parent_pins=len(g.pins),
                  tape=receipt, old_settings=len(data), maps_before=factorial(11),
                  maps_after=len(family), distinct_constraints=len(eq), edges=len(edges),
                  sizes=abs(basis).sum(axis=0).tolist(), rank=rank, dimension=dim,
                  vertices=2**dim, probe=best, menu=menu, sensitive=sensitive,
                  quotient_dimension=1, example=example(table, true, best))
    seal("geometry.json", record, write)
    print("Exact family", len(family), "maps", dim, "degrees of freedom", flush=True)
    return record
