"""Execute the proof -> generation -> new counterexample feedback loop on Wall 3.

FRAME: bridge
CONSTRUCTION INPUTS: source map, certified pairings, group probe and symmetry generators
VERIFICATION INPUTS: Neon's full readout solver and the direct parity checks
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts
"""
from collections import Counter
from hashlib import sha256
import importlib.util

from cycles import expand, learn, require
from generator import sections, solve_plane, quotient
from witness import PEER, SOURCE, folded, reference, replay, rejected, sums, templates

SOLVER = "34481219e4841d1c7a1f00b91a4130c220ef8bef3407522c3ee89587b76ba731"
LIMIT = 32


def oracle():
    path = PEER.with_suffix(".py")
    require(sha256(path.read_bytes()).hexdigest() == SOLVER, "solver changed")
    spec = importlib.util.spec_from_file_location("neon_oracle", path)
    solver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)
    return solver


def blocks(c):
    return [c[i:i+4] for i in range(0, 16, 4)]


def source_data():
    c = reference()
    p = folded(c)
    mask, generators = learn(replay(c, t, d) for d, t in enumerate(p, 1))
    counts = sorted(Counter(len(x[1]) for x in p).items())
    plane = min(sections(mask))
    print("Folds", len(p), counts, "compiled", generators, "plane", plane, flush=True)
    return dict(source=SOURCE, solver=SOLVER, cols=c, templates=len(templates()),
                folds=p, arities=counts, roots=generators, plane=list(plane))


def recover(data):
    # Use the retained program without access to any reference columns.
    mask = expand([w for w, n in data["roots"]])
    require(len(mask) == sum(n for w, n in data["roots"]), "wrong orbit size")
    return mask


def feedback(data):
    prior = recover(data)
    # The first three exclusions already determine which planes survive
    # on this slice. The first new failure is selected before scoring.
    plane = tuple(data["plane"])
    hits, cost = solve_plane(plane, prior, limit=1)
    k = sums(hits[0])
    c = quotient(k)
    proof = rejected(k)
    require(proof is not None, "no new contradiction")
    mask, fresh = learn([replay(c, proof)], prior)
    require(fresh and set(k) & mask and not set(k) & prior, "ineffective update")
    print("First fresh failure", hits[0], "new exclusions", fresh, flush=True)
    return dict(plane=list(plane), failed=hits[0], cols=c, proof=proof, cost=cost,
                additions=fresh, roots=data["roots"] + fresh)


def compare(early, late):
    solver = oracle()
    results = {}
    plane = tuple(early["plane"])
    for name, mask in (("off", set()), ("folds", recover(early)), ("feedback", recover(late))):
        bases, cost = solve_plane(plane, mask, limit=LIMIT)
        require(len(bases) == LIMIT, "insufficient leaves")
        scores, violations = [], []
        for bs in bases:
            k = sums(bs)
            cols = quotient(k)
            require(len(k) == 64 and len(sums(cols)) == 1024, "not ten bits")
            ok = solver.exact_f2_solvable(blocks(cols), 4, 10)
            scores.append(ok)
            violations.append(sum(w in templates() for w in k))
            if not ok:
                replay(cols, rejected(k))
            else:
                require(not violations[-1], "unsound cut")
        results[name] = dict(bases=bases, sat=scores, violations=violations,
                             work=cost, passed=sum(scores))
        print(name, sum(scores), "/", LIMIT, cost, flush=True)
    require(results["folds"]["bases"][0] == late["failed"], "feedback drift")
    return results


def complete(data, scanner=None):
    mask = recover(data)
    planes = sections(mask)
    rows, survivors = [], []
    for plane, count in planes.items():
        bases, cost = solve_plane(plane, mask, scanner=scanner)
        rows.append(dict(plane=list(plane), multiplicity=count, cost=cost, charts=len(bases)))
        survivors.extend(bases)
    print("Section charts", [r["charts"] for r in rows], flush=True)
    return dict(planes=rows, bases=survivors)


def solve(basis):
    cols = quotient(sums(basis))
    tables = oracle().exact_f2_solve_readouts(blocks(cols), 4, 10)
    require(tables is not None, "no exact readouts")
    # Evaluate all addresses by incremental subset doubling.
    addresses = []
    for b in [[0]*4]+blocks(cols):
        row = [0]
        for x in b:
            row += [t ^ x for t in row]
        addresses.append(row)
    for r in range(1024):
        for x in range(16):
            require(sum(t[r ^ a[x]] for t, a in zip(tables, addresses)) % 2 == (x == 15),
                    "table lookup")
    return cols, tables
