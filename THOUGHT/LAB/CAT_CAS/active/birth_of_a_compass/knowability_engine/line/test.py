"""Construct critical transcripts before releasing the reserved challenges.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from acquire import load
from design import check, BANK, HEIGHTS, EXTRA, R, receipt
from spatial import rotate, HALF
from hull import fit


def direct_goals():
    # Decompose a prescribed signal into two real lines at each height.
    goals = [[1, 1, 0] for d in BANK]
    for t in HEIGHTS:
        a, b, c = [rotate(d, t) for d in BANK]
        det = (b.conjugate()*c).imag
        check(0 not in det, "resonant lines")
        z = a/20
        goals[0].append(R(1)/20)
        goals[1].append(2*(z.conjugate()*c).imag/det)
        goals[2].append(2*(b.conjugate()*z).imag/det)
    return goals


def prescribe(bank):
    weights, stats = [], []
    for group, rhs in zip(bank, direct_goals()):
        cols = [[1, w[0], w[5], *w[1:4]] for w in group]
        sol, result = fit(cols, rhs, [0]*len(cols))
        stats.append(result)
        weights.append(sol)
    return weights, stats


def common(bank):
    cols, rewards = [], []
    for i, (d, group) in enumerate(zip(BANK, bank)):
        scale = R(1) if not i else -HALF
        for w in group:
            col = [int(i == j) for j in range(3)]+[scale*w[0], scale*w[5]]
            for j, t in enumerate(HEIGHTS, 1):
                raw = scale*rotate(d, t)*w[j]
                col.extend([raw.real, raw.imag])
            cols.append(col)
            rewards.append(w[1] if not i else 0)
    sol, result = fit(cols, [1, 1, 1]+[0]*8, rewards)
    if sol is None:
        return None, result
    weights = []
    for group in bank:
        weights.append(sol[:len(group)])
        sol = sol[len(group):]
    return weights, result


def mix(d, weights, group):
    vals = [sum(v*w for v, w in zip(weights, row)) for row in zip(*group)]
    out = [sum(weights), vals[5], vals[0]]
    for j, t in enumerate((*HEIGHTS, EXTRA), 1):
        z = vals[j]*rotate(d, t)
        out.extend((z.real, z.imag))
    return out+[vals[6], vals[7]]


def rounded(v):
    integer = (v*2**36+HALF).floor().unique_fmpz()
    check(integer is not None, ("uncertain 36-bit code", v))
    return int(integer)


def grade(bank, weights):
    direct, a, b = [mix(d, w, g) for d, w, g in zip(BANK, weights, bank)]
    outside = [(x+y)/2 for x, y in zip(a, b)]
    for x, y in zip(direct[:9], outside[:9]):
        check(0 in x-y and abs(x-y) < R("1e-16"), "matched packet")
    u, v = list(map(rounded, direct)), list(map(rounded, outside))
    check(u[:9] == v[:9] and u[12]-v[12] == 2**36, "physical challenge")
    return dict(target=u, foreign=v, shared_values=list(map(float, direct[:9])),
                extra_complex=u[9:11] != v[9:11], prime5=u[11] != v[11],
                predicted=u[12] != v[12],
                gap_radius=max(float(abs(x-y).upper()) for x, y in zip(direct[:9], outside[:9])))


def run():
    bank = load()
    w, fixed = prescribe(bank)
    v, joint = common(bank)
    out = dict(fixed=fixed, joint=joint)
    if all(g is not None for g in w):
        out["prescribed_test"] = grade(bank, w)
    if v is not None:
        out["joint_test"] = grade(bank, v)
    return out


if __name__ == "__main__":
    result = run()
    print(result, flush=True)
    receipt("cases.json", result)
