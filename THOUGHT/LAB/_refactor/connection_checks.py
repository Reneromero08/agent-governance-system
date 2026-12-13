"""Small CPU checks of transferred ideas. Only read the requested evidence."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

if __package__:
    from .connections import COMPASS
else:
    from connections import COMPASS


HOME = Path(__file__).resolve().parents[3] / COMPASS


def evidence(folder, filename, key, *sources):
    def read(name):
        path = HOME / folder / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing or indirect evidence: {path}")
        return path.read_bytes()

    raw = read(filename)
    record = json.loads(raw)
    for name in sources:
        if hashlib.sha256(read(name)).hexdigest() != record[key][name]:
            raise ValueError(f"Source differs from {filename}: {name}")
    return record, hashlib.sha256(raw).hexdigest()


def policy_check(tree, table):
    """How many stops admit a wrong primary bit after at most one flipped reply?"""
    nodes, leaves = Counter(), Counter()
    unsafe = 0

    def visit(node, errors, depth):
        nonlocal unsafe
        nodes[str(depth)] += 1
        if isinstance(node, int):
            leaves[str(depth)] += 1
            unsafe += int(np.any(errors.reshape(2, 31)[1 - node] <= 1))
            return
        pivot, code, zero, one = node
        if not (-15 <= pivot <= 15 and code in range(2, 128, 2)):
            raise ValueError("Policy outside the binary question family")
        answers = table[pivot + 15, code // 2 - 1]
        for reply, child in enumerate((zero, one)):
            visit(child, errors + (answers != reply), depth + 1)

    visit(tree, np.zeros(62, dtype=int), 0)
    return dict(nodes=nodes, leaves=leaves, unsafe=unsafe)


def pair_screen(table):
    """MERA principal angles and FORMULA Q07 projector participation on real settings."""
    bases = []
    for rows in table:
        # The six single-bit questions are disjoint indicators. Drop empty
        # columns after projecting onto the 62 settings, before normalizing.
        q = rows[(1 << np.arange(6)) - 1].T
        q = q[:, q.any(axis=0)]
        bases.append(q / np.linalg.norm(q, axis=0))
    scores, pr = {}, {}
    for i, j in combinations(range(len(bases)), 2):
        a, b = bases[i], bases[j]
        pair = (i - 15, j - 15)
        cos = np.linalg.svd(a.T @ b, compute_uv=False)
        scores[pair] = round(float(cos @ cos), 10)
        # Q07's equal-cosine control generalizes by summing the squares.
        total = a.shape[1] + b.shape[1]
        pr[pair] = total**2 / (total + 2 * scores[pair])
        matrix = a @ a.T + b @ b.T
        direct = np.trace(matrix)**2 / np.sum(matrix**2)
        if not np.isclose(direct, pr[pair], atol=1e-9, rtol=0):
            raise ValueError(f"Projector check failed at {pair}")
    # Select every maximum without supplying the shift, winners or group size.
    top = max(scores.values())
    winners = {pair for pair, value in scores.items() if value == top}
    before = sorted(pair for pair, value in pr.items() if value < min(pr[p] for p in winners))
    return scores, winners, before


def anonymous_scores(letters):
    """Only equality of symbols within a family is visible here."""
    groups = letters[:, :, None] == letters[:, None, :]
    # P[x,y] = 1 / class size for matching letters, otherwise zero.
    # The inner product of two projectors is the sum of squared principal cosines.
    projectors = (groups / groups.sum(axis=2, keepdims=True)).reshape(len(letters), -1)
    return (projectors @ projectors.T)[np.triu_indices(len(letters), 1)]


def relabel_control(levels):
    """Synthetic control inspired by Task Equivalence, independent of its trials."""
    rng = np.random.default_rng(7722)
    changed = 0
    for _ in range(64):
        order = rng.permutation(len(levels))
        data = levels[order][:, rng.permutation(levels.shape[1])]
        letters = np.array([rng.permutation(7)[np.log2(row).astype(int)] for row in data])
        scores = anonymous_scores(letters)
        # Only the scorer gets the family order, after the overlap calculation.
        gaps = np.abs(order[:, None] - order)[np.triu_indices(len(order), 1)]
        expected = 2 + np.log2(gaps & -gaps)
        if not np.allclose(scores, expected, atol=1e-9, rtol=0):
            raise ValueError("Hidden-family hierarchy did not match")
        # Keep the symbol histogram but break one family's token correspondence.
        letters[0] = rng.permutation(letters[0])
        changed += int(not np.allclose(anonymous_scores(letters), scores, atol=1e-9, rtol=0))
    return dict(relabelings=64, comparisons=64 * len(scores), disrupted=changed,
                pairs_by_score=dict(sorted(Counter(map(round, scores)).items())))


def fault():
    record, sha = evidence("fault_depth", "depth.json", "sources", "inspection.py", "synthesis.py")
    p = np.arange(31)
    x = np.arange(64)
    settings = np.r_[p, p + 32]
    levels = np.gcd(64, x - p[:, None])
    # MERA's principal cosines on the six disjoint even-gap classes.
    # Even codes exclude the odd-gap class. Compare full 64-slot spaces first.
    basis = (levels[:, :, None] == (1 << np.arange(1, 7))).astype(float)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    aligned = basis[p[:, None], x ^ p[:, None]]

    def cosines(q):
        return np.linalg.svd(q[:-1].transpose(0, 2, 1) @ q[1:], compute_uv=False)

    raw, shifted = cosines(basis), cosines(aligned)
    codes = np.arange(2, 128, 2)[:, None]
    actual = (levels[:, None, settings] & codes) != 0
    template = (np.gcd(64, x) & codes) != 0
    reused = np.stack([template[:, settings ^ pivot] for pivot in p])
    if not np.array_equal(actual, reused) or not np.allclose(raw, 0) or not np.allclose(shifted, 1):
        raise ValueError("Alignment failed")
    policy = policy_check(record["policy"], reused)
    if policy["unsafe"] or any(policy[k] != record["prefixes"][k] for k in ("nodes", "leaves")):
        raise ValueError("Reconstructed questions fail the recorded policy")
    scores, winners, before = pair_screen(reused)
    resolution, resolution_sha = evidence("fault_depth", "resolution.json", "sources", "depth.json", "resolution.py")
    expected = {tuple(sorted(row["pivots"])) for row in resolution["neighbors"]}
    if winners != expected or resolution["sources"]["depth.json"] != sha:
        raise ValueError("Strongest pairs disagree with the saved ambiguity witnesses")
    # Negative control. High retained energy alone need not preserve binary decisions.
    u, s, vt = np.linalg.svd(actual.reshape(-1, 62).astype(float), full_matrices=False)
    approx = ((u[:, :16] * s[:16]) @ vt[:16] >= 0.5).reshape(actual.shape)
    return dict(depth_sha256=sha, resolution_sha256=resolution_sha,
                pairs=len(scores), strongest=len(winners), shared_score=max(scores.values()),
                anonymous=relabel_control(levels[:, settings]),
                lower_participation=before, adjacent_pairs=len(raw), mean_cosines=[float(raw.mean()), float(shifted.mean())],
                exact_answers=int(actual.size), prefixes=sum(policy["nodes"].values()),
                leaves=sum(policy["leaves"].values()), unsafe=policy["unsafe"],
                rank16_energy=float(sum(s[:16]**2) / sum(s**2)),
                rank16_errors=int(np.count_nonzero(approx != actual)),
                rank16_unsafe=policy_check(record["policy"], approx)["unsafe"])


def walsh(values):
    """Unnormalized, exact integer Walsh transform along the final axis."""
    out = np.array(values, dtype=np.int64, copy=True, order="C")
    n = out.shape[-1]
    if not n or n & (n - 1):
        raise ValueError("Expected a power of two")
    width = 1
    while width < n:
        blocks = out.reshape(-1, 2, width)
        a, b = blocks[:, 0].copy(), blocks[:, 1].copy()
        blocks[:, 0], blocks[:, 1] = a + b, a - b
        width *= 2
    return out


def joint_counts(words):
    """For each population and XOR shift recover all four joint counts."""
    u, v = words[:, :, 0], words[:, :, 1]
    size = u.shape[-1]
    products = (walsh(u) * walsh(v)).sum(axis=1)
    both = walsh(products) // size
    a, b = (q.sum(axis=(1, 2))[:, None] for q in (u, v))
    bins = np.stack((u.shape[1] * size - a - b + both, a - both, b - both, both), axis=-1)
    return bins.transpose(1, 0, 2), products[0] - products[1]


def joint():
    tape, tape_sha = evidence("joint_sampling", "tape.json", "hashes", "source.py")
    geometry, geo_sha = evidence("joint_sampling", "geometry.json", "hashes", "geometry.py")
    masks = np.array([m for _, m in tape["worlds"]])
    if masks.shape != (8, 3) or np.any((masks < 0) | (masks > 255)):
        raise ValueError("Expected eight worlds with three eight-bit loss masks")
    twins = [[i for i in range(8) if i.bit_count() % 2 == b] for b in (0, 1)]
    words = (masks[twins][..., None] >> np.arange(8)) & 1
    cells, differences = 0, {}
    for pair in combinations(range(3), 2):
        bins, spectrum = joint_counts(words[:, :, list(pair)])
        if not np.array_equal(bins, geometry["shared"][str(pair)]["shifted"]):
            raise ValueError(f"Walsh prediction disagrees for {pair}")
        cells += bins.size
        differences[str(pair)] = dict(spectrum=spectrum.tolist(), both=(bins[:, 0, 3] - bins[:, 1, 3]).tolist())
    return dict(tape_sha256=tape_sha, geometry_sha256=geo_sha, cells=cells, differences=differences)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=("fault", "joint"))
    args = cli.parse_args()
    try:
        print(json.dumps(fault() if args.case == "fault" else joint(), indent=2))
    except (ValueError, OSError, KeyError) as exc:
        cli.error(str(exc))
