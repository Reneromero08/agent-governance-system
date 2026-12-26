"""No target execution. Transform known structures into integer observation intervals."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys

from .questions import HERE, COMPASS, SCALE, require, key, wire


def cases(panel, job):
    """Rows consist of a possible hidden state answer and its predicted observations."""
    if panel == "resident24":
        modes = job["request"]
        rows = [[0]*len(job["keep"])]
        for mode in modes:
            rows.append([mode+1 if (j % 6 == mode or 6+j % 12 == mode) else 0
                         for j in (job["layout"][i] for i in job["keep"])])
        return rows, list(range(len(rows))), 0, 0
    if panel == "compass384":
        original = sys.path.copy()
        sys.path.insert(0, str(COMPASS))
        try:
            import compass_world as w
        finally:
            sys.path[:] = original
        require(Path(w.__file__).resolve() == COMPASS/"compass_world.py", "wrong sensor")
        rows = w.CONJ[job["routes"]].T.tolist()
        labels = w.PAIR_VALUES[job["state"], :, job["pair"]].tolist()
        require(len(rows) == len(labels) == 384, "all frames required")
        return rows, labels, 0, 0
    atoms = [[value for row in job["centers"] for value in row[i]] for i in range(7)]
    # Pure atoms and one positive mixture for each support. Every support differs.
    rows = [[101*v for v in atom] for atom in atoms]
    for (a, b), h in zip(combinations(atoms, 2), job["weights"], strict=True):
        rows.append([h*x+(101-h)*y for x, y in zip(a, b)])
    return rows, list(range(28)), 101*(SCALE//job["noise_den"]), 101*(SCALE >> (job["precision"]+1))


def margin(rows, labels, radius, error):
    """Closest pair with conflicting answers. Return the witness as well as the decision."""
    minimum, pair, count = None, None, 0
    for a, x in enumerate(rows):
        for b in range(a):
            if labels[a] == labels[b]:
                continue
            count += 1
            delta = max(abs(v-w) for v, w in zip(x, rows[b], strict=True))
            if minimum is None or delta < minimum:
                minimum, pair = delta, [b, a]
    require(pair is not None, "constant target")
    obs = minimum-2*radius
    eps = 2*error
    return dict(label="yes" if obs > eps else "no" if obs <= -eps else "defer",
                obs=obs, eps=eps, pair=pair, pairs=count)


def direct(panel, job):
    """Cheap domain methods get all the same calibration and labels."""
    if panel == "resident24":
        covered = set()
        for i in job["keep"]:
            k = job["layout"][i]
            covered.update([k%6, 6+k%12])
        return "yes" if covered.issuperset(job["request"]) else "no"
    rows, answers, r, e = cases(panel, job)
    if panel == "compass384":
        groups = {}
        for x, answer in zip(rows, answers):
            if groups.setdefault(tuple(x), answer) != answer:
                return "no"
        return "yes"
    doubt = False
    for a, b in combinations(rows, 2):
        gaps = [abs(u-v) for u, v in zip(a,b)]
        if all(g+2*e <= 2*r for g in gaps):
            return "no"
        if not any(g-2*e > 2*r for g in gaps):
            doubt = True
    return "defer" if doubt else "yes"


def specialize(predictions):
    """Instantiate the signed claims. The live proof remains conditional on calibration."""
    src = ["namespace QCHTransfer"]
    for i, pred in enumerate(predictions):
        obs, eps = pred["obs"], pred["eps"]
        tag = f"theorem case{i:02d}"
        if pred["label"] == "defer":
            src.append(f"{tag} : (({obs}:Int)-{eps} <= 0 /\\ 0 <= ({obs}:Int)+{eps}) /\\ "
                       f"(({obs}:Int)-{eps} <= 1 /\\ 1 <= ({obs}:Int)+{eps}) := "
                       f"refuse ({obs}) {eps} (by decide) (by decide)")
        else:
            target, side = ("0 < t", "1") if pred["label"] == "yes" else ("t <= 0", "2")
            src.append(f"{tag} (t : Int) (cal : ({obs}:Int)-{eps} <= t /\\ t <= ({obs}:Int)+{eps}) : "
                       f"{target} := (sign_certificate ({obs}) {eps} (by decide)).{side} (by decide) t cal")
    src.append("end QCHTransfer")
    return (HERE/"Transfer.lean").read_text() + "\n" + "\n".join(src) + "\n"


def forecast(panel, jobs, method):
    if method == "direct":
        return {"labels": [direct(panel, j) for j in jobs]}
    decisions, reversed_labels = [], []
    for j in jobs:
        rows, answers, r, e = cases(panel, j)
        dec = margin(rows, answers, r, e)
        decisions.append(dec)
        if method == "formal":
            reversed_labels.append(margin([x[::-1] for x in rows[::-1]], answers[::-1], r, e)["label"])
    labels = [item["label"] for item in decisions]
    if method == "arithmetic":
        return {"labels": labels}
    require(method == "formal", "unknown method")
    from FORMALGEN.formalgen.theorem_library import TheoremLibrary
    bridge = specialize(decisions)
    proof = TheoremLibrary().certify(["wave7"], bridge)
    require(all(f"QCHTransfer.case{i:02d}" in proof["public"] for i in range(len(jobs))),
            "unproved forecast")
    return dict(labels=labels, reversed=reversed_labels, certificates=decisions,
                formalgen=proof, bridge=key(bridge.encode()))
