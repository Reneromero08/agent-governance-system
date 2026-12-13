"""Replay each prime inversion and a controlled perturbation through the live FormalGen equations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from pathlib import Path
from statistics import median

from band200 import check, require
from digitbase import HERE
from verify188 import KERNEL
import formalgen as fg

IDS = ("maass_difference", "maass_inversion")
FILES = tuple(HERE/(k+".mechanism.json") for k in IDS)
PROOFS = ["maass_difference:Contrast.difference", "maass_inversion:Contrast.solve"]
STEP = Q(1, 10**6)


def inputs(pick, case):
    values = {r["step"]: r["directions"]["w"] for r in pick["records"]}
    src = {}
    for h in (25, 35, 40):
        src["w"+str(h)] = Q(case["fits"][str(h)]["inferred"])
        src["u"+str(h)] = Q(values[h][11])
        src["v"+str(h)] = Q(values[h][12])
    return src


def expected(src):
    def diff(k, h):
        return src[k+str(h)]-src[k+"25"]

    x, a, b = (diff(k, 35) for k in "wuv")
    y, c, d = (diff(k, 40) for k in "wuv")
    mid = dict(dx=x, dy=y, a41=a, b43=b, c41=c, d43=d)
    # Independent elimination in the opposite order from the frozen determinant formula.
    single = y/c
    weight43 = (x-a*single)/(b-a*d/c)
    weight41 = single-d*weight43/c
    return mid, dict(single41=single, joint41=weight41, joint43=weight43)


def wire(data):
    return {k: str(v) for k, v in data.items()}


def pipeline(mechanisms):
    require(Path(fg.__file__).resolve().parent == HERE.parents[4]/"FORMALGEN/formalgen",
            "Use the local Lab implementation")
    require(tuple(m.mechanism_id for m in mechanisms) == IDS, "Unexpected pair")
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        require(m.source_ref == "THOUGHT/LAB/"+str((HERE/"Contrast.lean").relative_to(HERE.parents[4])),
                "Wrong proof source")
        rec = pipe.register_mechanism(m)
        c = rec.lean_certification
        require(rec.accepted and c["status"] == c["point_status"] == KERNEL and
                c["scope"] == "equation_witness" and c["evaluated_laws"] == [m.mechanism_id]
                and not (c["opaque_laws"] or c["unresolved_conditions"]), c)
    return pipe


def validate(result, src, mid, dst):
    require(result["certified"] and result["scope"] == "equation_witness"
            and result["equation_witness_verified"] and result["evaluated_laws"] == list(IDS)
            and result["lean"]["status"] == result["point"]["status"] == KERNEL
            and not (result["opaque_laws"] or result["unresolved_conditions"] or result["receipt_errors"]
                     or result.get("model_conflicts") or result["opaque_steps"]),
            (result.get("reason"), result.get("point")))
    chain = result["chain_proof"]
    require(not chain["interface_steps"] and chain["reused_proof_ids"] == PROOFS
            and chain["exact_states"] == list(map(wire, (src, mid, mid, dst)))
            and chain["exact_transfers"] == [{"d:"+k: str(v) for k, v in mid.items()}]
            and result["computed_output"] == wire(dst), "Different inputs, transfer or output")
    return dict(output=result["computed_output"], point_sha256=result["point"]["certificate_sha256"],
                bound_sha256=result["bound_certificate_sha256"],
                receipt_hash=result["canonical_receipt"]["receipt_hash"])


def exercise(pipe, src):
    mid, dst = expected(src)
    result = pipe.certify_chain(IDS, initial_state=wire(src))
    return validate(result, src, mid, dst)


def challenge(pipe, src):
    # Both a singular matrix with nonzero scalar slope and the opposite case must fail.
    for bad in (dict(src, u35=src["u25"], v35=src["v25"]), dict(src, u40=src["u25"])):
        result = pipe.certify_chain(IDS, initial_state=wire(bad))
        require(not result["certified"] and result.get("computed_output") is None
                and "division by zero" in str(result["reason"]), result["reason"])


def perturb(pipe, src, observed):
    altered = dict(src, w35=src["w35"]+STEP)
    shifted = exercise(pipe, altered)
    mid, _ = expected(src)
    a, b, c, d = (mid[k] for k in ("a41", "b43", "c41", "d43"))
    det = a*d-b*c
    delta = {k: Q(v)-Q(observed["output"][k]) for k, v in shifted["output"].items()}
    require(delta == dict(single41=0, joint41=d*STEP/det, joint43=-c*STEP/det), "Shift identity")
    return shifted, abs(delta["joint43"])


def panel():
    picks = check("choices.json")["rows"]
    details = check("predictions.json")["details"]
    for i, (p, d) in enumerate(zip(picks, details, strict=True)):
        retry = not p["valid"]
        if retry:
            require(i == 7 and p["retry"]["valid"] and p["retry"]["admissible"], "Unexpected retry")
            p, d = p["retry"], d["retry"]
        src = inputs(p, d)
        yield i, retry, src, [d["extra"]["single"], *d["extra"]["both"]]


def bridge(mechanisms):
    pipe = pipeline(mechanisms)
    rows = []
    changes = []
    for i, retry, src, forecasts in panel():
        if i == 0:
            mid, dst = expected(src)
            for m, x, y in zip(mechanisms, (src, mid), (mid, dst), strict=True):
                obj = m.object_map()
                require(dict(obj[m.entry_object].witness) == x and dict(obj[m.exit_object].witness) == y,
                        "Default example not the first packet")
            challenge(pipe, src)
        actual = exercise(pipe, src)
        require([float(Q(actual["output"][key])) for key in ("single41", "joint41", "joint43")]
                == forecasts, "Forecast mismatch")
        moved, shift = perturb(pipe, src, actual)
        changes.append(shift)
        rows.append(dict(packet=i, retry=retry, original=actual, shifted=moved, abs_change43=str(shift)))
        if len(rows) % 5 == 0:
            print("Checked", len(rows), "paired inputs", flush=True)
    require(len({w["bound_sha256"] for v in rows for w in (v["original"], v["shifted"])})
            == 2*len(rows), "Repeated bound witness")
    summary = dict(packets=len(rows), original=sum(not z["retry"] for z in rows),
                   over_tenth=sum(z > Q(1, 10) for z in changes),
                   minimum=float(min(changes)), median=float(median(changes)), maximum=float(max(changes)))
    print(summary, flush=True)
    return dict(summary=summary, rows=rows, increment=str(STEP), proofs=PROOFS,
                scope="Exact inversion of recorded inputs and hypothetical changes to the .035 fit only.")
