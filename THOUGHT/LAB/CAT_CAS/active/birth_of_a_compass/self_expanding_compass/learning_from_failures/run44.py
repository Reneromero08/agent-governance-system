"""A separate fit, a weight-only deployment and a cold score.

FRAME: bridge
CONSTRUCTION INPUTS: purchased arm, site and bill from failed prefixes and inherited instructions
VERIFICATION INPUTS: sealed suffixes, opposite arms, exact solver results and rollback
CARRIER: catalytic_tape
REPRO: python -B run44.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a reusable observation rule from the 17 blind bags
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, preexisting compiler and a bounded language
"""
import json
import subprocess
import sys

from evidence44 import HERE, PINS, require, training, pin, OLD
sys.path.insert(1, str(HERE.parent))
from geometry import envelope, move, transition, open_record, pack, digest

STEPS = ("train", "deploy", "grade")
SCHEMA = "compass.failures."


def seal(name, data, mode):
    obj = json.loads(pack(data))
    kind = SCHEMA+name
    raw = envelope(kind, obj, [transition({}, obj, "learn from paid observations", 0)],
                   "carry a policy without exposing the answer")
    blob, proof = move(raw)
    require(raw == blob and proof["restored"] and proof["pre_hash"] == proof["post_hash"],
            "failed transfer")
    path = HERE/(name+".holo")
    lock = HERE/(name+".sha256")
    sha = digest(blob)
    require(open_record(blob, sha, kind) == obj, "failed roundtrip")
    if mode == "record":
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(blob)
        require(path.read_bytes() == blob, "existing evidence differs")
        if not lock.exists():
            with lock.open("x") as stream:
                stream.write(sha+"\n")
    require(path.read_bytes() == blob and lock.read_text().strip() == sha, "replay "+name)
    print(name, sha, len(raw), "restored", flush=True)
    return sha


def fetch(name):
    raw, proof = move((HERE/(name+".holo")).read_bytes())
    sha = (HERE/(name+".sha256")).read_text().strip()
    require(proof["restored"], "bad loan")
    return open_record(raw, sha, SCHEMA+name), sha


def inputs():
    return {f:pin(HERE/f) for f in ("induct44.py","evidence44.py","inherit44.py","trial44.py",
                                    "run44.py","protocol.md")}


def stage(step, mode):
    if step == "train":
        from inherit44 import parent, write
        source = parent()
        trails, bill = training(source[-1])
        # The isolated interpreter receives strings of paid triples and four old bytes.
        result = subprocess.run([sys.executable, "-I", "-B", str(HERE/"induct44.py")],
            input=json.dumps([trails,source[-1]]), text=True, stdout=subprocess.PIPE, check=True)
        log = json.loads(result.stdout)
        writer = write(log["code"], source)
        print("selected",log["code"],log["costs"],writer["ranks"],writer["changed"],flush=True)
        ref = seal("search44", dict(old=PINS, paid=bill, fit=log), mode)
        seal("reader44", dict(writer=writer, search=ref, inputs=inputs()), mode)
    elif step == "deploy":
        from inherit44 import cold, parent
        from trial44 import apply
        weights, ref = fetch("reader44")
        require(weights["inputs"] == inputs(), "changed reader")
        source = parent()
        program, gate = cold(weights["writer"], source)
        print("decoded",program,gate,flush=True)
        # No search record is opened by deployment.
        books = apply(source[-2], source[-1], program, gate)
        seal("answers44", dict(reader=ref, archive=books), mode)
    else:
        from grade44 import score
        from proof44 import proof
        books, ref = fetch("answers44")
        weights, base = fetch("reader44")
        search, log = fetch("search44")
        require(books["reader"] == base and weights["search"] == log and
                weights["inputs"] == inputs(), "chain")
        results = score(books["archive"])
        evidence = {f:pin(HERE/f) for f in ("grade44.py","proof44.py","Erasure.lean")}
        seal("results44", dict(answers=ref, evidence=evidence, results=results,
                               training=search["fit"]["costs"], proof=proof()), mode)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        for step in STEPS:
            subprocess.run([sys.executable,"-B",str(HERE/"run44.py"),step,"check"],check=True)
        print("Four packets replayed byte for byte")
    elif len(sys.argv) == 3 and sys.argv[1] in STEPS and sys.argv[2] in ("record","check"):
        stage(*sys.argv[1:])
    else:
        raise SystemExit("run44.py check, or <train|deploy|grade> <record|check>")
