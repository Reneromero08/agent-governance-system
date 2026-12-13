"""Preserve completed direct integrations on disk and require a separate fresh reverse replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B direct208.py --gp "$PARI_GP" --workers 3 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import fcntl
import json
import os
import shutil
import subprocess
from threading import Lock
from unittest.mock import patch

from band208 import check, options, path, pins, require
from digitbase import HERE
import gas_reference196 as gas
from reference208 import main

JOURNAL = HERE/"t208_integrals.jsonl"


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def digest(data):
    return sha256(encode(data)).hexdigest()


def entry(key, form, result):
    require(result["index"] == form["index"] and len(result["searches"]) == len(result["ratios"]) == 2,
            "Wrong record or mesh count")
    payload = dict(run=key, form=digest(form), result=result)
    return encode(dict(payload, sha256=digest(payload)))+b"\n"


def read(stream, key, catalogue):
    saved = {}
    for line in stream:
        data = json.loads(line)
        result = data["result"]
        i = result["index"]
        require(i in catalogue and i not in saved and line == entry(key, catalogue[i], result),
                "Checkpoint mismatch, duplicate or incomplete record")
        saved[i] = result
    return saved


def committed():
    # Refuse to launch integrations before the triple matches are committed.
    for name in ("waves.json", "matches.json"):
        check(name)
        blob = subprocess.check_output(["git", "show", "HEAD:./"+path(name)], cwd=HERE)
        require(blob == (HERE/path(name)).read_bytes(), "Uncommitted match input")


@contextmanager
def logged(args):
    committed()
    check("fourths.json")
    binary = Path(shutil.which(args.gp)).resolve(strict=True)
    sources = pins("direct208.py", "reference208.py", "reference198.py", "gas_reference196.py",
                   "GAS196.md", *gas.LINKS, "catalogue.json", "matches.json", "fourths.json")
    key = digest([sources, sha256(binary.read_bytes()).hexdigest()])
    forms = check("catalogue.json")["forms"]
    catalogue = {f["index"]: f for f in forms}
    require(len(catalogue) == len(forms) and not JOURNAL.is_symlink(), "Bad checkpoint path or index")
    lock = Lock()
    original = gas.integrate
    with JOURNAL.open("a+b" if args.write else "rb", buffering=0) as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        saved = read(stream, key, catalogue)
        if args.check:
            require(saved.keys() == catalogue.keys(), "Incomplete first pass")
        print("Journal", len(saved), "fresh reverse replay" if args.check else "resume first pass", flush=True)

        def integrate(gp, form):
            i = form["index"]
            if args.write and i in saved:
                return saved[i]
            result = original(gp, form)
            line = entry(key, form, result)
            with lock:
                if args.write:
                    require(i not in saved and stream.write(line) == len(line), "Checkpoint write")
                    os.fsync(stream.fileno())
                    saved[i] = result
                else:
                    require(line == entry(key, form, saved[i]), "Fresh integration disagrees")
            return result

        with patch.object(gas, "integrate", integrate):
            yield
        require(saved.keys() == catalogue.keys() and sources == pins(*sources), "Incomplete or stale run")


def run(args):
    require(1 <= args.workers <= 4, "Use one to four concurrent GP jobs")
    args.stage = "direct"
    with logged(args):
        main(args)


if __name__ == "__main__":
    run(options(__doc__))
