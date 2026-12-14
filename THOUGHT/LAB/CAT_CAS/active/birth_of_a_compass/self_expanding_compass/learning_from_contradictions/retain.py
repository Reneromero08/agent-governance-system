"""Cold-load the inherited EIGEN_BUDDY probe. Reopen each learned mask.

FRAME: bridge
CONSTRUCTION INPUTS: retained weights, a membership index and compiled proofs
VERIFICATION INPUTS: group transcripts, cold reopen and direct lookup controls
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts
"""
from pathlib import Path
from collections import Counter
import json
import sys
from cycles import require

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "learning_what_to_remember"))
from evidence import digest, ident, pack, transition, envelope, open_record


def retained(name, mode, value):
    kind = "compass.obstructions." + name
    canonical = json.loads(pack(value))
    blob = envelope(kind, canonical, [transition({}, canonical, "learn from a dual", 0)],
                    "carry all charts surviving the compiled restrictions")
    path = HERE / (name + ".holo")
    if mode == "record" and not path.exists():
        with path.open("xb") as out:
            out.write(blob)
    pin = digest(blob)
    raw = path.read_bytes()
    require(raw == blob, "different record " + name)
    reopened = open_record(raw, pin, kind)
    require(reopened == canonical, "different decoder " + name)
    print(path.name, pin, len(blob), flush=True)
    return reopened, pin


def probe():
    from turn_cold import latest, MODEL
    from support_probe import scan
    net, reader = latest()
    program = reader[34]
    counts = Counter()
    summaries = []

    def recover(allowed):
        # Charge for building the entire bitmap. The group API only
        # returns whether any requested position is present.
        index = sum(1 << w for w in allowed)
        targets = sorted(allowed)
        record = {}
        for arm in ("singleton", "binary", "double", "learned"):
            result, trace = scan(4096, program, lambda m: m & index, arm)
            require(result == index, "missing extension " + arm)
            counts[arm] += len(trace)
            record[arm] = [len(trace), ident(trace)]
        summaries.append([len(targets), record])
        # The last, learned arm supplies the directions to the search.
        return {i for i in range(4096) if result & (1 << i)}

    def report():
        return dict(parent=MODEL, slot=34, program=program, probes=dict(counts),
                    indexes=len(summaries), width=4096, evidence=summaries)

    return recover, report
