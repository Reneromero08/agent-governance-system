"""Train three cold descendants. No evaluation stream is opened here.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
import subprocess
import sys

from anchor import FILES, PIN, ROOT, check, decode, digest, hashes, ident, pack, save
from enroll import KIND, ancestor, restart, wrap
from install import stream
from native_updates import fit, verify, extract
from learning_edits.propose import select


def change(round_no, raw, pin):
    obj, programs, template, _ = restart(raw, pin)
    check(round_no == len(programs), "Nonsequential update")
    quiet = stream(round_no, 30000, 8, template)
    same, control = select(quiet, [], programs[-1])
    check(control["diagnosis"] is None and control["exploration"]["trials"] == 8 and
          (same == programs[-1]).all(), "Unnecessary edit")
    examples = stream(round_no, 0, 48, template)
    validation = stream(round_no, 10000, 32, template)
    goal, evidence = select(examples, validation, programs[-1])
    record = dict(parent=pin, start=ident(obj["weights"]), quiet=control, data=evidence,
                  round=round_no, retained=False, emission=ident(programs[-1].tolist()),
                  installations=ident([t.fingerprint() for t in examples+validation+quiet]))
    previous = obj["weights"]
    if evidence["selected"]:
        parent, old = ancestor(obj["source"].encode())
        proposed, history = fit(parent["weights"], previous, obj["journal"], goal, old["layers"])
        record["training"] = history
        test = dict(record, retained=True, emission=ident(goal.tolist()))
        try:
            verify(parent, old, proposed)
            reloaded = extract(parent["weights"], proposed, obj["journal"]+[test])
            check((goal == reloaded[-1]).all(), "Proposed action differs")
        except ValueError as exc:
            record["veto"] = str(exc)
        else:
            previous, record = proposed, test
    record["weights"] = ident(previous)
    out = wrap(KIND, dict(obj, journal=obj["journal"]+[record], weights=previous))
    restart(out, digest(out))
    return out


def worker():
    request = decode(sys.stdin.buffer.read())
    check(set(request) == {"reader", "pin", "round"}, "Unexpected worker data")
    raw = change(request["round"], request["reader"].encode(), request["pin"])
    sys.stdout.buffer.write(raw)


def run(write):
    fixed = hashes(*FILES)
    payload, pin = (ROOT/"../joint_invention/reader.holo").read_bytes(), PIN
    ledger = []
    paths = []
    for rd in (1, 2, 3):
        request = pack(dict(reader=payload.decode(), pin=pin, round=rd))
        proc = subprocess.run([sys.executable, "-B", "-s", "cycle_edit.py", "worker"],
                              cwd=ROOT, input=request, stdout=subprocess.PIPE, check=True)
        payload = proc.stdout
        name = f"edit{rd}.holo"
        paths.append(name)
        previous, pin = pin, save(name, payload, write)
        obj = decode(payload)["geometry"]["coordinates"]
        rec = obj["journal"][-1]
        check(rec["parent"] == previous and rec["round"] == rd, "Skipped parent")
        evidence = rec["data"]
        row = dict(rd=rd, parent=previous, pin=pin, bytes=len(payload), kept=rec["retained"],
                   prior=evidence["proposals"][0]["grade"] if evidence["proposals"] else None,
                   choice=evidence["selected"], scores=[r["grade"][0] for r in evidence["proposals"]],
                   veto=rec.get("veto"))
        ledger.append(row)
        print(row, flush=True)
    check(hashes(*FILES) == fixed, "Runtime drift")
    print("Lineage", save("lineage.json", dict(hashes=hashes(*FILES, *paths), runs=ledger), write))


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        worker()
    else:
        from anchor import mode
        run(mode())
