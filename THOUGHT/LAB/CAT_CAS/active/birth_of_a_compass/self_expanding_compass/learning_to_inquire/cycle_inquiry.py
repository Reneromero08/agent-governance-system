"""Start each update with only its parent packet, commitment and stream number.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
"""
import subprocess
import sys

from inquiry_base import FILES, FIRST, HOME, SOURCE, check, cli, decode, hashes, pack, save
from inquiry_update import update


def run(write):
    raw = (HOME/SOURCE).read_bytes()
    fixed = hashes(*FILES)
    pin, log, stored = FIRST, [], []
    for rd in range(1, 4):
        proc = subprocess.run([sys.executable, "-B", "-s", "cycle_inquiry.py", "step"], cwd=HOME,
                              input=pack([rd, raw.decode(), pin]), stdout=subprocess.PIPE, check=True)
        raw = proc.stdout
        name = f"reader{rd}.holo"
        stored.append(name)
        prior, pin = pin, save(name, raw, write)
        obj = decode(raw)["geometry"]["coordinates"]
        event = obj["events"][-1]
        data = event["data"]
        grade = data.get("validation", {})
        row = dict(rd=rd, pin=pin, parent=prior, size=len(raw), kept=event["kept"],
                   changes=sum(event.get("training", {}).get("changes", {}).values()),
                   tested=len(data["candidates"]), veto=event.get("veto"),
                   validation=[grade[k]["solved"] for k in ("before", "after") if k in grade])
        check(prior == event["parent"] and rd == event["rd"], "Missing reader")
        print(row, flush=True)
        log.append(row)
    check(fixed == hashes(*FILES), "Changed rules")
    print("Lineage", save("lineage.json", dict(hashes=hashes(*FILES, *stored), rounds=log), write))


if __name__ == "__main__":
    if sys.argv[1:] == ["step"]:
        rd, text, pin = decode(sys.stdin.buffer.read())
        sys.stdout.buffer.write(update(rd, text.encode(), pin))
    else:
        run(*cli(0))
