"""Freeze blind continuations and the matched rerouting control before commissioning.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
import subprocess
import sys

from shared import HOME, archive, check, decode, hashes, mode, pack, read, retain
from diagnostic import policies
from deploy import continuation
from editor import conjugate, transform
from frames import independent
from ledger import ident
from trial import certificate
from trigger import draw

FORECAST = "305627e826b5035b5e06d48e33749baa11c95724169ca865fa1f324dc3945985"
ARMS = ("learned", "other", "sham")


def reroute(edited, obs, s, first, reader):
    trace = conjugate(edited["trace"], obs["lines"], s)
    frame = transform(obs, trace)
    drafts = first + draw(reader, frame, 3275000+s)
    stable = independent(obs, drafts)
    queue = list(stable)
    for w in drafts:
        if len(queue) >= 8:
            break
        if w not in queue:
            queue.append(w)
    return dict(edited, trace=trace, frame=ident(frame["response"]), reason="rerouted",
                combined=len(stable), queue=queue[:8], drafts=ident(drafts))


def blind(data):
    check(set(data) == {"streams", "matrices", "rows"}, "Private field in planning")
    reader, editor = policies()
    plans = []
    for obs, s, row in zip(data["matrices"], data["streams"], data["rows"], strict=True):
        first = draw(reader, obs, 3175000+s)
        check(ident(first) == row["first"], "Different first batch")
        skip, edit = (continuation(obs, first, reader, editor, s, flag) for flag in (False, True))
        call = row["decisions"]["probe"]
        plans.append(dict(learned=edit if call else skip, other=skip if call else edit,
                          sham=reroute(edit, obs, s, first, reader)))
    return plans


def validate(predictions, view, plans):
    check(ident(view) == predictions["view"], "Changed survey")
    twins = {}
    for case, obs, row, plan in zip(predictions["cases"], view["matrices"], predictions["rows"],
                                   plans, strict=True):
        check(set(plan) == set(ARMS), "Incomplete arms")
        call = row["decisions"]["probe"]
        edit = plan["learned" if call else "other"]
        check(list(map(len, plan["sham"]["trace"])) == list(map(len, edit["trace"])),
              "Unmatched edit control")
        for arm, log in plan.items():
            check(ident(transform(obs, log["trace"])["response"]) == log["frame"], "Wrong frame")
            check(log["initial"] == row["x"]["rank"] and log["generated"] == 32 and
                  len(log["queue"]) <= 8, "Budget drift")
            check(log["invoked"] == (arm == "sham" or (arm == "learned") == call), "Wrong choice")
        if case["kind"] in ("short", "twin"):
            twins.setdefault(case["seed"], []).append((row, plan))
    check(len(twins) == 48 and all(a == b for a, b in twins.values()), "Detectable twins")


def run(write):
    from panels import prepare, public
    archive()
    inputs = hashes("forecasts.json", "propose.py", "../deploy.py", "../editor.py")
    predictions = read("forecasts.json", FORECAST)
    schedule, _, initial = prepare()
    view = public(schedule, initial)
    check(schedule == predictions["cases"] and ident(view) == predictions["view"], "Different cases")
    p = subprocess.run([sys.executable, "-B", "-s", str(HOME/"propose.py"), "blind"],
                       input=pack(dict(view, rows=predictions["rows"])), cwd=HOME,
                       capture_output=True, timeout=300)
    check(p.returncode == 0, p.stderr.decode()[-1200:])
    plans = decode(p.stdout)
    validate(predictions, view, plans)
    proof = certificate()
    check(hashes(*inputs) == inputs, "Changed planner")
    print("Frozen proposals", retain("proposals.json", dict(hashes=inputs, plans=plans,
                                                           proof=proof), write), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["blind"]:
        sys.stdout.buffer.write(pack(blind(decode(sys.stdin.buffer.read()))))
    else:
        run(mode())
