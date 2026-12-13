"""Make a blind forecast before generating either continuation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
import sys

from shared import HOME, ROOT, archive, check, decode, hashes, pack
from shared import mode, read, retain
from deploy import RANK_RULE
from diagnostic import features, load, policies, predict
from ledger import ident
from trigger import draw, load as rank_rule

TRAINED = "ddfa37380f06bc0feea9fafa4dea02885356f362994f55ce1714af34121d1dfb"
FILES = ("panels.py", "predict.py", "practice.json", "diagnosis.holo", "../independence.holo")


def forecast(data):
    check(set(data) == {"streams", "matrices"}, "Private field in forecast")
    fit = read("practice.json", TRAINED)
    trees = load((HOME/"diagnosis.holo").read_bytes(), fit["hashes"]["diagnosis.holo"])
    old = rank_rule((ROOT/"independence.holo").read_bytes(), RANK_RULE)
    reader, editor = policies()
    check([reader, editor] == fit["tables"], "Changed frozen policies")
    rows = []
    for obs, s in zip(data["matrices"], data["streams"], strict=True):
        first = draw(reader, obs, 3175000+s)
        x = features(obs, first)
        out = {key: predict(tree, x) for key, tree in trees.items()}
        calls = {key: p["call"] for key, p in out.items()}
        calls.update(alarm=x["gap"] > 0, old=old[x["rank"]], always=True, never=False)
        rows.append(dict(first=ident(first), x=x, forecasts=out, decisions=calls))
    return rows


def run(write):
    import subprocess
    from panels import prepare, public
    archive()
    inputs = hashes(*FILES)
    cases, _, episodes = prepare()
    view = public(cases, episodes)
    p = subprocess.run([sys.executable, "-B", "-s", str(HOME/"predict.py"), "blind"],
                       cwd=HOME, input=pack(view), capture_output=True, timeout=240)
    check(p.returncode == 0, p.stderr.decode()[-1100:])
    rows = decode(p.stdout)
    check(len(rows) == len(cases) and inputs == hashes(*FILES), "Incomplete forecasts")
    out = dict(hashes=inputs, cases=cases, view=ident(view), rows=rows)
    print("Frozen forecasts", retain("forecasts.json", out, write), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["blind"]:
        sys.stdout.buffer.write(pack(forecast(decode(sys.stdin.buffer.read()))))
    else:
        run(mode())
