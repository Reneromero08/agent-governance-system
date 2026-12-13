"""Execute an authenticated native packet in a fresh process without the discovery corpus.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
PIN = "f8610c356d75632e0ac86d79438f580601c75168c72222e227e3ec4853ce71b9"


def isolate(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
        if path.suffix in (".json", ".holo", ".npz", ".pt") or path.name in (
                "learn.py", "cohorts.py", "experiment.py", "evaluate.py", "transfer.py"):
            if path.resolve().is_relative_to(BASE.parents[2]):
                raise PermissionError("Offline training and test material disabled")


if __name__ == "__main__":
    sys.addaudithook(isolate)

from common import check, decode, ident, pack
from admit import reopen
from search import explore


def publish(raw):
    # The final uncompleted frontier depends on traversal order. Keep its
    # trace for the audit, but never deploy any part of a truncated family.
    if raw["complete"]:
        return raw
    return dict(raw, family=[], words=[], status="unknown",
                withheld=len(raw["family"]), partial_digest=ident(raw["family"]))


def infer(payload):
    check(set(payload) == {"packet", "surveys"}, "Side channel in inference")
    pattern = reopen(payload["packet"].encode("ascii"), PIN)
    answers = []
    for obs in payload["surveys"]:
        check(set(obs) == {"lines", "response"} and 4 <= obs["lines"] <= 12 and
              all(type(v) is int and 0 < v < 2**obs["lines"] for v in obs["response"]),
              "Bad public view")
        answers.append(publish(explore(obs["response"], pattern)))
    return dict(pattern=pattern, view=ident(payload["surveys"]), answers=answers)


if __name__ == "__main__":
    check(sys.argv[1:] == ["worker"], "Use the inference worker")
    # Exercise the isolation boundary on every cold start, before processing input.
    try:
        (BASE/"discovery.json").read_bytes()
    except PermissionError:
        pass
    else:
        raise RuntimeError("Unexpected access to training data")
    sys.stdout.buffer.write(pack(infer(decode(sys.stdin.buffer.read()))))
