"""Run only the cold policy and its authorized observation protocol in a separate interpreter.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries
"""
import sys
from lineage import check, decode, ident, pack
from origin import restrict_reads
if __name__ == "__main__":
    restrict_reads({"market.py", "acquire.py", "transfer_policy.py", "score_policy.py",
                    "learn.py", "reflect.py", "compare.py", "judgment.py", "panels.py"})
from agenda import Reader, read
from search_policy.checkpoint import reopen


def listen():
    msg = decode(sys.stdin.buffer.readline())
    check(type(msg) is dict, "Unexpected input")
    return msg


def send(msg):
    sys.stdout.buffer.write(pack(msg)+b"\n")
    sys.stdout.buffer.flush()


def buy(mask):
    send({"buy": mask})
    v = listen()
    check(set(v) == {"ticket"} and len(v["ticket"]) == 3, "Side channel in receipt")
    return tuple(v["ticket"])


def instrument(msg, pattern, code, policy):
    check(set(msg) == {"tags", "budget"} and type(msg["tags"]) is list and
          1 <= len(msg["tags"]) <= 16 and all(type(x) is int and 0 <= x < 8 for x in msg["tags"])
          and type(msg["budget"]) is int and msg["budget"] >= 5, "Unauthorized survey fields")
    s = Reader(msg["tags"], msg["budget"], buy)
    return read(s, pattern, code, policy)


def run():
    msg = listen()
    check(set(msg) == {"packet", "pin"}, "Side channel at startup")
    pattern, code, policy = reopen(msg["packet"].encode(), msg["pin"])
    send(dict(loaded=ident([pattern, code, policy])))
    while True:
        observation = listen()
        if observation == {"stop": True}:
            return
        send(dict(result=instrument(observation, pattern, code, policy)))


if __name__ == "__main__":
    run()
