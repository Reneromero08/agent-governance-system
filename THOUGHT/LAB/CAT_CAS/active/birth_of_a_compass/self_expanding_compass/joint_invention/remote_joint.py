"""Cold deployment accepts only public contexts, committed readers and measured integers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
import sys
from base_joint import check, decode, ident, pack
from origin import restrict_reads
if __name__ == "__main__":
    restrict_reads({"draft.py", "rewrite.py", "present.py", "judge.py", "test_wave.py"})
from seal_joint import ANSWER, open_record, reopen, wrap


def receive(fields):
    obj = decode(sys.stdin.buffer.readline())
    check(type(obj) is dict and set(obj) == set(fields.split()), "Unexpected inputs")
    return obj


def send(obj):
    sys.stdout.buffer.write(pack(obj)+b"\n")
    sys.stdout.buffer.flush()


def buy(slot, table):
    send(dict(purchase=[slot, table]))
    v = receive("observation")["observation"]
    check(type(v) is int and abs(v) <= 256, "Wrong result type")
    return v


def main():
    env = receive("reader pin")
    agent = reopen(env["reader"].encode(), env["pin"])
    send(dict(tables=ident(agent.probes)))
    task = sys.argv[1]
    if task == "lock":
        trials = receive("pairs")["pairs"]
        discoveries = []
        for o in trials:
            check(set(o) == {"family", "cues"}, "Unexpected calibration information")
            rec = agent.calibrate(o["family"], o["cues"], buy)
            discoveries.append(dict(rec, family=o["family"]))
            send(dict(next=len(discoveries)))
        raw = wrap(ANSWER, dict(reader=env["pin"], discoveries=discoveries))
        send(dict(packet=raw.decode()))
    else:
        check(task == "resume", "Bad command")
        inputs = receive("packet pin future")
        raw = inputs["packet"].encode()
        result = open_record(raw, inputs["pin"], ANSWER)
        check(wrap(ANSWER, result) == raw and result["reader"] == env["pin"], "Foreign discoveries")
        answers = []
        for r, cues in zip(result["discoveries"], inputs["future"], strict=True):
            answers.append(None if r["rule"] is None else agent.follow(r, cues, buy))
            send(dict(next=len(answers)))
        send(dict(answers=answers))


if __name__ == "__main__":
    main()
