"""Audit the filed rows and every certificate against source bytes without rerunning a search."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import struct

from .. import trial, evidence as ev, grader, storage as st
from ..evidence import check, wire, digest


def expected_reply(bits, originals, jobs, labels):
    selected, needed = [], set()
    for i, job in enumerate(jobs):
        if int(bits, 16) & (1 << i):
            selected.append(labels[i])
            needed.update(job)
        else:
            selected.append(None)
    encoded = wire(selected)
    chunks = [struct.pack(">I", len(encoded)), encoded]
    for key in sorted(needed):
        data = originals[key]
        chunks.extend((struct.pack(">HI", len(key.encode()), len(data)), key.encode(), data))
    n = sum(map(len, chunks))
    state = sha256(n.to_bytes(4, "big"))
    for chunk in chunks:
        state.update(chunk)
    return n+4, state.hexdigest()


def review(data, challenge):
    verified = answered = total = 0
    for domain, row in data["cases"].items():
        records, edges, audit = {"reopen": ev.reopen, "handoffs": ev.handoffs}[domain]()
        check(row["source"] == audit, "source bill")
        training = dict(data={k: base64.b64encode(b).decode() for k, b in records.items()}, edges=edges)
        check(digest(wire(training)) == row["training_sha256"], "training drift")
        jobs, pool = ev.draw(domain, edges, challenge["nonce"])
        check(wire(jobs) == wire(row["jobs"]) and pool == row["population"], "question drift")
        expected = grader.labels(domain, records, jobs)
        check(digest(wire(expected)) == row["truth"], "truth drift")
        ids = {k: digest(v) for k, v in records.items()}
        for policy in row["policies"].values():
            for (_, lost), (bits, length, reply, inventory, n) in zip(
                    grader.mask_list(), policy["packets"], strict=True):
                live = grader.reachable(policy["layout"], lost)
                check(n == len(live) and inventory == digest(wire({k: ids[k] for k in live})), "inventory")
                check((length, reply) == expected_reply(bits, records, jobs, expected), "reply drift")
                verified += 1
                total += len(jobs)
                answered += int(bits, 16).bit_count()
        a, b = (row["policies"][p] for p in ("depth", "grouped"))
        print(domain, "matching streams", sum(i == j for i, j in zip(a["streams"], b["streams"])),
              "of eight. Changed record placements",
              sum(js != b["layout"]["placements"][k] for k, js in a["layout"]["placements"].items()))
    print("Checked", verified, "batches,", answered, "evidence-backed replies,", total-answered, "abstentions")


def mounts(base, data, challenge):
    from _tools import holo_history as h
    with h.reader(h.holo_native.registry()["readers"]) as native:
        for domain, row in data["cases"].items():
            for arm in st.ARMS:
                for j, root in enumerate(challenge["roots"][domain][arm]):
                    payload = st.read(native, base/domain/arm/f"{j}.holo", root)
                    check(digest(payload) == row["policies"][arm]["streams"][j], "native stream drift")
    print("Matched all 160 original HFS5 mounts to the challenge")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path, help="Empty managed fixture directory to rebuild native files")
    parser.add_argument("--original", type=Path, help="Optional original resident set before Scratch release")
    args = parser.parse_args()
    # The sealed runner wrote the rows directly. Publication moves the same
    # bytes under the experiment and installs the Lab's four-field reference.
    registration = json.loads(trial.RESULT.read_bytes())
    target = trial.DIR/"pairs.json"
    check(registration["evidence"] == str(target.relative_to(ev.ROOT)) and
          digest(target.read_bytes()) == registration["sha256"], "registration")
    trial.RESULT = target
    data = trial.verify()
    draw = trial.read(trial.DIR/"challenge.json")
    review(data, draw)
    if args.original:
        mounts(args.original, data, draw)
    if args.replay:
        trial.experiment(args.replay, data)


if __name__ == "__main__":
    main()
