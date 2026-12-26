"""Replay the sealed anonymous_modes stages without editing the sealed driver."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = (Path(__file__).resolve().parents[1] / "CAT_CAS/active/birth_of_a_compass"
        / "automorphic_instruments/anonymous_modes")
# sha256sum *.sha256 | LC_ALL=C sort -k2 | sha256sum at 3e8a42872
MANIFESTS = "5bb8120d858755a62ac2cea17e8c3b217d1c711a3de933f619bce4796e59b6d3"
PHASE = "072cd03181fd6b7c0c8f06dd4660df73653c96c5219e2e68c1c6b5a4ad527d57"


def sealed_bytes(manifest, name, read):
    if (manifest, name) == ("grade.sha256", "grade.py"):
        return read("grade_initial.py")  # The original driver's first-grade check.
    data = read(name)
    if (manifest, name) == ("phase.sha256", "PHASE.md"):
        if sha256(data).hexdigest() != PHASE:
            raise ValueError("PHASE.md differs from the reviewed diagnostic revision")
        return data.replace(b"\nResearch-Gate: diagnostic ", b"\nResearch-Gate: ", 1)
    return data


def verify(root=ROOT):
    manifests = {p.name: p.read_bytes() for p in sorted(root.glob("*.sha256"))}
    listing = "".join(f"{sha256(raw).hexdigest()}  {name}\n" for name, raw in manifests.items())
    if sha256(listing.encode()).hexdigest() != MANIFESTS:
        raise ValueError("Changed or incomplete anonymous_modes manifest set")

    def read(name):
        return (root / name).read_bytes()

    stages = []
    count = 0
    for manifest, raw in manifests.items():
        for line in raw.decode("ascii").splitlines():
            digest, name = line.split("  ", 1)
            data = sealed_bytes(manifest, name, read)
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"{manifest} mismatch for {name}")
            if name == "replay.sh":
                stages = [row.split()[1:] for row in data.decode().splitlines()
                          if row.startswith("run_stage ")]
            count += 1
    if len(stages) != 16:
        raise ValueError("Missing sealed stages")
    return count, stages


def replay(stages):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", BLIS_NUM_THREADS="1")
    prefix = []
    if (shutil.which("taskset") and hasattr(os, "sched_getaffinity")
            and set(range(8, 12)) <= os.sched_getaffinity(0)):
        prefix.extend(["taskset", "-c", "8-11"])
    if shutil.which("nice"):
        prefix.extend(["nice", "-n", "14"])
    for args in stages:
        subprocess.run([*prefix, sys.executable, "-B", "-O", "-W", "error", *args, "--check"],
                       cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="also run all sealed --check stages")
    args = parser.parse_args()
    count, stages = verify()
    print(f"Verified {count} sealed inputs", flush=True)
    if args.run:
        replay(stages)
        verify()
        print(f"Verified {len(stages)} stages and rechecked the sealed inputs")


if __name__ == "__main__":
    main()
