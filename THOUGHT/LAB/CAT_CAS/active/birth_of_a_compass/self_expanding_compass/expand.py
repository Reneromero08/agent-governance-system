"""Run the entire verified learning cycle or operate one new panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
import argparse
import subprocess
import sys

from ledger import HERE, check, digest


def verify():
    for command in (("run.py", "check", "--retrain"), ("recall.py", "check"),
                    ("relearn.py", "check"), ("mixed.py", "check"), ("reframe.py", "check"),
                    ("-m", "unittest", "test_transfer")):
        print("Running", *command, flush=True)
        subprocess.run([sys.executable, "-B", *command], cwd=HERE, check=True)
    print("Verified the discovery, restart, re-training and both transfer tests.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("check")
    panel = sub.add_parser("live")
    panel.add_argument("--seed", type=int, default=602917)
    panel.add_argument("--lines", type=int, choices=(7, 8, 10), default=8)
    panel.add_argument("--public", type=int, choices=(1, 2, 3), default=1)
    panel.add_argument("--sealed", action="store_true")
    resume = sub.add_parser("resume")
    resume.add_argument("name")
    resume.add_argument("pin")
    for group in (panel, resume):
        group.add_argument("--save", help="new session name for a durable Lab record")
        group.add_argument("--steps", type=int, choices=(1, 2, 3), default=3,
                           help="maximum additional instruments")
    args = parser.parse_args()
    if args.mode == "check":
        verify()
    else:
        from live import interact
        interact(args)
