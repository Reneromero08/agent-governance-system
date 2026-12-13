"""Verify the frozen programs and both replacement samples from a clean process.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, repeat discovery after outside transfer at fixed resources
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh synthetic decks and affine devices with frozen native programs
"""
import subprocess
import sys
from pathlib import Path
from hashlib import sha256

ROOT = Path(__file__).resolve().parent
SEALS = {
    "fresh.holo":"97986205d867ea7ae453b6f8e8be095eecf02a1019f422426a235a7f31f83496",
    "answers.holo":"ad8379d76cc739ea0d4c6b4f194e8ed130fae877a76902e332ede5767b875a78",
    "deployments.json":"db0c72b02afe58da583bda25f48ffe873b0bd7c7b037d3038b98e94c04e87dc5",
    "scores.json":"fccc9919cd0df329fe9f562b2d34595cad3bc62c4c54e5f14a30412fd6250503",
}


def run():
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    pins = []
    for stage,(file,pin) in zip(("freeze","answer","cold","audit"),SEALS.items(),strict=True):
        if sha256((ROOT/file).read_bytes()).hexdigest()!=pin:
            raise ValueError("Wrong pin for "+file)
        subprocess.run([sys.executable,"-B","-s","-u","repeat.py",stage,"check",*pins],
                       cwd=ROOT,check=True)
        pins.append(pin)


if __name__=="__main__":
    run()
