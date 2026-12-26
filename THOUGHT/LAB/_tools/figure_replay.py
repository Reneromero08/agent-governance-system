"""Check the shared drawing code against Hidden Euler's archived MODES.png in memory."""
from hashlib import sha256
import re

from _lib.env_paths import lab_root
from _lib.experiments import decode, inputs
from _lib.figures import COLORS, INK, MUTED, Figure
from _lib.verification import require_checks

ROOT = lab_root() / "CAT_CAS/active/birth_of_a_compass/automorphic_instruments/hidden_euler"
PINS = {
    "plot.py": "3e56674628314b5a842f758d27277eb63e6fcf249c3e62cff1644054b5cf17a2",
    "MODES.png": "0e394e7e8544cdf8e85adff2f18a81969dbee526af4f48a3f7756f80b928be3d",
    "basis.json": "1861576bac1e9fc3b7836d096f6443ea3351a7e0685ce6f2e04363d580bc2012",
    "extension.json": "75330ae7854535d8b0b5739c37c13b49bee20669de8b3f9694238d586a37d8e9",
    "product_checks.json": "9056e94917073288715cb30cbaef8092aed3cb906fce08035d7f23bf066611dc",
    "replay.sh": "c50c03980bbb05071797572207b4bcb14132a6ac1b728e772e1820e6badc149e",
    "picture.sha256": "761fc0eb4f5970fe0828aa53f99416edc977f78d0f407743f86f49302d18a228",
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def replay():
    require_checks()
    data = inputs(ROOT, PINS)
    # Replay the original label compatibility check without launching the experiment.
    src = data["plot.py"].decode("ascii")
    original = re.sub(r"\\u([a-f0-9]{4})", lambda m: chr(int(m[1], 16)), src)
    need("".join(c if c.isascii() else "\\u%04x" % ord(c) for c in original) == src, "label escape")
    wrapper = data["replay.sh"]
    before = wrapper.split(b"# BEGIN ASCII label compatibility\n", 1)[0]
    after = wrapper.rsplit(b"# END ASCII label compatibility\n", 1)[1]
    old = before + b'for manifest in *.sha256; do sha256sum -c --quiet "$manifest"; done\n' + after
    historical = {"plot.py": original.encode(), "replay.sh": old, "MODES.png": data["MODES.png"]}
    for line in data["picture.sha256"].decode().splitlines():
        sha, name = line.split()
        need(sha256(historical[name]).hexdigest() == sha, name)

    # Only this reviewed, hash-pinned panel body. No imports or writer branches.
    # It asks for the positions of 5, 7 and 11 in the increasing prime list.
    body = src[src.index("colors.append("):src.index("out=BytesIO()")]
    fig = Figure()
    scope = dict(txt=fig.txt, rect=fig.rect, dot=fig.dot, colors=list(COLORS),
                 ink=INK, muted=MUTED, P=(2, 3, 5, 7, 11), need=need,
                 load=lambda name: decode(data[name + ".json"]))
    exec(compile(body, "hidden_euler/plot.py:panels", "exec"), scope)
    need(fig.png() == data["MODES.png"], "MODES.png drift")
    need(data == inputs(ROOT, PINS), "Figure inputs changed")
    return PINS["MODES.png"]


if __name__ == "__main__":
    print("Hidden Euler MODES.png byte match", replay())
