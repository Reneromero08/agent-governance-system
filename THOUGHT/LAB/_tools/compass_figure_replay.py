"""Re-render two pinned panels in memory. Never import their research code or run a writer."""
from decimal import Decimal, localcontext
from textwrap import dedent

from _lib.compass_figures import AngleFigure, InstrumentFigure
from _lib.env_paths import lab_root
from _lib.experiments import decode, inputs


ROOT = lab_root() / "CAT_CAS/active/birth_of_a_compass/automorphic_instruments"
ANGLES = {
    "plot.py": "3673b7d275d04ede8db0ec8331e23c19882d13def78aaa6fa7cfb0d9f273b11f",
    "common_a.py": "04e50cba76993b98204e3d2be1af2b21d1334791d9f1ca1f5711f94a9af2814d",
    "forecast.json": "c2de587d6cdc842dece811a9545994f8a249452a6baa1639bcf8a0b1b490e237",
    "heard.json": "73312a7eb7b0e6483f714d0ec52185b017737385d3d38dc4d9bde66ae642be92",
    "grade.json": "41c75c931d0697ce5dea51ce744840e3bd03eb9e14bdeef68c4799186e94ecf7",
    "verified.json": "d6e12667d59a44016da0d25a493414ea6d53219046a8c14d65b43d94a26c705f",
    "ANGLES.png": "c4319108514e75f8745831d91e0b0e3aa691aedeb1206b2131d1b604bc8a2302",
}
BRIDGE = {
    "plot290.py": "72d8388e58c2b939513f54e83bf1e74c4695661455297e36cf092104ebc641a1",
    "plot284.py": "5a6b7c6906676a87aad5a4c92944ea45e61c3fb1fda5b8f2a344576fba031ada",
    "transfer290.json": "bac64e4305da07c247ef7677109b4024597ea0c050a3403178ad37277e4cca19",
    "audit290.json": "d3083dc975b851ed20dc60a5674b2d7167b28f1067c3730d9063991004928b42",
    "BRIDGE290.png": "90715d0cd3c6d9a31da61285d2aa55293582f6c640b03a43aaf568a5b0dd68b8",
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _draw(panel, scope):
    # Only the reviewed layout statements of the exact file pinned above.
    scope["__builtins__"] = dict(enumerate=enumerate, range=range, zip=zip, len=len, map=map,
                                 int=int, float=float, str=str, sum=sum)
    exec(compile(dedent(panel), "<pinned layout>", "exec"), scope)


def angles():
    root = ROOT / "anonymous_angles"
    raw = inputs(root, ANGLES)
    fig = AngleFigure()
    src = raw["plot.py"].decode()
    body = src[src.index("txt(52,41,"):src.index("out=BytesIO()")]
    # Only the displayed centers are needed for raster placement. This
    # cannot certify an interval or replace the original scientific reader.
    rows = [{int(k): Decimal(v.strip("[]").split()[0]) for k, v in row.items()}
            for row in decode(raw["heard.json"])["coeff"]]
    with localcontext() as ctx:
        ctx.prec = 80
        _draw(body.replace(".mid()", ""), dict(
            ft=decode(raw["forecast.json"])["sets"], grade=decode(raw["grade.json"]), rows=rows,
            ink="#102C41", slate="#456173", teal="#086A6F", purple="#6550B4", orange="#B34E23",
            white="#FFFFFF", need=_require, txt=fig.txt, rect_=fig.rect_, axis=fig.axis,
            dot=fig.dot, line=fig.line))
    _require(fig.png() == raw["ANGLES.png"], "ANGLES.png drift")
    _require(raw == inputs(root, ANGLES), "Angle inputs changed")
    return ANGLES["ANGLES.png"]


def bridge():
    root = ROOT / "one_digit"
    raw = inputs(root, BRIDGE)
    fig = InstrumentFigure()
    src = raw["plot290.py"].decode()
    body = src[src.index("    txt(44,38,"):src.index("    out = BytesIO()")]
    proof = decode(raw["audit290.json"])
    a, b, c = proof["local"]
    _require(a["new"] in c["old"] and b["new"] == c["new"], "bridge")
    _draw(body, dict(cases=[p["stats"] for p in decode(raw["transfer290.json"])["panels"]],
                     a=a, b=b, c=c, proof=proof, d=fig.pen, txt=fig.txt, line=fig.line,
                     bg="#faf9f3", ink="#112b40", gray="#475d6c", teal="#006c60", blue="#315c89", rust="#a44121"))
    _require(fig.png() == raw["BRIDGE290.png"], "BRIDGE290.png drift")
    _require(raw == inputs(root, BRIDGE), "Bridge inputs changed")
    return BRIDGE["BRIDGE290.png"]


if __name__ == "__main__":
    print("ANGLES.png", angles())
    print("BRIDGE290.png", bridge())
