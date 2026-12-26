"""Read-only byte parity for original one_digit drivers and ten stored JSON files."""
from collections import Counter
import json

from _lib.env_paths import lab_root
from _lib.experiments.compass import Files, encoded, need

ROOT = lab_root() / "CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit"
PINS = {
    "peel227.py": "424eb91417dbf997dd79e353c29f7462307c73186824bc41e922361e0b3be2ca",
    "bound235.py": "ce9c9b814e263f63c4891a8cf28cc98490ecbcace489da01ec217ebb83a4032b",
    "grade254.py": "ff7ee4fe269dcf5822ddb628f53e8da5371e73833b752ae40cd12936ea0a3ac8",
    "audit227.json": "059b6377ec0f7e0f53c5daae325ead37f056fa29b98bafe8fab3c605bead6131",
    "compare227.json": "3b624f4b9051e46a7ce021c2de7cb81de3fe32a937867df75350681f7266773d",
    "mellin227.json": "e465e9be4bd46ebdba505b7a9159c89abdbb5a13481db4b793175560dcf873bb",
    "neighbors227.json": "7ab32ac888b6661429fc7d76e00aacab4b5853bd80172d70af4ac2508a65dfb0",
    "peel227.json": "34a746427918cb2b3518d540e04cad1d7f5ba6cf72d11f0178dc25df0944bf0f",
    "references227.json": "0acdc634d00aa78f6a3eeb6e038691e1405f0303d6115ff765f19ca9aa2bfadd",
    "spectra227.json": "96eb70bdef86015bd8b79e2a38b6655f76665915e59d35469fc2cc7d1c36106c",
    "verify227.json": "d7dd7c549ada68adf00caf219ebb3b11f815b32eb3271314510019b178302c47",
    "ablation264.json": "d44d85247ca04e19c1ada9721c3891b751c4d9826e2b8bdaa6d168d5da93ae48",
    "bound235.json": "febbcebc610dc74a3353847079ead5682d76e33a968908f8cc0c40f77b4bcbf9",
}


def verification_bytes(data):
    """verify227 counted integer labels. Recover that ordering from the recorded events."""
    gate = {}
    for name, entry in data["gate"].items():
        counts = Counter(p for _, p in entry["fired"])
        need(all(type(k) is int for k in counts), "Expected integer labels")
        need(entry["counts"] == {str(k): v for k, v in counts.items()}, "Changed gate counts")
        gate[name] = dict(entry, counts=dict(counts))
    return (json.dumps(dict(data, gate=gate), sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def verify():
    files = Files(ROOT)
    files.verify(PINS)
    names = [p for p in PINS if p.endswith(".json")]
    for name in names:
        data = files.load(name)
        files.save(name, verification_bytes(data) if name == "verify227.json" else encoded(data))
    files.verify(PINS)
    return len(names)


if __name__ == "__main__":
    print(f"Compass | {verify()} exact JSON byte matches | three pinned drivers | no measurements rerun")
