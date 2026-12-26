"""Replace the example observations and measurement with your own before capture."""
from _lib.experiments import decode, inputs

SOURCES = {"readings.json": "0ac38b65377fe5b4cc30036d422cd011dee9be2efdfa89059d2d5e60d85ba9d7"}


def readings(root):
    values = decode(inputs(root, SOURCES)["readings.json"])
    if not isinstance(values, list) or not values or any(type(n) is not int for n in values):
        raise ValueError("Expected ordered integer observations")
    return values


def measure(root):
    values = readings(root)
    threshold = 3
    return {
        "sources": SOURCES,
        "parameters": {"threshold": threshold},
        "seed": None,
        "model_revision": None,
        "measurements": {"count": len(values), "above": sum(x > threshold for x in values)},
    }
