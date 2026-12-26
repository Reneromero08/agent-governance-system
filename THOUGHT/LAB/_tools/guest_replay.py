"""Verify pinned observer sources and raw boot captures without launching a guest."""
from pathlib import PurePosixPath

from _lib.env_paths import lab_root
from _lib.experiments import decode, inputs
from _lib.experiments.guest import replay

INDEX = "_tools/guest_sources.json"
PIN = "46e576bb20c030ae0087f4f6f9f57bfa4d87152204fcf1dabd95836d9172cde8"
LAUNCH = "CAT_CAS/active/c_wall_2_multitape/catalytic_2026/geometry_causal/run.py"
LAUNCH_PIN = "d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
OBSERVER = "CAT_CAS/active/riemann_holtz_2612/observer_qemu"
ALIASES = {"../observer_qemu/entry.S": OBSERVER + "/entry.S",
           "../observer_qemu/guest.ld": OBSERVER + "/guest.ld",
           "../../c_wall_2_multitape/catalytic_2026/geometry_causal/run.py": LAUNCH}


def registry():
    return decode(inputs(lab_root(), {INDEX: PIN})[INDEX])


def _source(driver, key):
    if key in ALIASES:
        return ALIASES[key]
    path = PurePosixPath(key)
    if path.is_absolute() or ".." in path.parts or str(path) != key:
        raise ValueError("Unreviewed guest source")
    return key if key.startswith(("CAT_CAS/", "_research/")) else str(driver.parent / key)


def links(indexed):
    if indexed.get(INDEX) != PIN:
        raise ValueError("Unindexed guest registry")
    for driver, meta in registry().items():
        raw = str(PurePosixPath(driver).with_name(meta["capture"]))
        for path, pin, role in [(LAUNCH, LAUNCH_PIN, "launcher"), (raw, meta["sha256"], "capture")]:
            match = indexed.get(driver) == meta["driver"] and indexed.get(path) == pin
            yield dict(path=driver, target=path, line=0, kind=("pinned " if match else "drift ") + role)


def verify():
    root = lab_root()
    rows = registry()
    pins = {LAUNCH: LAUNCH_PIN}
    count = 0
    for name, meta in rows.items():
        driver = PurePosixPath(name)
        raw = str(driver.with_name(meta["capture"]))
        data = decode(inputs(root, {raw: meta["sha256"]})[raw])
        for key, pin in data["sources"].items():
            source = _source(driver, key)
            if pins.setdefault(source, pin) != pin:
                raise ValueError("Conflicting source pins")
        if pins.get(name) != meta["driver"]:
            raise ValueError("Unbound guest driver")
        first = meta["first"]
        count += replay(data, range(first, first + 6), layout=meta["layout"])
    inputs(root, pins)
    return len(rows), len(pins), count


if __name__ == "__main__":
    print("Offline guest checks | drivers, sources and serial logs", verify())
