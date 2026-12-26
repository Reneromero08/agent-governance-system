"""Compare Compass evidence against immutable memory, report and cut-family examples."""
from _lib.env_paths import lab_root
from _lib.evidence.compass import Memory, open_record
from _lib.experiments import inputs

ROOT = lab_root() / "CAT_CAS/active/birth_of_a_compass"
MEMORY = ROOT / "self_expanding_compass/learning_what_to_remember"
PINS = {
    "meaning23.holo": "08eb55efd53370a405546ee073b21949fe4424a38728fafde324ed64f664a892",
    "first26.holo": "f78f8116013ebc25f826df2569e1f6507fc4455e3df31cf5eca4b0556494268b",
    "first23.holo": "7a996252237a1050284005e8101ed413ae8832ff7bad3f9ff85ab931e00375b0",
    "first24.holo": "bdc97c0342a40a2b972931d01cc6637bce48c03b797a34fc5ebdda093893a577",
}
OTHERS = {
    "knowability_reports/panel.holo": ("compass.panel.v1", "5ed1b1c209b54c98e77c3515158230455b26de16c8f539e7134d5c23ee49627c"),
    "knowability_reports/meridian.holo": ("compass.meridian.v1", "90b565206fa9d199ed2041526ae87f02e58b2dca5dd71949d71f6ffd9c324efe"),
    "knowability_reports/afterword.holo": ("compass.afterword.v1", "f89869e4d6af3ad80e34110e28ed7811578c474f38055e208f3617688c21648a"),
    "knowability_reports/repair_team.holo": ("compass.repair_team.v1", "d011c91291d643af5e1d06833f40fb363d5b4cccc12c78211bb619a2b0cbe120"),
    "self_expanding_compass/carrying_the_cut/families.holo": (
        "compass.closed_cut_family.v1", "01a5df40310b266d0e5901d0306c04d24eaf52ab1ed46e63bbcf2530c54bcac2"),
}


def verify():
    memory = Memory(MEMORY)
    for name, pin in PINS.items():
        if memory.seal(name, memory.take(name, pin)) != pin:
            raise ValueError("Changed memory evidence")
    pins = {path: h for path, (_, h) in OTHERS.items()}
    for path, data in inputs(ROOT, pins).items():
        kind, pin = OTHERS[path]
        open_record(data, pin, kind)
    memory.verify(PINS)
    inputs(ROOT, pins)
    return len(PINS) + len(OTHERS)


if __name__ == "__main__":
    print(f"Compass | {verify()} byte-identical envelopes and restoration receipts | no experiment rerun")
