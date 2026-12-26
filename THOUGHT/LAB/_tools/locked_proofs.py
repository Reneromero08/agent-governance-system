"""Reference application of the shared lock verifier to the unchanged Climb proof."""
from _lib.env_paths import lab_root
from _lib.experiments import inputs
from _lib.verification import locked

COMPASS = lab_root() / "CAT_CAS/active/birth_of_a_compass"
CLIMB = dict(source="Climb.lean", digest="83143db71bbb72d925e5590fa9387ec2e882e1295d5bfc1357f17661b048128b",
             lock="c0fabc5536d0a3068a9bdd5d7305f07714333636dc7b29a4deac5ef217ca2e45",
             slots=2, names=["Climb.pull", "Climb.base"], edits=[("h x + k", "h x + k + 1", 1)])


def verify():
    root = COMPASS / "knowability_reports"
    inputs(root, {"climb_proof.py": "984826a9115ab5888c638eb6cae55fcd116758369485879060a6db5c6ef52da7"})
    return locked.verify(root, **CLIMB)


if __name__ == "__main__":
    result = verify()
    print("Climb |", *result["names"], "| mutation rejected |", result["sha256"])
