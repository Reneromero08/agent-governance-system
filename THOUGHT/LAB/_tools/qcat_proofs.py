"""Replay only pinned QCAT proofs. Print full reports without replacing old receipts."""
import json

from _lib.env_paths import lab_root
from _lib.experiments import decode, inputs
from _lib.verification import check_record, require_checks
from _lib.verification.proof import receipt

# Proof and original result bytes reviewed at ebc5ac62c (1-5) and efdc0870a (6).
# No experiment driver runs.
WAVES = (
    (
        "QCAT_HOLO/wave1/qcat_v1_unitary_catalysis_and_renyi_cone.lean",
        "94d8b0be06206a3b1aca8029afd5b31372ebc917d4a893622894438843a5261a",
        "QCAT_HOLO/wave1/qcat_v1_holographic_catalysis_results.json",
        "5874ebc1b712bce3087ef46987bcb629c0ed6a1d5060be10e39bfda8408ccd41",
    ),
    (
        "QCAT_HOLO/wave2/qcat_v2_multitile_happy_area_law_and_magic.lean",
        "2634d6b7d77ebc9350ca5eacbf4e22d9aa8729160208f068f6ce4949c5a8c58d",
        "QCAT_HOLO/wave2/qcat_v2_multitile_happy_results.json",
        "211b4fe333dc2ea99fa7a9c7637f1e7e1972cdee1bf31551c7d0bcf71fcc3ad5",
    ),
    (
        "QCAT_HOLO/wave3/qcat_v3_magic_doped_holo_and_curved_bulk.lean",
        "67a14f3feed49ff50288b9d5d5d1903a48edd18a6775bd323fd0aa83dbaa6590",
        "QCAT_HOLO/wave3/qcat_v3_magic_doped_holo_results.json",
        "dd3396ad2a1b88a16edd09d7105fb9bfe586ad4ce9190e1e7d9419dae7dcc0bd",
    ),
    (
        "QCAT_HOLO/wave4/qcat_v4_haar_holography_qcspace_obstruction_and_harmonics.lean",
        "88ef83a504ed1c1bc84222c3e69b5f576b36d7664ca8b40fcd5ffd6e8c528f58",
        "QCAT_HOLO/wave4/qcat_v4_haar_qcspace_harmonics_results.json",
        "12453fde60d6bb4297781fb0479d9f6bde1834da1a935e1c0c4defaa49639dfc",
    ),
    (
        "QCAT_HOLO/wave5/qcat_v5_hyperbolic_holo_stack_and_wormhole.lean",
        "cdba9f0972ae1d6067aefca855770907edd1486917ab5e5a9900f3777b2f61fa",
        "QCAT_HOLO/wave5/qcat_v5_hyperbolic_holo_stack_results.json",
        "90e512e9960ecdc92b65de631a24ed08848e204e11ecb602aa4e90b40240645a",
    ),
    (
        "QCAT_HOLO/wave6/qcat_v6_mera_and_holo_bridge.lean",
        "1821ef46f3b2b7209f6a1978657c83320d9dc9e6da7e2725d2b76fddb515b623",
        "QCAT_HOLO/wave6/qcat_v6_mera_and_holo_bridge_results.json",
        "e32e61d259323ed27db4a964b938151ef7169123b549a9cf25b1d8557cf20caf",
    ),
)


def companion(root, source, sha, result, digest):
    pins = {source: sha, result: digest}
    files = inputs(root, pins)
    historical, = [v for k, v in decode(files[result]).items() if k.endswith("lean_4371_verification")]
    check_record(files[source], "THOUGHT/LAB/" + source, historical, 10)
    full = receipt(root, source, sha, expected=10, historical_lines=historical["axioms"])
    if inputs(root, pins) != files:
        raise ValueError("QCAT inputs changed during verification")
    return dict(proof=full, historical_result=result, historical_sha256=digest,
                wrapped=sum(a != b for a, b in zip(historical["axioms"], full["axioms"])))


def main():
    require_checks()
    results = [companion(lab_root(), *wave) for wave in WAVES]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
