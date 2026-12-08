"""E52: the quantum resource count against E39's 11 qubits.

FRAME: calibration

CONSTRUCTION INPUTS: n = 2048, the Shor circuit, and the surface-code overhead.

VERIFICATION INPUTS: logical qubits, physical qubits, and the ratio to E39.

THE COUNT. RSA-2048 needs ~2n logical qubits for the modular exponentiation and the
QFT. With a surface code of distance d ~ 27 at physical error 1e-3, each logical qubit
costs ~2 d^2 physical qubits; routing and magic-state factories bring the published
figure to ~20 million. Gidney-EkerA 2021: 20 million noisy qubits, 8 hours.

E39 is an 11-qubit exact statevector simulation of the mechanism. The gap is the
resource, not the algorithm.
"""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
N_BITS = 2048
E39_QUBITS = 11
LOGICAL = 2 * N_BITS + 2
DISTANCE = 27
PHYS_PER_LOGICAL = 2 * DISTANCE ** 2
PHYSICAL = LOGICAL * PHYS_PER_LOGICAL
PUBLISHED = 20_000_000
GNFS_BITS = 117

def main():
    print("=" * 78)
    print("E52  THE QUANTUM RESOURCE COUNT AGAINST E39'S 11 QUBITS")
    print("=" * 78)
    print(f"  n (RSA bits)                {N_BITS}")
    print(f"  logical qubits              {LOGICAL}  (2n + 2)")
    print(f"  surface-code distance       {DISTANCE}")
    print(f"  physical per logical        {PHYS_PER_LOGICAL}  (2 d^2)")
    print(f"  physical, this estimate     {PHYSICAL:,}")
    print(f"  published (Gidney-EkerA)    {PUBLISHED:,}")
    print(f"  E39                          {E39_QUBITS} qubits")
    print(f"  ratio, published / E39       {PUBLISHED / E39_QUBITS:,.0f}x")
    print(f"  classical sieve at 2048     2^{GNFS_BITS}")
    checks = [
        ("logical qubits > 4000", LOGICAL > 4000),
        ("physical qubits > 1e6", PHYSICAL > 1_000_000),
        ("published / E39 > 1e5", PUBLISHED / E39_QUBITS > 100_000),
        ("the classical sieve is > 2^100", GNFS_BITS > 100),
    ]
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the quantum route is poly(log N) in qubits and gates, and needs")
        print("  ~1e7 physical qubits. E39 is 11. the gap is the resource.")
    print("=" * 78)
    (HERE / "E52_quantum_count.json").write_text(json.dumps(
        {"logical": LOGICAL, "physical": PHYSICAL, "published": PUBLISHED,
         "e39": E39_QUBITS, "ratio": PUBLISHED / E39_QUBITS,
         "gnfs_bits": GNFS_BITS,
         "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E52_quantum_count.json")
    return 0 if not failed else 1

if __name__ == "__main__":
    raise SystemExit(main())
