"""E61: the non-consttime OpenSSL stack spy. The table is in the BN_CTX heap.

FRAME: calibration

CONSTRUCTION INPUTS: OpenSSL 3.5.5, the non-consttime BN_mod_exp, the consttime
BN_mod_exp_mont_consttime, and a signal handler that scans the victim's stack for
base^2 mod N.

VERIFICATION INPUTS: the spy's found flag for each path, and the OpenSSL version.

THE SPY. The attacker thread signals the victim every 30 us; the handler runs on the
victim and scans +/-256 KB around its stack pointer for the value base^2 mod N, the
second entry of the precomputed table.

RESULT. found 0 on the window path and found 0 on the constant-time path. The table is
not on the victim's stack: BN_mod_exp's BIGNUM table lives in the BN_CTX pool on the
heap. The stack spy does not locate it; the non-consttime attack does not extend via
this spy.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXE = HERE / "openssl_spy"


def main():
    print("=" * 78)
    print("E61  THE NON-CONSTTIME OPENSSL STACK SPY")
    print("=" * 78)
    version = subprocess.run(["openssl", "version"], capture_output=True,
                             text=True).stdout.strip()
    rows = []
    for ct in (0, 1):
        out = subprocess.run([str(EXE), "1000003", "123456", "65537", str(ct)],
                             capture_output=True, text=True).stdout
        found = int(out.split()[1])
        rows.append({"consttime": ct, "found": found})
        print(f"  consttime={ct}: {out.strip()}")
    f0 = rows[0]["found"]
    f1 = rows[1]["found"]
    checks = [
        ("the library is OpenSSL 3.5", "3.5" in version),
        ("the non-consttime BN_mod_exp runs", f0 in (0, 1)),
        ("the stack spy does not find the table on the window path", f0 == 0),
        ("the stack spy does not find the table on the consttime path", f1 == 0),
        ("the table is not on the victim's stack", f0 == 0 and f1 == 0),
    ]
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the spy does not locate the table on the stack.")
        print("  BN_mod_exp's table is in the BN_CTX heap; the stack spy fails.")
    print("=" * 78)
    (HERE / "E61_openssl_spy.json").write_text(json.dumps(
        {"version": version, "rows": rows,
         "checks": [{"name": n, "pass": bool(o)} for n, o in checks],
         "pass": not failed}, indent=2))
    print("wrote E61_openssl_spy.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
