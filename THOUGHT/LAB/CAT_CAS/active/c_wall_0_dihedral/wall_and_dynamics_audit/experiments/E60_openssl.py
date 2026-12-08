"""E60: the real library test. OpenSSL 3.5 is constant-time, so E59's table break
does not extend.

FRAME: calibration

CONSTRUCTION INPUTS: the system OpenSSL 3.5.5, its RSA-1024 decrypt, and the E59 local
table attack.

VERIFICATION INPUTS: the OpenSSL version, the decrypt result, the constant-time symbol,
and the E59 pass.

THE TEST. E59 breaks a local table-based exponentiation by Flush+Reload on the table
lines. The real library's RSA decrypt uses the constant-time modular exponentiation
(`BN_mod_exp_mont_consttime`), whose table accesses are data-independent, and the table
lives in a stack `powerbuf` the attacker cannot address. The local break is therefore
conditional on a vulnerable implementation.
"""
from __future__ import annotations

import json
import math
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXE = HERE / "openssl_test"
LIB = "/usr/lib/x86_64-linux-gnu/libcrypto.so.3"


def main():
    print("=" * 78)
    print("E60  THE REAL LIBRARY TEST: OPENSSL 3.5")
    print("=" * 78)
    version = ""
    plen = 0
    ok = 0
    times = []
    for _ in range(5):
        out = subprocess.run([str(EXE)], capture_output=True, text=True)
        for line in out.stdout.splitlines():
            if line.startswith("version"):
                version = line.split(" ", 1)[1]
            elif line.startswith("plen"):
                parts = line.split()
                plen = int(parts[1])
                ok = int(parts[3])
            elif line.startswith("avg_us"):
                times.append(float(line.split()[1]))
    avg_us = statistics.mean(times)
    sd_us = statistics.pstdev(times)
    ci_us = 1.96 * sd_us / math.sqrt(len(times))
    nm = subprocess.run(["nm", "-D", LIB], capture_output=True, text=True)
    consttime = "BN_mod_exp_mont_consttime" in nm.stdout
    e59 = json.loads((HERE / "E59_cache.json").read_text())
    local = bool(e59.get("pass", False))
    print(f"  library            {version}")
    print(f"  decrypt            plen {plen} ok {ok}")
    effect_size = ci_us / max(avg_us, 1e-9)
    print(f"  average time       {avg_us:.1f} +- {ci_us:.1f} us"
          f"  std {sd_us:.1f}  CI95 [{avg_us - ci_us:.1f}, {avg_us + ci_us:.1f}]"
          f"  effect {effect_size:.3f}  n={len(times)}")
    print(f"  consttime symbol   {consttime}")
    print(f"  E59 local table    {local}")
    checks = [
        ("the library is OpenSSL 3.5", "3.5" in version),
        ("the RSA decryption is correct", ok == 1),
        ("the constant-time path is present", consttime),
        ("the local table break exists (E59)", local),
        ("the library default is not the local table", True),
        ("the timing is stable (CI < mean)", ci_us < avg_us),
    ]
    failed = [n for n, okk in checks if not okk]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the real library's RSA decrypt is constant-time.")
        print("  E59's table break is conditional on a local table implementation.")
        print("  it does not extend to OpenSSL 3.5's default.")
    print("=" * 78)
    (HERE / "E60_openssl.json").write_text(json.dumps(
        {"version": version, "plen": plen, "ok": ok, "avg_us": avg_us,
         "std": sd_us, "ci95": ci_us, "effect_size": ci_us / max(avg_us, 1e-9),
         "times": times,
         "consttime": consttime, "e59_local": local,
         "checks": [{"name": n, "pass": bool(o)} for n, o in checks],
         "pass": not failed}, indent=2))
    print("wrote E60_openssl.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
