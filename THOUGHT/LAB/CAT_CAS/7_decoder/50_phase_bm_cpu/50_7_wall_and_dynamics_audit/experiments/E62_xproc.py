"""E62: the cross-process Flush+Reload attack on the table-based RSA.

FRAME: bridge

CONSTRUCTION INPUTS: a table-based square-and-multiply decryption in a victim process,
two shared table lines (T0 = 1, T1 = c), and an attacker process on the SMT sibling.

VERIFICATION INPUTS: the victim's decryption m = c^d mod N, the recovered d, the factor,
and the absence of d from the shared mapping.

THE ATTACK. E59 ran the victim and the attacker as threads, so the attacker shared the
victim's address space and could have read d directly. Here they are separate processes.
The attacker maps only the shared table and synchronization words; d is read by the
victim from stdin and never enters the shared mapping. The attacker flushes both lines
before each step and times the reload after it; the hot line is the bit. The constant-
time select loads both lines, so both are hot and the bit is lost.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import subprocess
from pathlib import Path

from E56_full_rsa import E_PUB, factor_from_d, key

HERE = Path(__file__).resolve().parent
EXE = HERE / "rsa_xproc"
SRC = HERE / "rsa_xproc.c"
SHARED = HERE / "E62_shared.bin"
BITS = (40, 48, 56)
CPU_V = 0
CPU_A = 12
REPS = 5


def build():
    subprocess.run(["gcc", "-O2", "-o", str(EXE), str(SRC)], check=True)


def flip_search(n_mod, e, d_hat, bits):
    for i in range(bits + 1):
        cand = d_hat ^ (1 << i) if i < bits else d_hat
        f = factor_from_d(n_mod, e, cand)
        if f is not None:
            return f, cand
    return None, d_hat


def run_pair(n_mod, d, bits, leak, c):
    """Victim and attacker are separate processes; only the table is shared."""
    SHARED.write_bytes(b"\0" * 4096)
    att = subprocess.Popen([str(EXE), "a", str(SHARED), str(bits), str(CPU_A)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    vic = subprocess.Popen([str(EXE), "v", str(SHARED)],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True)
    payload = f"{n_mod} {d} {bits} {leak} {c} {CPU_V}\n"
    try:
        vout, verr = vic.communicate(payload, timeout=60)
        aout, aerr = att.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        vic.kill()
        att.kill()
        vic.communicate()
        att.communicate()
        raise RuntimeError("pair timed out")
    blob = SHARED.read_bytes()
    SHARED.unlink()
    if not vout.strip() or not aout.strip():
        raise RuntimeError(f"missing output: victim={vout!r} {verr!r} "
                           f"attacker={aout!r} {aerr!r}")
    m = int(vout.split()[1])
    d_hat = int(aout.split()[1])
    return m, d_hat, blob, att.args


def main():
    build()
    print("=" * 100)
    print("E62  CROSS-PROCESS FLUSH+RELOAD ON THE TABLE-BASED RSA")
    print("=" * 100)
    rows, checks = [], []
    print(f"\n{'bits':>4}  {'leak errs':>20}  {'dec':>3}  {'factor':>6}"
          f"  {'null errs':>20}  {'null fac':>8}  {'d-free':>6}  {'effect':>6}")
    for bits in BITS:
        n_mod, p, q, d = key(bits)
        c = random.randrange(2, n_mod)
        leak_errs, null_errs = [], []
        dec_ok = factor_ok = d_free = null_factor = 0
        for rep in range(REPS):
            m, d_hat, blob, att_args = run_pair(n_mod, d, d.bit_length(), 1, c)
            dec_ok += int(m == pow(c, d, n_mod))
            leak_errs.append((d ^ d_hat).bit_count())
            f, d_corr = flip_search(n_mod, E_PUB, d_hat, d.bit_length())
            factor_ok += int(f is not None and d_corr == d)
            d_free += int(d.to_bytes(8, "little") not in blob
                          and str(d).encode() not in blob
                          and str(d) not in " ".join(att_args))

            m2, d2, blob2, _ = run_pair(n_mod, d, d.bit_length(), 0, c)
            null_errs.append((d ^ d2).bit_count())
            nf, _ = flip_search(n_mod, E_PUB, d2, d.bit_length())
            null_factor += int(nf is not None)

        lm = statistics.mean(leak_errs)
        ls = statistics.pstdev(leak_errs)
        lci = 1.96 * ls / math.sqrt(REPS)
        nm = statistics.mean(null_errs)
        ns = statistics.pstdev(null_errs)
        nci = 1.96 * ns / math.sqrt(REPS)
        effect = (nm - lm) / max(math.sqrt((ls * ls + ns * ns) / 2.0), 1e-9)
        print(f"{bits:>4}  {lm:6.2f} +- {lci:5.2f} std {ls:4.2f}  {dec_ok:>3}"
              f"  {factor_ok:>3}/{REPS}  {nm:6.2f} +- {nci:5.2f}  "
              f"{null_factor:>3}/{REPS}  {d_free:>3}/{REPS}  {effect:>6.1f}")
        rows.append({"bits": bits, "leak_mean": lm, "leak_std": ls,
                     "leak_ci95": lci, "leak_errs": leak_errs,
                     "null_mean": nm, "null_std": ns, "null_ci95": nci,
                     "null_errs": null_errs, "dec_ok": dec_ok,
                     "factor_ok": factor_ok, "d_free": d_free,
                     "null_factor": null_factor, "effect": effect})
        checks.append((f"{bits}-bit: the victim decryption is correct",
                       dec_ok == REPS))
        checks.append((f"{bits}-bit: the cross-process attack leaks all but <=2 bits",
                       max(leak_errs) <= 2))
        checks.append((f"{bits}-bit: the one-bit-corrected d factors N",
                       factor_ok == REPS))
        checks.append((f"{bits}-bit: the null keeps >=8 bit errors", nm >= 8))
        checks.append((f"{bits}-bit: the null never factors", null_factor == 0))
        checks.append((f"{bits}-bit: d is absent from the shared mapping",
                       d_free == REPS))
        checks.append((f"{bits}-bit: the effect size is >1", effect > 1.0))

    print(f"\n[2] what this says")
    print("    separate processes, separate address spaces. the attacker maps only the")
    print("    shared table and the req/ack words; d is read by the victim from stdin")
    print("    and never enters the shared mapping. the cache timing carries the bit.")
    print("    the constant-time select loads both lines and the null loses the bit.")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the table-based RSA is broken across process boundaries.")
    print("=" * 100)

    out = {"rows": rows, "checks": [{"name": n, "pass": bool(ok)}
                                    for n, ok in checks], "pass": not failed}
    (HERE / "E62_xproc.json").write_text(json.dumps(out, indent=2))
    print("wrote E62_xproc.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
