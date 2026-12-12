"""Replay the two independent observations, match frozen predictions and audit controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
import json

import mpmath as mp
import numpy as np

from apparatus import U, borrow, profile, scaled_bessel
from inputs import DATA, HERE, encode, hash_bytes, require
import prime_observer
import wave_observer

RESULT = HERE / "results.json"
PREREGISTRATION = "2cea41e9fde40ce1af123bc3be56eaf5d10ba2b10e9aba56845dbea2781cc480"
FIXTURE = "4587e0d464955c2290828a71c0fc273350843b1cc65bfbdc471958ec8a848a8f"
TOL = .03


def distance(left, right):
    if len(left) != 3 or len(right) != 3:
        return None
    return round(max(abs(a-b) for a, b in zip(left, right, strict=True)), 9)


def compare(wave, prime):
    passes, fails = 0, 0
    distances = []
    for i, a in enumerate(wave):
        row = [distance(a, b) for b in prime]
        distances.append(row)
        for j, value in enumerate(row):
            if value is not None and value <= TOL:
                passes += i == j
                fails += i != j
    nearest = sum(min((d, j) for j, d in enumerate(row) if d is not None)[1] == i
                  for i, row in enumerate(distances) if any(d is not None for d in row))
    return dict(true=passes, false=fails, nearest=nearest, distances=distances)


def observations(rows, primes):
    wave_rng, prime_rng = (np.random.default_rng(stream)
                           for stream in np.random.SeedSequence(294117).spawn(2))
    wave_order = wave_rng.permutation(len(rows)).tolist()
    prime_order = prime_rng.permutation(len(rows)).tolist()
    wave, prime, audits = [], [], {}
    for i in wave_order:
        state = rows[i]
        factor = (-1 if wave_rng.integers(2) else 1)*wave_rng.uniform(.5, 2.)
        sampled, audit = borrow(factor*profile(state["wave_parameter"], state["wave"]), wave_rng)
        wave.append(sampled)
        audits[f"wave-{len(wave)-1}"] = audit
    for i in prime_order:
        packed, audit = borrow(np.column_stack((primes, rows[i]["weights"])), prime_rng)
        prime.append((packed[:, 0].astype(int), packed[:, 1]))
        audits[f"prime-{len(prime)-1}"] = audit
    return wave, prime, wave_order, prime_order, audits


def predict_all(rows, primes):
    wave, prime, wave_order, prime_order, audits = observations(rows, primes)
    fitted_wave = [wave_observer.predict(U, sample) for sample in wave]
    fitted_prime = [prime_observer.predict(p, a) for p, a in prime]
    # Both root lists are frozen before unblinding. No shared matching data
    # are used to infer either function; the remaining fits are controls.
    wave_roots = [fitted_wave[wave_order.index(j)] for j in range(len(rows))]
    prime_fits = [fitted_prime[prime_order.index(j)] for j in range(len(rows))]
    random = np.random.default_rng(294118)
    cuts = dict(samples_65=[], samples_129=[], wave_doubled=[], prime_doubled=[],
                weights_1=[], weights_3=[], scrambled=[], supplied=[],
                supplied_only=[], supplied_scrambled=[])
    nested = [(n, (len(U)-1)//(n-1)) for n in (65, 129)]
    check_bessel = []
    for i, case in enumerate(rows):
        sampled = wave[wave_order.index(i)]
        for count, step in nested:
            cuts[f"samples_{count}"].append(wave_observer.predict(U[::step], sampled[::step]))
        r = case["wave_parameter"]
        cuts["wave_doubled"].append(wave_observer.predict(U, profile(r, case["wave"], order=512)))
        with mp.workdps(45):
            x = float(2*np.pi)
            expected = float((mp.besselk(1j*r, x)*mp.exp(mp.mpf("1.1")*r)).real)
        actual = float(scaled_bessel(x, r))
        check_bessel.append(float(abs(actual-expected)))
        for limit in (1, 3):
            cuts[f"weights_{limit}"].append(prime_observer.predict(primes[:limit], case["weights"][:limit]))
        cuts["prime_doubled"].append(prime_observer.predict(primes, case["weights"], density=16))
        changed = random.permutation(case["weights"])
        cuts["scrambled"].append(prime_observer.predict(primes, changed))
        nuisance = case["arithmetic_parameter"]
        cuts["supplied"].append(prime_observer.predict(primes, case["weights"], supplied_r=nuisance))
        cuts["supplied_only"].append(prime_observer.predict((), (), supplied_r=nuisance))
        cuts["supplied_scrambled"].append(prime_observer.predict(primes, changed, supplied_r=nuisance))
    return dict(wave=wave_roots, prime=prime_fits, controls=cuts,
                acquisitions=dict(wave_order=wave_order, prime_order=prime_order, receipts=audits),
                independent_bessel=check_bessel)


def sources():
    names = ("PROTOCOL.md", "inputs.py", "inputs.json", "apparatus.py",
             "wave_observer.py", "prime_observer.py", "roots.py", "run.py")
    return {name: hash_bytes((HERE/name).read_bytes()) for name in names}


def replay(write=False):
    initial = sources()
    require(initial["PROTOCOL.md"] == PREREGISTRATION and initial["inputs.json"] == FIXTURE,
            "Frozen inputs changed")
    field = json.loads(DATA.read_bytes())
    rows = field["forms"]
    output = predict_all(rows, field["primes"])
    waves = output["wave"]
    prime = [row["roots"] for row in output["prime"]]
    scores = {"primary": compare(waves, prime)}
    for name, raw in output["controls"].items():
        if name.startswith(("samples_", "wave_")):
            scores[name] = compare(raw, prime)
        else:
            scores[name] = compare(waves, [row["roots"] for row in raw])
    references = {}
    for i, row in enumerate(rows):
        if row["zeros"]:
            references[row["index"]] = dict(published=row["zeros"],
                             wave=distance(waves[i], row["zeros"]),
                             prime=distance(prime[i], row["zeros"]))
    output.update(scores=scores, sources=initial, references=references,
                  identities=[r["index"] for r in rows], threshold=TOL,
                  label_only_chance="1/7",
                  parameter_error=[round(abs(f["fitted_r"]-row["wave_parameter"]), 12)
                                   for f, row in zip(output["prime"], rows, strict=True)])
    finest_waves = output["controls"]["wave_doubled"]
    finest_primes = [r["roots"] for r in output["controls"]["prime_doubled"]]
    output["quadrature_shift"] = dict(wave=list(map(distance, waves, finest_waves)),
                                     prime=list(map(distance, prime, finest_primes)))
    require(initial == sources(), "Source files changed during the experiment")
    artifact = encode(output)
    if write:
        RESULT.write_bytes(artifact)
    require(RESULT.read_bytes() == artifact, "Result does not match replay")
    for name, status in scores.items():
        print(name, status["true"], "correct,", status["false"], "false", flush=True)
    print("Published benchmark", references, flush=True)
    print("Fitted parameter errors", output["parameter_error"], flush=True)
    print("Replay SHA-256", hash_bytes(artifact), flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Record the results")
    mode.add_argument("--check", action="store_true", help="Require byte-identical replay")
    replay(parser.parse_args().write)
