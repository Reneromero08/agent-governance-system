"""Check sealed identities and evaluate the withheld fourth ordinate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer of a five-prime fingerprint and external numerical zero comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
from decimal import Decimal
import json
from statistics import median

from cohort import HERE, PREDICT, REFERENCE, record
from inputs import hash_bytes, require
from mellin_reference import REPORT as MELLIN_REPORT

REPORT = HERE / "results.json"
SEALED = "9ab58c06bd28dee7cf9258a9d8fe498dbdfe3b5effac527e981d78d7d704085a"
MARGIN = Decimal(".03")
SCALE = 10**9


def gap(actual, reference):
    if actual is None or reference is None:
        return None
    return abs(Decimal(actual)-Decimal(reference))


def rounded(error):
    return None if error is None else float(round(error,12))


def root_error(values, targets):
    if not values or len(values) != len(targets):
        return None
    return max(gap(a,b) for a,b in zip(values,targets,strict=True))


def check_matrix(sealed):
    matrix = []
    for a in sealed["wave"]:
        row = [root_error(a["first_three"],b["first_three"]) if
               len(a["first_three"]) == len(b["first_three"]) == 3 else None
               for b in sealed["prime"]]
        matrix.append(row)
    ticks = [[None if v is None else int(v*SCALE) for v in row] for row in matrix]
    require(ticks == sealed["census"]["distances"], "Exact decimal distances differ")
    labels = sealed["labels"]
    passing = [(i,j) for i,row in enumerate(matrix)
               for j,error in enumerate(row) if error is not None and error <= MARGIN]
    by_wave = [sum(i==a for i,_ in passing) for a in range(len(labels))]
    by_prime = [sum(j==b for _,j in passing) for b in range(len(labels))]
    matches = [[labels[i],labels[j]] for i,j in passing if by_wave[i]==by_prime[j]==1]
    require(matches == sealed["decisions"], "Match decisions changed after sealing")
    require(sum(i==j for i,j in passing) == sealed["census"]["true"]
            and sum(i!=j for i,j in passing) == sealed["census"]["false"], "Census mismatch")
    return matrix, dict(matches)


def can_score(error):
    return error is not None and error <= MARGIN


def error_stats(errors):
    valid = [e for e in errors if e is not None]
    if not valid:
        return dict(n=0,within=0,max=None,median=None)
    return dict(n=len(valid),within=sum(can_score(e) for e in valid),
                max=rounded(max(valid)),median=rounded(median(valid)))


def evaluation():
    sealed_raw = (HERE/"predictions.json").read_bytes()
    generic_raw = (HERE/"references.json").read_bytes()
    reference_raw = MELLIN_REPORT.read_bytes()
    reference_input_raw = REFERENCE.read_bytes()
    require(hash_bytes(sealed_raw) == SEALED,"Prediction seal changed")
    sealed = json.loads(sealed_raw,parse_float=Decimal)
    reference = json.loads(reference_raw)
    require(reference["fixture_sha256"] == hash_bytes(reference_input_raw),
            "Independent reference input changed")
    for name,digest in reference["sources"].items():
        require(hash_bytes((HERE/name).read_bytes()) == digest, f"Reference source changed: {name}")
    for name,digest in sealed["sources"].items():
        require(hash_bytes((HERE/name).read_bytes()) == digest, f"Frozen prediction source changed: {name}")
    expected = json.loads(PREDICT.read_bytes())
    inputs = json.loads(reference_input_raw)
    ids = sealed["labels"]
    nn = len(ids)
    require(ids == [r["index"] for r in expected["forms"]]
            == [r["index"] for r in inputs["forms"]]
            == [r["index"] for r in reference["forms"]], "Mismatched reference labels")
    matrix,pairing = check_matrix(sealed)
    rows = []
    misses, all_prime, matched_prime, all_wave, wave_first, prime_first = [],[],[],[],[],[]
    for i, (src, packet, ref, wave, prime) in enumerate(zip(
            expected["forms"],inputs["forms"],reference["forms"],sealed["wave"],
            sealed["prime"],strict=True)):
        label = ids[i]
        require(src["row_sha256"] == packet["row_sha256"] == ref["row_sha256"]
                and src["r"] == packet["r"]
                and [packet["coefficients"][p-1] for p in expected["primes"]] == src["weights"],
                f"Reference source row mismatch for {label}")
        predicted_label = pairing.get(label)
        identified = predicted_label == label
        if not identified:
            misses.append(label)
        wrong = [v for j,v in enumerate(matrix[i]) if v is not None and j != i]
        selected = None if predicted_label is None else sealed["prime"][ids.index(predicted_label)]
        reference_zeros = ref["searches"][-1]["zeros"][:4] if ref["valid"] else []
        target = reference_zeros[3] if reference_zeros else None
        prime_error, wave_error = gap(prime["fourth"],target),gap(wave["fourth"],target)
        selected_error = gap(selected["fourth"],target) if selected is not None else None
        if identified:
            matched_prime.append(selected_error)
        all_prime.append(prime_error)
        all_wave.append(wave_error)
        wave_first.append(root_error(wave["first_three"],reference_zeros[:3]))
        prime_first.append(root_error(prime["first_three"],reference_zeros[:3]))
        rows.append(dict(index=label,r=src["r"],identified_as=predicted_label,
                         true_pair_gap=rounded(matrix[i][i]),
                         best_wrong_gap=rounded(min(wrong)) if wrong else None,
                         wave_first_three_reference_max=rounded(wave_first[-1]),
                         prime_first_three_reference_max=rounded(prime_first[-1]),
                         reference_fourth=target,
                         wave_fourth_error=rounded(wave_error),
                         true_prime_fourth_error=rounded(prime_error),
                         selected_prime_fourth_error=rounded(selected_error),
                         success=identified and can_score(selected_error)))
    counts = sealed["census"]
    unique_correct = nn-len(misses)
    successes = sum(r["success"] for r in rows)
    summary = dict(states=nn,intended_threshold=counts["true"],
                   wrong_threshold=counts["false"],wrong_candidates=nn*(nn-1),
                   nearest_correct=counts["nearest"],unique_correct=unique_correct,
                   unique_wrong=len(pairing)-unique_correct,missed=misses,
                   reference_usable=sum(r["valid"] for r in reference["forms"]),
                   fourth_end_to_end=successes,
                   identity_target=unique_correct>=19 and counts["false"]<=1,
                   fourth_target=successes>=19,
                   fourth_prime_identified=error_stats(matched_prime),
                   fourth_prime_all=error_stats(all_prime),
                   fourth_wave_all=error_stats(all_wave),
                   first_three_wave_reference=error_stats(wave_first),
                   first_three_prime_reference=error_stats(prime_first))
    return dict(summary=summary,rows=rows,predictions_sha256=SEALED,
                references_sha256=hash_bytes(reference_raw),
                generic_attempt_sha256=hash_bytes(generic_raw))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = evaluation()
    record(REPORT,data,args.write)
    print(json.dumps(data["summary"],sort_keys=True))
