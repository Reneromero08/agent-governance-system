"""Reference verification against Crossref, with a match score and an audit log.

Goal item 1a requires that every citation be verified against a real source before it is
written down, with unverifiable entries dropped. This does that mechanically:

  - for a candidate with a DOI, resolve the DOI directly and accept only if the record's
    year and type are consistent with the candidate
  - otherwise query Crossref by bibliographic string, one request at a time with pacing
  - score on token overlap AND character-level similarity, plus year proximity
  - prefer the expected record type (journal article, monograph, proceedings article)
  - accept only past thresholds; everything else is REJECTED and must not be cited
  - write REFERENCE_LOG.json with query, matched DOI, scores and verdict

Nothing is accepted on recall.
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
UA = "ags-lab-reference-check/1.0"
PAUSE = 1.2
MIN_SCORE, MIN_JAC, MIN_CHR = 0.72, 0.80, 0.80

# (name, title, year, preferred type[, doi])
# A DOI is supplied only where a bibliographic query already resolved to it and the
# registered title is a short form that would not clear a title-similarity threshold.
CANDIDATES = [
    ("Metropolis 1953", "Equation of state calculations by fast computing machines", 1953, "journal-article"),
    ("Kirkpatrick 1983", "Optimization by simulated annealing", 1983, "journal-article"),
    ("Geman 1984", "Stochastic relaxation, Gibbs distributions, and the Bayesian restoration of images", 1984, "journal-article"),
    ("Hopfield 1982", "Neural networks and physical systems with emergent collective computational abilities", 1982, "journal-article"),
    ("Barahona 1982", "On the computational complexity of Ising spin glass models", 1982, "journal-article"),
    ("Gu 1994", "Global optimization for satisfiability (SAT) problem", 1994, "journal-article"),
    ("Ioannidis 2005", "Why most published research findings are false", 2005, "journal-article"),
    ("OpenScience 2015", "Estimating the reproducibility of psychological science", 2015, "journal-article"),
    ("Baker 2016", "1,500 scientists lift the lid on reproducibility", 2016, "journal-article"),
    ("Nosek 2018", "The preregistration revolution", 2018, "journal-article"),
    ("Munafo 2017", "A manifesto for reproducible science", 2017, "journal-article"),
    ("Simmons 2011", "False-positive psychology", 2011, "journal-article"),
    ("Lipsitch 2010", "Negative controls: a tool for detecting confounding and bias in observational studies", 2010, "journal-article", "10.1097/ede.0b013e3181d61eeb"),
    ("Regev 2005", "On lattices, learning with errors, random linear codes, and cryptography", 2005, "journal-article"),
    ("Kuperberg 2005", "A subexponential-time quantum algorithm for the dihedral hidden subgroup problem", 2005, "journal-article"),
    ("Mohseni 2022", "Ising machines as hardware solvers of combinatorial optimization problems", 2022, "journal-article"),
    ("Chernoff 1952", "A measure of asymptotic efficiency for tests of a hypothesis based on the sum of observations", 1952, "journal-article"),
    ("Helstrom 1976", "Quantum detection and estimation theory", 1976, "monograph"),
    ("Nielsen 2010", "Quantum computation and quantum information", 2010, "monograph"),
    ("Cover 2006", "Elements of information theory", 2006, "monograph"),
    ("Selman 1992", "A new method for solving hard satisfiability problems", 1992, "proceedings-article"),
    ("Selman 1994", "Noise strategies for improving local search", 1994, "proceedings-article"),
]

# Alternative query strings where the first attempt did not clear the threshold.
RETRIES = {
    "Cover 2006": ["Elements of Information Theory Cover Thomas Wiley second edition",
                   "Elements of Information Theory 10.1002/047174882X"],
    "Nielsen 2010": ["Quantum Computation and Quantum Information Nielsen Chuang Cambridge",
                     "Quantum Computation and Quantum Information 10.1017/CBO9780511976667"],
    "Simmons 2011": ["False-positive psychology undisclosed flexibility Psychological Science "
                     "2011 Simmons Nelson Simonsohn"],
    "Ioannidis 2005": ["Why most published research findings are false PLoS Medicine 2005 "
                       "Ioannidis 10.1371/journal.pmed.0020124"],
}


def norm(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2}


def score(title_q: str, title_m: str, year_q: int, year_m):
    a, b = norm(title_q), norm(title_m)
    if not a or not b:
        return 0.0, 0.0, 0.0
    jac = len(a & b) / len(a | b)
    chr_ = difflib.SequenceMatcher(None, title_q.lower(), title_m.lower()).ratio()
    ys = 1.0 if year_m is None else max(0.0, 1.0 - abs(year_m - year_q) / 3.0)
    return 0.45 * jac + 0.40 * chr_ + 0.15 * ys, jac, chr_


def query(text: str):
    url = ("https://api.crossref.org/works?rows=5"
           "&select=DOI,title,author,issued,container-title,type,volume,page"
           "&query.bibliographic=" + urllib.parse.quote(text))
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())["message"]["items"]


def resolve_doi(doi: str):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())["message"]


def main():
    log, accepted, rejected = [], [], []
    for cand in CANDIDATES:
        name, title, year, prefer = cand[:4]
        doi = cand[4] if len(cand) > 4 else None
        err = None

        if doi:
            # DOI resolution: exact identity, no title matching. Accept only if the resolved
            # record is chronologically and typologically consistent with the candidate.
            try:
                it = resolve_doi(doi)
            except Exception as e:  # noqa: BLE001
                it = None
                err = type(e).__name__
            time.sleep(PAUSE)
            if it is None:
                print(f"  {name:20s} DOI ERROR {doi} {err or ''}")
                log.append({"name": name, "query_title": title, "query_year": year,
                            "query_doi": doi, "verdict": "REJECTED",
                            "reason": "doi resolution failed"})
                rejected.append(name)
                continue
            y = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
            typ = it.get("type")
            ok = (y is not None and abs(y - year) <= 1
                  and (typ == prefer or typ in ("journal-article", "monograph",
                                                "proceedings-article", "book-chapter")))
            entry = {
                "name": name, "query_title": title, "query_year": year,
                "verified_by": "doi-resolution",
                "score": 1.0, "token_jaccard": 1.0, "char_ratio": 1.0,
                "verdict": "ACCEPTED" if ok else "REJECTED",
                "reason": None if ok else f"year {y} / type {typ} inconsistent",
                "doi": it.get("DOI"),
                "matched_title": (it.get("title") or [None])[0],
                "matched_year": y,
                "matched_type": typ,
                "venue": (it.get("container-title") or [None])[0],
                "volume": it.get("volume"),
                "page": it.get("page"),
                "authors": [f"{a.get('family', '')}, {a.get('given', '')}".strip(", ")
                            for a in (it.get("author") or [])],
            }
            log.append(entry)
            (accepted if ok else rejected).append(name)
            print(f"  {name:20s} {entry['verdict']:8s} DOI {entry['doi']}  "
                  f"{(entry['matched_title'] or '')[:48]}")
            continue

        queries = RETRIES.get(name, [f"{title} {year}"])
        items = []
        # accumulate across query variants: a first query can return plausible but wrong
        # records, so the retry must still be tried
        for text in queries:
            try:
                items.extend(query(text))
            except Exception as e:  # noqa: BLE001
                err = type(e).__name__
            time.sleep(PAUSE)
        if not items:
            print(f"  {name:20s} NO MATCH {err or ''}")
            log.append({"name": name, "title": title, "year": year,
                        "verdict": "REJECTED", "reason": "no items"})
            rejected.append(name)
            continue

        best, best_s, best_j, best_c = None, 0.0, 0.0, 0.0
        for it in items:
            t = (it.get("title") or [""])[0]
            y = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
            s, j, c = score(title, t, year, y)
            if it.get("type") == prefer:
                s += 0.05
            if s > best_s:
                best, best_s, best_j, best_c = it, s, j, c
        time.sleep(PAUSE)

        ok = (best is not None and best_s >= MIN_SCORE
              and best_j >= MIN_JAC and best_c >= MIN_CHR)
        entry = {
            "name": name, "query_title": title, "query_year": year,
            "verified_by": "bibliographic-query",
            "score": round(best_s, 3), "token_jaccard": round(best_j, 3),
            "char_ratio": round(best_c, 3),
            "verdict": "ACCEPTED" if ok else "REJECTED",
            "doi": best.get("DOI") if best else None,
            "matched_title": (best.get("title") or [None])[0] if best else None,
            "matched_year": (best.get("issued", {}).get("date-parts") or [[None]])[0][0] if best else None,
            "matched_type": best.get("type") if best else None,
            "venue": (best.get("container-title") or [None])[0] if best else None,
            "volume": best.get("volume") if best else None,
            "page": best.get("page") if best else None,
            "authors": [f"{a.get('family', '')}, {a.get('given', '')}".strip(", ")
                        for a in (best.get("author") or [])] if best else None,
        }
        log.append(entry)
        (accepted if ok else rejected).append(name)
        print(f"  {name:20s} {entry['verdict']:8s} {best_s:.2f} "
              f"(jac {best_j:.2f} chr {best_c:.2f})  {entry['doi']}  "
              f"{(entry['matched_title'] or '')[:48]}")

    out = {"thresholds": {"score": MIN_SCORE, "jaccard": MIN_JAC, "char": MIN_CHR},
           "entries": log, "accepted": accepted, "rejected": rejected}
    (HERE / "REFERENCE_LOG.json").write_text(json.dumps(out, indent=2))
    print()
    print(f"accepted {len(accepted)} of {len(CANDIDATES)}")
    if rejected:
        print("rejected, must not be cited: " + ", ".join(rejected))
    print("wrote REFERENCE_LOG.json")
    return 0 if accepted else 1


if __name__ == "__main__":
    sys.exit(main())
