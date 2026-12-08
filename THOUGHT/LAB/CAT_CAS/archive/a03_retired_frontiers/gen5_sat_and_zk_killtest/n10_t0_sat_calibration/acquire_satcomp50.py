#!/usr/bin/env python3
"""
acquire_satcomp50.py

Blind, deterministic acquisition of 50 genuine public SAT Competition 2024
Main Track benchmarks from the official Global Benchmark Database (GBD):
  - Source URI list: https://benchmark-database.de/getinstances?track=main_2024
  - Metadata DBs:    https://benchmark-database.de/getdatabase/{meta,base}
  - Selection rule:  Sort all 400 official main_2024 GBD hashes lexicographically,
                     apply a disk-practicality cap of uncompressed bytes <= 50,000,000
                     (334/400 = 83.5% of the track; zero filtering on family, result,
                     hardness, or structure), and take the exact uniform stride
                     indices floor(i * N_pool / 50) for i = 0..49.
"""

import concurrent.futures
import hashlib
import json
import lzma
import os
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "corpus_satcomp50"
LOGS_DIR = BASE_DIR / "logs"
MANIFEST_PATH = BASE_DIR / "manifest_satcomp50.json"

MAX_UNCOMPRESSED_BYTES = 50_000_000
N_SELECT = 50


def ensure_gbd_files():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    downloads = [
        ("https://benchmark-database.de/getinstances?track=main_2024", LOGS_DIR / "track_main_2024.uri"),
        ("https://benchmark-database.de/getdatabase/meta", LOGS_DIR / "meta.db"),
        ("https://benchmark-database.de/getdatabase/base", LOGS_DIR / "base.db"),
    ]
    for url, dst in downloads:
        if not dst.exists() or dst.stat().st_size == 0:
            print(f"[fetch] {url} -> {dst}", flush=True)
            urllib.request.urlretrieve(url, dst)


def select_blind_50():
    with open(LOGS_DIR / "track_main_2024.uri", "r", encoding="utf-8") as f:
        uris = [line.strip() for line in f if line.strip()]
    hashes = sorted(u.rsplit("/", 1)[-1] for u in uris)
    hash_set = set(hashes)

    cm = sqlite3.connect(str(LOGS_DIR / "meta.db"))
    cb = sqlite3.connect(str(LOGS_DIR / "base.db"))

    meta = {}
    for h, fam, fn, author, res in cm.execute(
        "SELECT hash, family, filename, author, result FROM features"
    ):
        if h in hash_set:
            meta[h] = {
                "family": fam or "unknown",
                "original_filename": fn or "",
                "author": author or "",
                "gbd_recorded_result": res or "unknown",
            }

    bf = {}
    for h, v, c, b in cb.execute(
        "SELECT hash, variables, clauses, bytes FROM features"
    ):
        if h in hash_set:
            bf[h] = {
                "gbd_vars": int(v),
                "gbd_clauses": int(c),
                "gbd_bytes": int(b),
            }

    cm.close()
    cb.close()

    pool = [h for h in hashes if h in bf and bf[h]["gbd_bytes"] <= MAX_UNCOMPRESSED_BYTES]
    assert len(pool) >= N_SELECT, f"Pool too small: {len(pool)}"
    selected_hashes = [pool[(i * len(pool)) // N_SELECT] for i in range(N_SELECT)]
    assert len(set(selected_hashes)) == N_SELECT

    entries = []
    for idx, h in enumerate(selected_hashes):
        e = {
            "index": idx,
            "id": f"sc24_{idx:02d}_{h[:12]}",
            "gbd_hash": h,
            "url": f"https://benchmark-database.de/file/{h}",
            "local_cnf": f"corpus_satcomp50/sc24_{idx:02d}_{h}.cnf",
        }
        e.update(meta.get(h, {}))
        e.update(bf[h])
        entries.append(e)

    return len(hashes), len(pool), entries


def download_one(entry):
    url = entry["url"]
    cnf_path = BASE_DIR / entry["local_cnf"]
    xz_path = cnf_path.with_suffix(".cnf.xz")

    last_err = None
    for attempt in range(4):
        try:
            if not xz_path.exists() or xz_path.stat().st_size == 0:
                req = urllib.request.Request(url, headers={"User-Agent": "t0-sat-calibration/1.0"})
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = resp.read()
                tmp_xz = xz_path.with_suffix(".xz.part")
                with open(tmp_xz, "wb") as f:
                    f.write(data)
                os.replace(tmp_xz, xz_path)

            xz_sha = hashlib.sha256()
            xz_bytes = 0
            with open(xz_path, "rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    xz_sha.update(chunk)
                    xz_bytes += len(chunk)

            # Always verify decompression & compute exact uncompressed SHA-256 + header
            cnf_sha = hashlib.sha256()
            cnf_bytes = 0
            hdr_n, hdr_m = None, None
            tmp_cnf = cnf_path.with_suffix(".cnf.part")
            with lzma.open(xz_path, "rb") as fin, open(tmp_cnf, "wb") as fout:
                buf_head = b""
                while True:
                    chunk = fin.read(1 << 20)
                    if not chunk:
                        break
                    fout.write(chunk)
                    cnf_sha.update(chunk)
                    cnf_bytes += len(chunk)
                    if hdr_n is None and len(buf_head) < 262144:
                        buf_head += chunk
                        for line in buf_head.splitlines():
                            if line.startswith(b"p cnf "):
                                parts = line.split()
                                if len(parts) >= 4:
                                    hdr_n = int(parts[2])
                                    hdr_m = int(parts[3])
                                    break
            os.replace(tmp_cnf, cnf_path)
            # Remove .xz after verification to save space (SHA-256 recorded!)
            try:
                xz_path.unlink()
            except OSError:
                pass

            res = dict(entry)
            res["xz_bytes"] = xz_bytes
            res["xz_sha256"] = xz_sha.hexdigest()
            res["cnf_bytes"] = cnf_bytes
            res["cnf_sha256"] = cnf_sha.hexdigest()
            res["header_vars"] = hdr_n
            res["header_clauses"] = hdr_m
            return res
        except Exception as exc:
            last_err = exc
            try:
                if xz_path.exists():
                    xz_path.unlink()
            except OSError:
                pass
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Failed downloading {entry['id']} ({url}): {last_err}")


def main():
    t0 = time.time()
    ensure_gbd_files()
    total_track, pool_size, entries = select_blind_50()
    print(
        f"[select] SAT Competition 2024 Main Track: {total_track} total, "
        f"{pool_size} with bytes <= {MAX_UNCOMPRESSED_BYTES}, selected {len(entries)} via uniform stride.",
        flush=True,
    )

    results = [None] * len(entries)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {ex.submit(download_one, e): e["index"] for e in entries}
        done = 0
        for fut in concurrent.futures.as_completed(fut_map):
            r = fut.result()
            results[r["index"]] = r
            done += 1
            print(
                f"  [{done:02d}/50] {r['id']} fam={r['family']} "
                f"n={r['header_vars']} m={r['header_clauses']} "
                f"xz={r['xz_bytes']/1e3:.1f}KB cnf={r['cnf_bytes']/1e6:.2f}MB sha={r['cnf_sha256'][:12]}",
                flush=True,
            )

    fams = sorted(set(r["family"] for r in results))
    manifest = {
        "benchmark_suite": "SAT Competition 2024 Main Track (GBD track=main_2024)",
        "source_uri_list": "https://benchmark-database.de/getinstances?track=main_2024",
        "selection_protocol": {
            "method": "blind_deterministic_hash_stride",
            "total_track_instances": total_track,
            "max_uncompressed_bytes_cap": MAX_UNCOMPRESSED_BYTES,
            "eligible_pool_size": pool_size,
            "formula": "sorted_pool[(i * len(sorted_pool)) // 50] for i in range(50)",
            "zero_cherry_picking_attestation": (
                "Selected purely by lexicographic GBD MD5 hash order + uniform stride "
                "under a 50MB uncompressed disk cap, with zero filtering on family, "
                "SAT/UNSAT outcome, XOR/factoring structure, or solver runtime."
            ),
        },
        "summary": {
            "n_instances": len(results),
            "n_distinct_families": len(fams),
            "families": fams,
            "total_xz_bytes": sum(r["xz_bytes"] for r in results),
            "total_cnf_bytes": sum(r["cnf_bytes"] for r in results),
            "min_vars": min(r["gbd_vars"] for r in results),
            "max_vars": max(r["gbd_vars"] for r in results),
            "min_clauses": min(r["gbd_clauses"] for r in results),
            "max_clauses": max(r["gbd_clauses"] for r in results),
            "count_vars_gt_50k": sum(1 for r in results if r["gbd_vars"] > 50_000),
            "count_clauses_gt_500k": sum(1 for r in results if r["gbd_clauses"] > 500_000),
        },
        "instances": results,
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"[done] Wrote {MANIFEST_PATH} ({len(results)} instances, "
        f"{manifest['summary']['total_cnf_bytes']/1e6:.1f} MB CNF, "
        f"{time.time() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
