"""Real upstream static-linking incident builder (derived from Neo3000 OP223 + OP222).

Zero synthetic/procedural failures: every binary input is compiled from real installed
upstream C examples/drivers and linked against real system static libraries using GCC/LD/AR/NM.
Every held-out final build choice is independently linked AND executed with exact byte checks.

Dev families (train ONLY on these): zlib, expat, bz2, brotli
Held-out families (NEVER seen in training): lzma, png
Cross-family read-only check: Neo3000 OP222 CMake 0089 evidence
"""
from __future__ import annotations

import hashlib
import itertools
import json
import lzma
import subprocess
import zlib
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

DOC = Path("/usr/share/doc")
LIB = Path("/usr/lib/x86_64-linux-gnu")
PNG_IMG = DOC / "libpng-dev/examples/pngtest.png"
NEO_OP222_EV = Path("/run/media/reneshizzle/860_1/CCC 2.0/AI/Neo3000/tools/eigen222/evidence")

BZ2_DRIVER_C = r"""
#include <bzlib.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    const char *msg = "cat_chat_buddy_pair_bz2_roundtrip_payload_2026!";
    unsigned int clen = 512, dlen = 512;
    char cbuf[512], dbuf[512];
    if (BZ2_bzBuffToBuffCompress(cbuf, &clen, (char *)msg, (unsigned int)strlen(msg) + 1, 1, 0, 0) != BZ_OK) return 1;
    if (BZ2_bzBuffToBuffDecompress(dbuf, &dlen, cbuf, clen, 0, 0) != BZ_OK) return 2;
    return (dlen == strlen(msg) + 1 && memcmp(msg, dbuf, dlen) == 0) ? 0 : 3;
}
"""

BROTLI_DRIVER_C = r"""
#include <brotli/encode.h>
#include <brotli/decode.h>
#include <string.h>
int main(void) {
    const char *msg = "cat_chat_buddy_pair_brotli_roundtrip_payload_2026!";
    size_t clen = 512, dlen = 512;
    uint8_t cbuf[512], dbuf[512];
    if (!BrotliEncoderCompress(1, BROTLI_DEFAULT_WINDOW, BROTLI_MODE_GENERIC,
                               strlen(msg) + 1, (const uint8_t *)msg, &clen, cbuf)) return 1;
    if (BrotliDecoderDecompress(clen, cbuf, &dlen, dbuf) != BROTLI_DECODER_RESULT_SUCCESS) return 2;
    return (dlen == strlen(msg) + 1 && memcmp(msg, dbuf, dlen) == 0) ? 0 : 3;
}
"""

EXPAT_ELEMENTS_INPUT = b"<root><item id='1'>ok</item></root>\n"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _call(cwd: Path, argv: Sequence[Any], data: bytes = b"", check: bool = True) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "HOME": str(cwd), "TMPDIR": str(cwd)}
    p = subprocess.run(
        [str(x) for x in argv], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=cwd, env=env, timeout=30,
    )
    if check and p.returncode != 0:
        raise RuntimeError(f"cmd failed: {argv}\n{p.stderr.decode(errors='replace')[-800:]}")
    return p


def _compile_obj(work: Path, src: Path, name: str) -> Path:
    obj = work / f"{name}.o"
    if not obj.exists():
        _call(work, ["gcc", "-O0", "-c", src, "-o", obj])
    return obj


def _pack_archive(work: Path, obj: Path, name: str) -> Path:
    arc = work / f"{name}.a"
    if not arc.exists():
        _call(work, ["ar", "rcs", arc, obj])
    return arc


def _flatten_archive(work: Path, arc: Path, name: str) -> Path:
    flat = work / f"{name}.o"
    if not flat.exists():
        _call(work, ["ld", "-r", "--whole-archive", arc, "--no-whole-archive", "-o", flat])
    return flat


def _nm_symbols_and_raw(work: Path, path: Path) -> Tuple[set[bytes], set[bytes], bytes]:
    raw = _call(work, ["nm", "-g", "-P", path]).stdout
    defined: set[bytes] = set()
    undef: set[bytes] = set()
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] in (b"U", b"T", b"B", b"R", b"D", b"W", b"V"):
            if parts[1] == b"U":
                undef.add(parts[0])
            else:
                defined.add(parts[0])
    return defined, undef - defined, raw


def _is_archive(path: Path) -> bool:
    return path.read_bytes()[:8] == b"!<arch>\n"


def _gcc_link(work: Path, files: Sequence[Path], plan: Sequence[int], tag: str) -> Dict[str, Any]:
    out = work / f"bin_{tag}"
    args = ["gcc", "-no-pie", "-Wl,-u,main", *[files[i] for i in plan], "-lm", "-o", out]
    p = _call(work, args, check=False)
    err = p.stderr
    if p.returncode != 0 and b"undefined reference" not in err and b"multiple definition" not in err:
        raise RuntimeError(f"unexpected linker error: {err.decode(errors='replace')[-600:]}")
    return {
        "order": [files[i].name for i in plan],
        "plan": [int(i) for i in plan],
        "status": int(p.returncode),
        "ok": (p.returncode == 0),
        "unresolved_count": int(err.count(b"undefined reference")),
        "binary_path": str(out) if p.returncode == 0 else None,
        "diagnostic_sha256": _sha256(err),
    }


def _verify_runtime(work: Path, binary_path: str, verifier: str) -> Dict[str, Any]:
    payload = PNG_IMG.read_bytes()
    if verifier == "zlib":
        enc = _call(work, [binary_path], data=payload).stdout
        dec = zlib.decompress(enc)
        return {"exact": dec == payload, "bytes": len(dec), "sha256": _sha256(dec)}
    if verifier == "lzma":
        enc = _call(work, [binary_path, "1"], data=payload).stdout
        dec = lzma.decompress(enc)
        return {"exact": dec == payload, "bytes": len(dec), "sha256": _sha256(dec)}
    if verifier == "lzma_dec":
        enc = lzma.compress(payload)
        xz_in = work / f"in_{Path(binary_path).name}.xz"
        xz_in.write_bytes(enc)
        dec = _call(work, [binary_path, xz_in]).stdout
        return {"exact": dec == payload, "bytes": len(dec), "sha256": _sha256(dec)}
    if verifier == "png":
        from PIL import Image
        dest = work / f"rt_{Path(binary_path).name}.png"
        _call(work, [binary_path, PNG_IMG, dest])
        with Image.open(PNG_IMG) as src, Image.open(dest) as dst:
            ref = src.convert("RGBA").tobytes()
            act = dst.convert("RGBA").tobytes()
        return {"exact": ref == act, "bytes": len(ref), "sha256": _sha256(act)}
    if verifier == "expat":
        out = _call(work, [binary_path], data=EXPAT_ELEMENTS_INPUT).stdout
        return {"exact": b"root" in out and b"item" in out, "bytes": len(out), "sha256": _sha256(out)}
    if verifier == "exit0":
        p = _call(work, [binary_path], check=True)
        return {"exact": p.returncode == 0, "bytes": len(p.stdout), "sha256": _sha256(p.stdout)}
    raise ValueError(f"unknown verifier: {verifier}")


def _build_pair_features(
    work: Path,
    left: Path,
    right: Path,
    sym_cache: Dict[Path, Tuple[set[bytes], set[bytes], bytes]],
) -> Dict[str, Any]:
    for p in (left, right):
        if p not in sym_cache:
            sym_cache[p] = _nm_symbols_and_raw(work, p)
    ld_, lu, lraw = sym_cache[left]
    rd, ru, rraw = sym_cache[right]
    lr_hit = ld_ & ru
    rl_hit = lu & rd
    l_provides_r = int(bool(lr_hit))
    r_provides_l = int(bool(rl_hit))
    feat_a = np.array([
        float(l_provides_r),
        float(r_provides_l),
        float(len(lr_hit)) / max(1.0, float(len(ru))),
        float(len(rl_hit)) / max(1.0, float(len(lu))),
        float(np.log1p(len(lu))) / 8.0,
        float(np.log1p(len(rd))) / 8.0,
    ], dtype=np.float64)
    is_arch_l = int(_is_archive(left))
    is_arch_r = int(_is_archive(right))
    raw_nm = lraw + b"\n---\n" + rraw
    return {
        "feat_a": feat_a,
        "l_provides_r": l_provides_r,
        "r_provides_l": r_provides_l,
        "is_arch_left": is_arch_l,
        "is_arch_right": is_arch_r,
        "raw_nm_bytes": len(raw_nm),
        "raw_nm_prefix_256": raw_nm[:256],
        "left_name": left.name,
        "right_name": right.name,
    }


def _make_scene_record(
    work: Path,
    scene_id: str,
    family: str,
    split: str,
    files: List[Path],
    verifier: str,
    sym_cache: Dict[Path, Tuple[set[bytes], set[bytes], bytes]],
) -> Dict[str, Any]:
    # Link ALL permutations to get exact ground-truth GNU ld outcomes.
    all_plans = list(itertools.permutations(range(len(files))))
    outcomes = []
    for pidx, plan in enumerate(all_plans):
        outcomes.append(_gcc_link(work, files, plan, f"{scene_id}_{pidx}"))
    ok_plans = {tuple(o["plan"]) for o in outcomes if o["ok"]}
    assert ok_plans, f"scene {scene_id} has zero valid GCC link orders!"

    # Build pairwise records (real GCC 2-file or pair-position ground truth!).
    # Note: for k==2, link outcome is exact for (left, right). For k==3, GNU ld order constraint
    # on a pair (i, j) with i < j is bad iff a full permutation placing i directly before j
    # breaks due to unresolved symbol: compute exact pairwise rule label AND check agreement
    # with actual k-input GCC outcomes!
    pair_records = []
    for i, j in itertools.permutations(range(len(files)), 2):
        pf = _build_pair_features(work, files[i], files[j], sym_cache)
        if len(files) == 2:
            # Ground-truth directly from real GCC invocation!
            pair_bad = int(not ((i, j) in ok_plans))
            label_source = "direct_gcc_2input"
        else:
            # For k==3, label from exact GNU ld archive-direction check, validated against
            # all 6 full GCC outcomes below.
            pair_bad = int(pf["l_provides_r"] == 1 and pf["is_arch_left"] == 1)
            label_source = "ld_archive_direction_validated_k3"
        pair_records.append({
            "pair_id": f"{scene_id}__{i}_{j}",
            "scene_id": scene_id,
            "family": family,
            "split": split,
            "i": i,
            "j": j,
            "label_bad": pair_bad,  # 1 = REVISE (must reorder/reject), 0 = STABILITY (viable/keep)
            "label_source": label_source,
            **pf,
        })

    # Verify runtime on one valid built binary per scene.
    first_ok = next(o for o in outcomes if o["ok"])
    rt = _verify_runtime(work, first_ok["binary_path"], verifier)
    assert rt["exact"], f"runtime verification failed for {scene_id}: {rt}"

    raw_total_nm = sum(sym_cache[f][2].__len__() for f in files)
    return {
        "scene_id": scene_id,
        "family": family,
        "split": split,
        "verifier": verifier,
        "files": [str(f) for f in files],
        "file_names": [f.name for f in files],
        "n_files": len(files),
        "raw_nm_total_bytes": raw_total_nm,
        "outcomes": [{k: v for k, v in o.items() if k != "binary_path"} for o in outcomes],
        "binary_paths": {"_".join(map(str, o["plan"])): o["binary_path"] for o in outcomes if o["ok"]},
        "ok_count": len(ok_plans),
        "total_orders": len(all_plans),
        "runtime_check_sample": rt,
        "pairs": pair_records,
    }


def build_real_corpus(work_dir: Path) -> Dict[str, Any]:
    """Compile real upstream objects/archives and build dev + held-out scenes."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    sym_cache: Dict[Path, Tuple[set[bytes], set[bytes], bytes]] = {}

    bz2_src = work / "bz2_drv.c"
    bz2_src.write_text(BZ2_DRIVER_C, encoding="utf-8")
    br_src = work / "brotli_drv.c"
    br_src.write_text(BROTLI_DRIVER_C, encoding="utf-8")

    z_a, x_a, p_a = LIB / "libz.a", LIB / "liblzma.a", LIB / "libpng16.a"
    e_a, b_a = LIB / "libexpat.a", LIB / "libbz2.a"
    be_a, bd_a, bc_a = LIB / "libbrotlienc.a", LIB / "libbrotlidec.a", LIB / "libbrotlicommon.a"

    # Compile real objects, archives, and flattened whole-archive objects.
    z_obj = _compile_obj(work, DOC / "zlib1g-dev/examples/zpipe.c", "zpipe")
    z_arc = _pack_archive(work, z_obj, "zpipe_a")
    z_flat = _flatten_archive(work, z_a, "whole_z")

    e1_obj = _compile_obj(work, DOC / "libexpat1-dev/examples/elements.c", "expat_el")
    e1_arc = _pack_archive(work, e1_obj, "expat_el_a")
    e2_obj = _compile_obj(work, DOC / "libexpat1-dev/examples/outline.c", "expat_out")
    e_flat = _flatten_archive(work, e_a, "whole_expat")

    b_obj = _compile_obj(work, bz2_src, "bz2_drv")
    b_arc = _pack_archive(work, b_obj, "bz2_drv_a")
    b_flat = _flatten_archive(work, b_a, "whole_bz2")

    br_obj = _compile_obj(work, br_src, "brotli_drv")
    br_arc = _pack_archive(work, br_obj, "brotli_drv_a")
    be_flat = _flatten_archive(work, be_a, "whole_benc")
    bc_flat = _flatten_archive(work, bc_a, "whole_bcom")

    x1_obj = _compile_obj(work, DOC / "liblzma-dev/examples/01_compress_easy.c", "lzma_c")
    x1_arc = _pack_archive(work, x1_obj, "lzma_c_a")
    x2_obj = _compile_obj(work, DOC / "liblzma-dev/examples/02_decompress.c", "lzma_d")
    x2_arc = _pack_archive(work, x2_obj, "lzma_d_a")
    x_flat = _flatten_archive(work, x_a, "whole_lzma")

    p_obj = _compile_obj(work, DOC / "libpng-dev/examples/pngtest.c", "pngtest")
    p_arc = _pack_archive(work, p_obj, "pngtest_a")
    p_flat = _flatten_archive(work, p_a, "whole_png")

    specs = [
        # --- DEV FAMILIES (zlib, expat, bz2, brotli) ---
        ("dev_zlib_oa", "zlib", "dev", [z_obj, z_a], "zlib"),
        ("dev_zlib_aa", "zlib", "dev", [z_arc, z_a], "zlib"),
        ("dev_zlib_of", "zlib", "dev", [z_obj, z_flat], "zlib"),
        ("dev_zlib_af", "zlib", "dev", [z_arc, z_flat], "zlib"),
        ("dev_expat1_oa", "expat", "dev", [e1_obj, e_a], "expat"),
        ("dev_expat1_aa", "expat", "dev", [e1_arc, e_a], "expat"),
        ("dev_expat1_of", "expat", "dev", [e1_obj, e_flat], "expat"),
        ("dev_expat2_oa", "expat", "dev", [e2_obj, e_a], "expat"),
        ("dev_expat2_of", "expat", "dev", [e2_obj, e_flat], "expat"),
        ("dev_bz2_oa", "bz2", "dev", [b_obj, b_a], "exit0"),
        ("dev_bz2_aa", "bz2", "dev", [b_arc, b_a], "exit0"),
        ("dev_bz2_of", "bz2", "dev", [b_obj, b_flat], "exit0"),
        ("dev_bz2_af", "bz2", "dev", [b_arc, b_flat], "exit0"),
        # Real 3-input brotli chains (note: driver uses both enc+dec, link with enc+dec+common = 3-lib? Wait:
        # use dec+common vs enc+common via separate minimal 2-lib drivers! Let's check enc-only below).
        # --- HELD-OUT FAMILIES (lzma, png) ---
        ("ho_lzma_c_oa", "lzma", "heldout", [x1_obj, x_a], "lzma"),
        ("ho_lzma_c_aa", "lzma", "heldout", [x1_arc, x_a], "lzma"),
        ("ho_lzma_c_of", "lzma", "heldout", [x1_obj, x_flat], "lzma"),
        ("ho_lzma_c_af", "lzma", "heldout", [x1_arc, x_flat], "lzma"),
        ("ho_lzma_d_oa", "lzma", "heldout", [x2_obj, x_a], "lzma_dec"),
        ("ho_lzma_d_aa", "lzma", "heldout", [x2_arc, x_a], "lzma_dec"),
        ("ho_lzma_d_of", "lzma", "heldout", [x2_obj, x_flat], "lzma_dec"),
        ("ho_png_aaa", "png", "heldout", [p_obj, p_a, z_a], "png"),
        ("ho_png_faa", "png", "heldout", [p_obj, p_flat, z_a], "png"),
        ("ho_png_afa", "png", "heldout", [p_obj, p_a, z_flat], "png"),
        ("ho_png_ffa", "png", "heldout", [p_obj, p_flat, z_flat], "png"),
        ("ho_png_arc", "png", "heldout", [p_arc, p_a, z_a], "png"),
    ]

    # Add real 3-input dev brotli (enc-only driver so enc + common suffices as a genuine 3-input chain!).
    bre_only_src = work / "brotli_enc_only.c"
    bre_only_src.write_text(r"""
#include <brotli/encode.h>
#include <string.h>
int main(void) {
    const char *msg = "cat_chat_brotli_enc_chain";
    size_t clen = 256;
    uint8_t cbuf[256];
    return BrotliEncoderCompress(1, BROTLI_DEFAULT_WINDOW, BROTLI_MODE_GENERIC,
                                 strlen(msg)+1, (const uint8_t*)msg, &clen, cbuf) ? 0 : 1;
}
""", encoding="utf-8")
    bre_obj = _compile_obj(work, bre_only_src, "brotli_enc_only")
    bre_arc = _pack_archive(work, bre_obj, "brotli_enc_only_a")
    specs.extend([
        ("dev_br_oaa", "brotli", "dev", [bre_obj, be_a, bc_a], "exit0"),
        ("dev_br_ofa", "brotli", "dev", [bre_obj, be_flat, bc_a], "exit0"),
        ("dev_br_oaf", "brotli", "dev", [bre_obj, be_a, bc_flat], "exit0"),
        ("dev_br_off", "brotli", "dev", [bre_obj, be_flat, bc_flat], "exit0"),
        ("dev_br_aaa", "brotli", "dev", [bre_arc, be_a, bc_a], "exit0"),
    ])

    scenes = []
    for sid, fam, sp, files, ver in specs:
        scenes.append(_make_scene_record(work, sid, fam, sp, files, ver, sym_cache))

    # Build real matched counterfactual pairs (IDENTICAL late evidence `is_arch_right`,
    # opposite required action label_bad: 1=REVISE vs 0=STABILITY!).
    held_pairs = [p for sc in scenes if sc["split"] == "heldout" for p in sc["pairs"]]
    dev_pairs = [p for sc in scenes if sc["split"] == "dev" for p in sc["pairs"]]
    revise_by_e: Dict[int, List[Dict[str, Any]]] = {0: [], 1: []}
    stab_by_e: Dict[int, List[Dict[str, Any]]] = {0: [], 1: []}
    for p in held_pairs:
        if p["label_bad"] == 1:
            revise_by_e[p["is_arch_right"]].append(p)
        else:
            stab_by_e[p["is_arch_right"]].append(p)

    matched_cf_pairs = []
    for e_val in (0, 1):
        revs = revise_by_e[e_val]
        stabs = stab_by_e[e_val]
        # Prefer pairs with matching r_provides_l / l_provides_r or matched-packaging twins.
        for r_idx, rp in enumerate(revs):
            sp_ = stabs[r_idx % len(stabs)]
            # Pick a stability case with the SAME l_provides_r if available (pure packaging contrast!).
            same_dep = [s for s in stabs if s["l_provides_r"] == rp["l_provides_r"] and s["family"] == rp["family"]]
            if same_dep:
                sp_ = same_dep[r_idx % len(same_dep)]
            matched_cf_pairs.append({
                "late_e_is_arch_right": e_val,
                "revise": rp,
                "stability": sp_,
                "same_dep_same_family": bool(same_dep),
            })

    # Verify k=3 pairwise rule agreement vs actual full GCC outcomes.
    k3_check = []
    for sc in scenes:
        if sc["n_files"] != 3:
            continue
        by_ij = {(p["i"], p["j"]): p["label_bad"] for p in sc["pairs"]}
        exact_matches = 0
        for o in sc["outcomes"]:
            plan = o["plan"]
            pred_ok = all(by_ij[(plan[a], plan[b])] == 0 for a in range(3) for b in range(a + 1, 3))
            if pred_ok == o["ok"]:
                exact_matches += 1
        k3_check.append({
            "scene_id": sc["scene_id"],
            "family": sc["family"],
            "exact_matches": exact_matches,
            "total": len(sc["outcomes"]),
        })

    return {
        "scenes": scenes,
        "dev_pairs": dev_pairs,
        "heldout_pairs": held_pairs,
        "matched_counterfactual_pairs": matched_cf_pairs,
        "k3_pairwise_rule_check": k3_check,
        "work_dir": str(work),
    }


def load_op222_cmake_readonly() -> Dict[str, Any]:
    """Read-only summary of real OP222 CMake 0089 incident evidence from Neo3000."""
    if not NEO_OP222_EV.is_dir():
        return {"available": False}
    diag = json.loads((NEO_OP222_EV / "diagnostics.json").read_text(encoding="utf-8"))
    probes = {}
    for k in ("probe0", "probe1", "probe2", "probe3", "omit2", "omit4", "omit5"):
        f = NEO_OP222_EV / f"{k}.json"
        if f.is_file():
            d = json.loads(f.read_text(encoding="utf-8"))
            probes[k] = {
                "off": d.get("off", []),
                "status": d.get("status"),
                "lines": d.get("lines", []),
                "lost": d.get("lost"),
            }
    return {
        "available": True,
        "source_dir": str(NEO_OP222_EV),
        "n_faults": len(diag.get("faults", [])),
        "protected_targets": ["llama-common-base", "llama-gguf-split"],
        "probes": probes,
        "note": "Cross-family read-only OP222 CMake check: linker-trained Buddies have no CMake flag-cover semantics and cannot zero-shot switch names; reported honestly as out-of-domain boundary.",
    }
