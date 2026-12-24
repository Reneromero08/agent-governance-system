"""constellation_v5.py - Phase 8 Pillar 1: Sharded O(1)-RAM .holo Constellations & HTTP Range Streaming.

Spans one logical Merkle-sealed root manifest (`hfs5.constellation.v1`) across arbitrarily
many local `.holo` shard files OR remote HTTP-Range URLs:
  - `shard_drive_into_constellation()` / `build_constellation_from_shards()`
  - `HoloConstellation.open()` with `O(1)`-RAM `os.pread` / `HTTP Range` verified streaming
    of individual 4K-aligned tensors (`stream_tensor`) + `MADV_DONTNEED` eviction + `@H:<sha12>`
    content-addressed symbol routing across shards (`resolve_symbol`).
  - Distributed Holographic Erasure Shard Constellations (`build_erasure_constellation`,
    `recover_erasure_constellation`): separate physical shard `.holo` files with 100% bit-exact
    XOR recovery on 1-shard loss and graceful non-local holographic recovery on 50% shard loss.
"""
from __future__ import annotations

import json
import mmap
import os
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .holo_v5 import HoloDriveV5
from .records_v5 import HoloExtentV5, HoloIntegrityError
from .spec_v5 import (
    ALIGN_4K,
    ALIGN_64,
    BLOCK_CODEC_RAW,
    HFS5_TAMPER_DETECTED,
    canonical_json_bytes,
    decode_block_payload,
    resolve_compress_codec,
    sha256_hex,
)

CONSTELLATION_SLOT_GROUP = "__hfs5_constellation__"


def shard_drive_into_constellation(
    src_holo_path: Path,
    out_dir: Path,
    max_shard_bytes: int = 262_144,
    codec: str = "auto",
) -> Dict[str, Any]:
    """Split a source HFS5 drive's tensors across N physical `.holo` shard files + 1 root manifest."""
    t0 = time.perf_counter()
    p_src = Path(src_holo_path).resolve()
    d_out = Path(out_dir).resolve()
    d_out.mkdir(parents=True, exist_ok=True)
    use_codec = resolve_compress_codec(codec)

    drv, src_info = HoloDriveV5.mount(p_src, full_audit=True)
    try:
        tensor_names = [
            k for k in sorted(drv.tensors.keys()) if not k.startswith("__sys_index::")
        ]
        # Partition tensors greedily into shards respecting max_shard_bytes
        buckets: List[List[str]] = []
        cur_bucket: List[str] = []
        cur_bytes = 0
        limit = max(4096, int(max_shard_bytes))
        for tname in tensor_names:
            sz = int(drv.tensors[tname].nbytes)
            if cur_bucket and (cur_bytes + sz > limit):
                buckets.append(cur_bucket)
                cur_bucket = []
                cur_bytes = 0
            cur_bucket.append(tname)
            cur_bytes += sz
        if cur_bucket:
            buckets.append(cur_bucket)

        shard_paths: List[Path] = []
        for idx, bnames in enumerate(buckets):
            sp = d_out / f"shard_{idx:03d}.holo"
            sdrv = HoloDriveV5.create(
                sp,
                tenant_id=drv.tenant_id,
                branch=f"shard_{idx:03d}",
                note=f"constellation shard {idx}",
                compress_codec=use_codec,
            )
            try:
                for tname in bnames:
                    td = drv.tensors[tname]
                    arr = drv.get_tensor_numpy(tname, verify=True, zero_copy=False)
                    sdrv.put_tensor(
                        tname,
                        arr,
                        group=td.group,
                        compress=(td.block_ref.codec != BLOCK_CODEC_RAW),
                        alignment=td.block_ref.alignment,
                        meta=dict(td.meta),
                    )
                sdrv.commit(note=f"commit shard {idx:03d} ({len(bnames)} tensors)")
            finally:
                sdrv.close()
            shard_paths.append(sp)
    finally:
        drv.close()

    root_path = d_out / "constellation_root.holo"
    res = build_constellation_from_shards(
        shard_paths,
        root_path,
        source_super_root_sha256=src_info["super_root_sha256"],
        codec=codec,
    )
    res["shard_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return res


def build_constellation_from_shards(
    shard_paths: Sequence[Path],
    out_manifest_holo: Path,
    source_super_root_sha256: Optional[str] = None,
    codec: str = "auto",
) -> Dict[str, Any]:
    """Bind N verified `.holo` v5 shard files into one tiny Merkle-sealed constellation root."""
    p_out = Path(out_manifest_holo).resolve()
    p_out.parent.mkdir(parents=True, exist_ok=True)
    shards_meta: List[Dict[str, Any]] = []
    tensors_route: Dict[str, Dict[str, Any]] = {}
    symbols_route: Dict[str, str] = {}

    for idx, sp_raw in enumerate(shard_paths):
        sp = Path(sp_raw).resolve()
        sdrv, sinfo = HoloDriveV5.mount(sp, full_audit=True)
        try:
            extents = sdrv.export_verified_extents(verify=True)
            rel_name = sp.name
            shards_meta.append({
                "shard_index": idx,
                "filename": rel_name,
                "file_bytes": int(sp.stat().st_size),
                "super_root_sha256": sinfo["super_root_sha256"],
                "n_tensors": len(extents),
            })
            for tname, ext in sorted(extents.items()):
                if tname in tensors_route:
                    raise ValueError(f"Duplicate tensor '{tname}' across constellation shards")
                rec = ext.to_dict()
                rec["shard_index"] = idx
                rec["shard_filename"] = rel_name
                # Strip host-absolute path so constellation manifests are portable across HTTP/machines!
                rec["path"] = rel_name
                tensors_route[tname] = rec
                sym = f"@H:{ext.sha256[:12]}"
                if sym not in symbols_route:
                    symbols_route[sym] = tname
        finally:
            sdrv.close()

    manifest = {
        "schema": "hfs5.constellation.v1",
        "source_super_root_sha256": source_super_root_sha256 or "",
        "n_shards": len(shards_meta),
        "n_tensors": len(tensors_route),
        "shards": shards_meta,
        "tensors": tensors_route,
        "symbols": symbols_route,
    }
    mdrv = HoloDriveV5.create(
        p_out,
        branch="constellation_root",
        note="HFS5 sharded constellation root manifest",
        compress_codec=resolve_compress_codec(codec),
    )
    try:
        mdrv.put_slot(
            CONSTELLATION_SLOT_GROUP,
            "manifest_json",
            canonical_json_bytes(manifest),
            compress=True,
        )
        cinfo = mdrv.commit(note=f"seal constellation ({len(shards_meta)} shards, {len(tensors_route)} tensors)")
    finally:
        mdrv.close()

    return {
        "ok": True,
        "manifest_path": str(p_out),
        "manifest_bytes": int(p_out.stat().st_size),
        "constellation_super_root_sha256": cinfo["super_root_sha256"],
        "n_shards": len(shards_meta),
        "n_tensors": len(tensors_route),
        "shard_files": [s["filename"] for s in shards_meta],
    }


class HoloConstellation:
    """O(1)-RAM virtual mount over sharded local or HTTP-Range `.holo` v5 constellations."""

    def __init__(
        self,
        manifest_path: Path,
        manifest: Dict[str, Any],
        root_super_root_sha256: str,
        shard_dir: Optional[Path] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest = manifest
        self.root_super_root_sha256 = root_super_root_sha256
        self.shard_dir = Path(shard_dir).resolve() if shard_dir is not None else self.manifest_path.parent
        self.base_url = base_url.rstrip("/") if base_url else None
        self.bytes_streamed_total = 0
        self.range_requests_total = 0

    @classmethod
    def open(
        cls,
        manifest_holo_path: Path,
        shard_dir: Optional[Path] = None,
        base_url: Optional[str] = None,
    ) -> "HoloConstellation":
        p = Path(manifest_holo_path).resolve()
        drv, info = HoloDriveV5.mount(p, full_audit=True)
        try:
            raw = drv.get_slot(CONSTELLATION_SLOT_GROUP, "manifest_json")
            if raw is None:
                raise HoloIntegrityError("File is not an HFS5 constellation manifest")
            man = json.loads(raw.decode("ascii"))
            if man.get("schema") != "hfs5.constellation.v1":
                raise HoloIntegrityError(f"Unsupported constellation schema: {man.get('schema')}")
        finally:
            drv.close()
        return cls(
            manifest_path=p,
            manifest=man,
            root_super_root_sha256=info["super_root_sha256"],
            shard_dir=shard_dir,
            base_url=base_url,
        )

    @property
    def tensor_names(self) -> List[str]:
        return sorted(self.manifest["tensors"].keys())

    def get_extent(self, name: str) -> HoloExtentV5:
        rec = self.manifest["tensors"][name]
        d = dict(rec)
        if self.base_url:
            d["path"] = f"{self.base_url}/{rec['shard_filename']}"
        else:
            d["path"] = str(self.shard_dir / rec["shard_filename"])
        return HoloExtentV5.from_dict(d)

    def _read_exact_range(self, shard_filename: str, offset: int, length: int, use_madvise: bool = True) -> bytes:
        if self.base_url:
            url = f"{self.base_url}/{shard_filename}"
            req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{offset + length - 1}"})
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                if resp.status not in (200, 206):
                    raise IOError(f"HTTP range fetch failed with status {resp.status} for {url}")
                data = resp.read()
                if resp.status == 200:
                    data = data[offset : offset + length]
            self.range_requests_total += 1
            self.bytes_streamed_total += len(data)
            return data

        sp = self.shard_dir / shard_filename
        if use_madvise and hasattr(mmap, "MADV_DONTNEED") and length >= 4096 and (offset % ALIGN_4K) == 0:
            with open(sp, "rb") as fp:
                mm = mmap.mmap(fp.fileno(), length, access=mmap.ACCESS_READ, offset=offset)
                try:
                    data = bytes(mm)
                    try:
                        mm.madvise(mmap.MADV_DONTNEED)
                    except OSError:
                        pass
                finally:
                    mm.close()
        else:
            fd = os.open(str(sp), os.O_RDONLY)
            try:
                data = os.pread(fd, length, offset)
            finally:
                os.close(fd)
        self.range_requests_total += 1
        self.bytes_streamed_total += len(data)
        return data

    def stream_tensor(self, name: str, verify: bool = True) -> np.ndarray:
        """O(1)-RAM verified streaming of one tensor directly from its owning shard (local or HTTP)."""
        rec = self.manifest["tensors"][name]
        stored_len = int(rec["stored_len"])
        raw_len = int(rec["raw_len"])
        offset = int(rec["file_offset"])
        codec = int(rec["codec"])
        expected_sha = str(rec["sha256"])

        payload = self._read_exact_range(rec["shard_filename"], offset, stored_len)
        if len(payload) != stored_len:
            raise HoloIntegrityError(
                f"Short range read for '{name}': got {len(payload)} expected {stored_len}",
                rc=HFS5_TAMPER_DETECTED,
            )
        raw = payload if codec == BLOCK_CODEC_RAW else decode_block_payload(payload, codec, raw_len)
        if verify:
            actual_sha = sha256_hex(raw)
            if actual_sha != expected_sha:
                raise HoloIntegrityError(
                    f"Constellation SHA-256 tamper detected on '{name}' in {rec['shard_filename']}",
                    rc=HFS5_TAMPER_DETECTED,
                )
        dt = np.dtype(rec["dtype"])
        shape = tuple(int(x) for x in rec["shape"])
        return np.frombuffer(raw, dtype=dt).reshape(shape).copy()

    def resolve_symbol(self, pointer: str, verify: bool = True) -> Tuple[str, np.ndarray]:
        """Resolve an `@H:<sha12>` symbol across all shards via O(1) range streaming."""
        sym = str(pointer).strip()
        if sym not in self.manifest["symbols"]:
            raise KeyError(f"Constellation symbol not found: {pointer}")
        tname = self.manifest["symbols"][sym]
        return tname, self.stream_tensor(tname, verify=verify)


# ---------------------------------------------------------------------------
# Distributed Holographic Erasure Shard Constellation (Multi-File Resilience)
# ---------------------------------------------------------------------------

def build_erasure_constellation(
    name: str,
    signal: np.ndarray,
    out_dir: Path,
    n_data_shards: int = 4,
    diffuser_seed: int = 20261224,
    codec: str = "auto",
) -> Dict[str, Any]:
    """Distribute a diffused complex holographic plate across N+1 physical `.holo` shard files."""
    from .optics_v5 import _diffuser_phase

    d_out = Path(out_dir).resolve()
    d_out.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(signal)
    if arr.ndim not in (1, 2):
        raise ValueError("build_erasure_constellation expects a 1D or 2D array")
    n_shards = max(2, int(n_data_shards))

    diff = _diffuser_phase(arr.shape, diffuser_seed)
    sig_c = arr.astype(np.complex64, copy=False)
    plate = (
        np.fft.fft2(sig_c * diff, norm="ortho") if sig_c.ndim == 2 else np.fft.fft(sig_c * diff, norm="ortho")
    ).astype(np.complex64)
    flat = np.ascontiguousarray(plate.ravel())
    chunk_len = (flat.size + n_shards - 1) // n_shards
    padded = np.zeros(chunk_len * n_shards, dtype=np.complex64)
    padded[: flat.size] = flat
    shards_c = [padded[i * chunk_len : (i + 1) * chunk_len].copy() for i in range(n_shards)]

    # Exact byte-level XOR parity shard across all N data shards
    parity_u8 = np.zeros(chunk_len * 8, dtype=np.uint8)
    for sc in shards_c:
        parity_u8 ^= np.frombuffer(sc.tobytes(order="C"), dtype=np.uint8)

    use_codec = resolve_compress_codec(codec)
    shard_entries: List[Dict[str, Any]] = []
    for i, sc in enumerate(shards_c):
        sp = d_out / f"{name}_data_{i:02d}.holo"
        sd = HoloDriveV5.create(sp, branch="holo_erasure_data", note=f"erasure shard {i}", compress_codec=use_codec)
        try:
            td = sd.put_tensor("shard", sc, group="erasure", compress=False, alignment=ALIGN_4K)
            cinfo = sd.commit(note=f"commit data shard {i}")
        finally:
            sd.close()
        shard_entries.append({
            "index": i,
            "filename": sp.name,
            "sha256": td.block_ref.sha256,
            "super_root_sha256": cinfo["super_root_sha256"],
        })

    pp = d_out / f"{name}_parity.holo"
    pd = HoloDriveV5.create(pp, branch="holo_erasure_parity", note="erasure parity shard", compress_codec=use_codec)
    try:
        ptd = pd.put_tensor("parity_u8", parity_u8, group="erasure", compress=False, alignment=ALIGN_4K)
        pinfo = pd.commit(note="commit parity shard")
    finally:
        pd.close()

    meta = {
        "schema": "hfs5.erasure_constellation.v1",
        "name": str(name),
        "shape": list(arr.shape),
        "flat_len": int(flat.size),
        "chunk_len": int(chunk_len),
        "n_data_shards": n_shards,
        "is_complex": bool(np.iscomplexobj(arr)),
        "diffuser_seed": int(diffuser_seed),
        "plate_sha256": sha256_hex(flat.tobytes(order="C")),
        "data_shards": shard_entries,
        "parity_shard": {
            "filename": pp.name,
            "sha256": ptd.block_ref.sha256,
            "super_root_sha256": pinfo["super_root_sha256"],
        },
    }
    root_p = d_out / f"{name}_erasure_root.holo"
    rd = HoloDriveV5.create(root_p, branch="erasure_root", note="erasure constellation root", compress_codec=use_codec)
    try:
        rd.put_slot(CONSTELLATION_SLOT_GROUP, "erasure_manifest", canonical_json_bytes(meta), compress=True)
        rinfo = rd.commit(note="seal erasure constellation root")
    finally:
        rd.close()
    return {
        "ok": True,
        "root_path": str(root_p),
        "super_root_sha256": rinfo["super_root_sha256"],
        "n_data_shards": n_shards,
        "plate_sha256": meta["plate_sha256"],
    }


def recover_erasure_constellation(
    root_manifest_holo: Path,
    shard_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Recover signal from surviving physical `.holo` shard files (missing/corrupt files tolerated!)."""
    from .optics_v5 import _diffuser_phase

    rp = Path(root_manifest_holo).resolve()
    sdir = Path(shard_dir).resolve() if shard_dir is not None else rp.parent
    rd, _ = HoloDriveV5.mount(rp, full_audit=True)
    try:
        raw_m = rd.get_slot(CONSTELLATION_SLOT_GROUP, "erasure_manifest")
        if raw_m is None:
            raise HoloIntegrityError("Missing erasure_manifest in root drive")
        meta = json.loads(raw_m.decode("ascii"))
    finally:
        rd.close()

    n_shards = int(meta["n_data_shards"])
    chunk_len = int(meta["chunk_len"])
    flat_len = int(meta["flat_len"])
    shape = tuple(int(x) for x in meta["shape"])

    loaded: Dict[int, np.ndarray] = {}
    missing: List[int] = []
    for entry in meta["data_shards"]:
        idx = int(entry["index"])
        sp = sdir / entry["filename"]
        if not sp.exists():
            missing.append(idx)
            continue
        try:
            sd, sinfo = HoloDriveV5.mount(sp, full_audit=True)
            try:
                if sinfo["super_root_sha256"] != entry["super_root_sha256"]:
                    missing.append(idx)
                    continue
                arr = sd.get_tensor_numpy("shard", verify=True, zero_copy=False)
                loaded[idx] = arr
            finally:
                sd.close()
        except Exception:
            missing.append(idx)

    mode = "full_intact"
    if len(missing) == 1:
        pp = sdir / meta["parity_shard"]["filename"]
        if pp.exists():
            try:
                pd, pinfo = HoloDriveV5.mount(pp, full_audit=True)
                try:
                    if pinfo["super_root_sha256"] == meta["parity_shard"]["super_root_sha256"]:
                        par = pd.get_tensor_numpy("parity_u8", verify=True, zero_copy=False).copy()
                        for sc in loaded.values():
                            par ^= np.frombuffer(sc.tobytes(order="C"), dtype=np.uint8)
                        loaded[missing[0]] = np.frombuffer(par.tobytes(), dtype=np.complex64).copy()
                        missing = []
                        mode = "exact_xor_parity_recovered"
                finally:
                    pd.close()
            except Exception:
                pass

    if missing:
        mode = "holographic_graceful_degradation"
        surviving = n_shards - len(missing)
        if surviving <= 0:
            raise HoloIntegrityError("Zero surviving holographic shards available")
        scale = np.complex64(float(n_shards) / float(surviving))
        padded = np.zeros(chunk_len * n_shards, dtype=np.complex64)
        for i in range(n_shards):
            if i in loaded:
                padded[i * chunk_len : (i + 1) * chunk_len] = loaded[i] * scale
    else:
        padded = np.zeros(chunk_len * n_shards, dtype=np.complex64)
        for i in range(n_shards):
            padded[i * chunk_len : (i + 1) * chunk_len] = loaded[i]

    flat_rec = padded[:flat_len]
    plate_exact = (sha256_hex(flat_rec.tobytes(order="C")) == meta["plate_sha256"])
    plate = flat_rec.reshape(shape)
    diff = _diffuser_phase(shape, int(meta["diffuser_seed"]))
    rec_c = (np.fft.ifft2(plate, norm="ortho") if len(shape) == 2 else np.fft.ifft(plate, norm="ortho")) * np.conj(diff)
    rec = rec_c.astype(np.complex64) if meta["is_complex"] else np.real(rec_c).astype(np.float32)

    return rec, {
        "ok": True,
        "recovery_mode": mode,
        "surviving_data_shards": n_shards - len(missing),
        "total_data_shards": n_shards,
        "missing_indices": missing,
        "plate_sha256_exact": plate_exact,
    }
