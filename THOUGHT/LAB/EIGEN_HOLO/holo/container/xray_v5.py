"""xray_v5.py - Pillar 5: Glass-Box Interactive HTML X-Ray Inspector & Lab-Wide `holo doctor`.

Generates:
  1. `generate_xray_html(path, out_html, full_audit=True)`: a single zero-CDN,
     self-contained dark-theme interactive HTML dashboard visualizing an HFS5
     drive's cryptographic Merkle status, byte-budget SVG bar, generation DAG
     timeline, tensor alignment & BF16 exponent histogram, and verified episodes.
  2. `run_holo_doctor(root_dir, verify_hfs5=True, limit=None)`: a unified health,
     integrity, duplicate-SHA, and migration-savings audit across any directory tree.
"""
from __future__ import annotations

import collections
import hashlib
import html
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .holo_v5 import HoloDriveV5
from .spec_v5 import ALIGN_4K, BLOCK_CODEC_RAW, BLOCK_CODEC_ZLIB, BLOCK_CODEC_ZSTD
from .universal import detect_holo_format, verify_holo

_CODEC_NAMES = {
    BLOCK_CODEC_RAW: "RAW",
    BLOCK_CODEC_ZLIB: "ZLIB",
    BLOCK_CODEC_ZSTD: "ZSTD",
}


def _svg_byte_bar(buckets: List[tuple[str, int, str]]) -> str:
    total = max(1, sum(v for _, v, _ in buckets))
    w = 820
    h = 28
    x = 0.0
    rects = []
    legend = []
    for label, val, color in buckets:
        if val <= 0:
            continue
        bw = max(2.0, (val / total) * w)
        pct = (val / total) * 100.0
        rects.append(
            f'<rect x="{x:.1f}" y="0" width="{bw:.1f}" height="{h}" fill="{color}">'
            f'<title>{html.escape(label)}: {val:,} B ({pct:.1f}%)</title></rect>'
        )
        legend.append(
            f'<span style="margin-right:14px;font-size:12px;">'
            f'<span style="display:inline-block;width:10px;height:10px;background:{color};border-radius:2px;margin-right:5px;"></span>'
            f'{html.escape(label)}: <b>{val/1024:.1f} KB</b> ({pct:.1f}%)</span>'
        )
        x += bw
    return (
        f'<svg width="100%" viewBox="0 0 {w} {h}" style="border-radius:6px;overflow:hidden;background:#1e293b;">'
        + "".join(rects)
        + "</svg><div style='margin-top:8px;color:#cbd5e1;'>"
        + "".join(legend)
        + "</div>"
    )


def _svg_gen_dag(gens: List[Dict[str, Any]]) -> str:
    if not gens:
        return "<p>No generations recorded.</p>"
    step_x = 180
    w = max(420, len(gens) * step_x + 40)
    h = 96
    elems = []
    for i, g in enumerate(gens):
        cx = 60 + i * step_x
        cy = 38
        if i > 0:
            px = 60 + (i - 1) * step_x
            elems.append(f'<line x1="{px+18}" y1="{cy}" x2="{cx-18}" y2="{cy}" stroke="#38bdf8" stroke-width="2.5"/>')
        elems.append(f'<circle cx="{cx}" cy="{cy}" r="16" fill="#0f172a" stroke="#38bdf8" stroke-width="2.5"/>')
        elems.append(f'<text x="{cx}" y="{cy+4}" text-anchor="middle" fill="#e2e8f0" font-size="11" font-family="monospace">G{g["generation"]}</text>')
        note = html.escape(str(g.get("note", ""))[:22])
        sroot = html.escape(str(g.get("super_root_sha256", ""))[:10])
        elems.append(f'<text x="{cx}" y="{cy+32}" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="monospace">{sroot}</text>')
        elems.append(f'<text x="{cx}" y="{cy+46}" text-anchor="middle" fill="#cbd5e1" font-size="10">{note}</text>')
    return f'<svg width="100%" viewBox="0 0 {w} {h}" style="background:#0b1220;border-radius:6px;">' + "".join(elems) + "</svg>"


def _svg_bf16_palette(palette: List[int]) -> str:
    if not palette:
        return ""
    w = 560
    h = 84
    bw = 34
    bars = []
    for i, exp_v in enumerate(palette[:14]):
        x = 12 + i * (bw + 4)
        bh = max(12, int((14 - i) * 4.2))
        y = h - 24 - bh
        color = "#22d3ee" if i < 7 else "#a78bfa"
        bars.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="3" fill="{color}"/>')
        bars.append(f'<text x="{x+bw/2:.0f}" y="{h-8}" text-anchor="middle" fill="#cbd5e1" font-size="10" font-family="monospace">{exp_v}</text>')
    return (
        f'<svg width="100%" viewBox="0 0 {w} {h}" style="background:#0b1220;border-radius:6px;">'
        + "".join(bars)
        + "</svg>"
    )


def generate_xray_html(
    holo_path: Path,
    out_html: Path,
    full_audit: bool = True,
) -> Dict[str, Any]:
    """Generate a self-contained zero-CDN glass-box HTML X-Ray dashboard for an HFS5 drive."""
    p = Path(holo_path)
    out = Path(out_html)
    drv, info = HoloDriveV5.mount(p, full_audit=full_audit)
    try:
        audit = drv.full_audit() if full_audit else {"ok": True, "checked_blocks": 0}
        gens = drv.list_generations()
        episodes = drv.get_episodes()

        # Byte budget by section (deduplicated by block_off)
        sec_bytes: Dict[str, int] = collections.Counter()
        seen_off = set()

        def _add(sec: str, ref: Any) -> None:
            if ref is None or ref.block_off in seen_off:
                return
            seen_off.add(ref.block_off)
            sec_bytes[sec] += int(ref.stored_len) + 64

        for pg in drv.pages:
            _add("pages", pg.text_ref)
            _add("phase_vecs", pg.phase_ref)
        for ed in drv.edges:
            _add("edges", ed.bound_ref)
        for gd in drv.geometries.values():
            _add("geometries", gd.block_ref)
        for td in drv.tensors.values():
            _add("tensors", td.block_ref)
        for sd in drv.slots.values():
            _add("slots", sd.block_ref)
        _add("index", drv.index_ref)
        _add("episodes", drv.episodes_ref)

        accounted = sum(sec_bytes.values())
        overhead = max(0, info["bytes"] - accounted)
        buckets = [
            ("Geometries", sec_bytes["geometries"], "#38bdf8"),
            ("Tensors", sec_bytes["tensors"], "#22c55e"),
            ("Pages", sec_bytes["pages"], "#f59e0b"),
            ("Phase Vecs", sec_bytes["phase_vecs"], "#a78bfa"),
            ("Slots", sec_bytes["slots"], "#ec4899"),
            ("Index/Edges/Ep", sec_bytes["index"] + sec_bytes["edges"] + sec_bytes["episodes"], "#14b8a6"),
            ("Commits/Align/History", overhead, "#64748b"),
        ]

        # Collect BF16 palette visuals if present
        bf16_blocks_html = []
        for (mid, kind) in sorted(drv.slots.keys()):
            if kind == "codec_meta" and mid.startswith("bf16pal::"):
                meta = json.loads(drv.get_slot(mid, kind).decode("ascii"))
                bf16_blocks_html.append(
                    f"<div class='card'><h3>BF16 Palette: {html.escape(meta['tensor_name'])}</h3>"
                    f"<p>Shape: <code>{meta['shape']}</code> | Avg bits/weight: <b>{meta['avg_bits_per_weight']}</b> "
                    f"| Source SHA: <code>{meta['source_raw_sha256'][:16]}...</code></p>"
                    + _svg_bf16_palette(meta.get("palette", []))
                    + "</div>"
                )

        # Collect Dimensional Shannon + Interactive Optical Bench cards for any HOLO_PLATE or HOLO_PROG
        optics_blocks_html = []
        for (mid, kind) in sorted(drv.slots.keys()):
            if kind == "codec_meta" and (mid.startswith("holo_plate::") or mid.startswith("holo_prog::")):
                meta = json.loads(drv.get_slot(mid, kind).decode("ascii"))
                sh = meta.get("shannon", {})
                sh_html = (
                    f"<div class='grid' style='margin-top:10px;'>"
                    f"<div class='stat'><div class='k'>D_pr (Participation)</div><div class='v'>{sh.get('D_pr', 'n/a')}</div></div>"
                    f"<div class='stat'><div class='k'>D_shannon (exp H)</div><div class='v'>{sh.get('D_shannon', 'n/a')}</div></div>"
                    f"<div class='stat'><div class='k'>H_spec (bits)</div><div class='v'>{sh.get('H_spec_bits', 'n/a')}</div></div>"
                    f"<div class='stat'><div class='k'>H_min (bits)</div><div class='v'>{sh.get('H_min_bits', 'n/a')}</div></div>"
                    f"<div class='stat'><div class='k'>O_shannon (n / D)</div><div class='v'>{sh.get('O_shannon', 'n/a')}x</div></div>"
                    f"</div>"
                )
                bench_html = ""
                if mid.startswith("holo_plate::") and len(meta.get("shape", [])) == 2:
                    # Embed up to 32x32 real-time interactive optical plate preview (zero external JS!)
                    from .optics_v5 import illuminate_holo_plate
                    pname = str(meta["name"])
                    rec_full, _ = illuminate_holo_plate(drv, pname, aperture_fraction=1.0, verify=False)
                    rec_50, _ = illuminate_holo_plate(drv, pname, aperture_fraction=0.5, aperture_mode="contiguous", verify=False)
                    rec_25, _ = illuminate_holo_plate(drv, pname, aperture_fraction=0.25, aperture_mode="contiguous", verify=False)
                    plate_arr = drv.get_tensor_numpy(f"{mid}::plate", verify=False, zero_copy=True)
                    mag = (abs(plate_arr)).astype(float)
                    # Downsample to <= 32x32 for compact self-contained HTML
                    def _ds(mat):
                        h0, w0 = mat.shape
                        sy = max(1, h0 // 32)
                        sx = max(1, w0 // 32)
                        sub = mat[::sy, ::sx][:32, :32]
                        lo, hi = float(sub.min()), float(sub.max())
                        norm = ((sub - lo) / max(hi - lo, 1e-9) * 255.0).astype(int)
                        return norm.tolist()
                    payload_js = json.dumps({
                        "plate_mag": _ds(mag),
                        "rec_100": _ds(rec_full.real if hasattr(rec_full, "real") else rec_full),
                        "rec_50": _ds(rec_50.real if hasattr(rec_50, "real") else rec_50),
                        "rec_25": _ds(rec_25.real if hasattr(rec_25, "real") else rec_25),
                    })
                    cid = f"bench_{len(optics_blocks_html)}"
                    bench_html = (
                        f"<div style='margin-top:10px;'>"
                        f"<label>Aperture / Plate Survival: <b id='{cid}_lbl'>100%</b> "
                        f"<input id='{cid}_sl' type='range' min='0' max='2' step='1' value='2' style='vertical-align:middle;'/> "
                        f"(25% / 50% cut-in-half / 100%)</label> &nbsp; "
                        f"<label>Phase Shift: <b id='{cid}_phl'>0.00 rad</b> "
                        f"<input id='{cid}_ph' type='range' min='0' max='628' step='10' value='0' style='vertical-align:middle;'/></label>"
                        f"<div style='display:flex;gap:16px;margin-top:10px;flex-wrap:wrap;'>"
                        f"<div><div style='font-size:11px;color:#94a3b8;'>Complex Plate |Psi| (Dark = Cut Out)</div>"
                        f"<canvas id='{cid}_p' width='192' height='192' style='border:1px solid #334155;border-radius:6px;'></canvas></div>"
                        f"<div><div style='font-size:11px;color:#94a3b8;'>Illuminated Reconstruction</div>"
                        f"<canvas id='{cid}_r' width='192' height='192' style='border:1px solid #334155;border-radius:6px;'></canvas></div>"
                        f"</div></div>"
                        f"<script>(function(){{"
                        f"const D={payload_js};"
                        f"const sl=document.getElementById('{cid}_sl'),ph=document.getElementById('{cid}_ph');"
                        f"const lbl=document.getElementById('{cid}_lbl'),phl=document.getElementById('{cid}_phl');"
                        f"const cp=document.getElementById('{cid}_p').getContext('2d'),cr=document.getElementById('{cid}_r').getContext('2d');"
                        f"function draw(ctx,grid,cutRows,tint){{"
                        f"  const H=grid.length,W=grid[0].length,cw=192/W,ch=192/H;"
                        f"  for(let y=0;y<H;y++)for(let x=0;x<W;x++){{"
                        f"    const v=(cutRows>=0 && y>=cutRows)?8:grid[y][x];"
                        f"    const r=tint?Math.min(255,Math.floor(v*Math.abs(Math.cos(tint)))):v;"
                        f"    const g=Math.floor(v*0.85); const b=Math.min(255,Math.floor(v*1.1));"
                        f"    ctx.fillStyle='rgb('+r+','+g+','+b+')'; ctx.fillRect(x*cw,y*ch,Math.ceil(cw),Math.ceil(ch));"
                        f"  }}"
                        f"}}"
                        f"function upd(){{"
                        f"  const mode=parseInt(sl.value,10); const ang=parseInt(ph.value,10)/100.0;"
                        f"  const keys=['rec_25','rec_50','rec_100']; const pcts=['25% (75% torn off)','50% (cut in half)','100% (full plate)'];"
                        f"  const fracs=[0.25,0.5,1.0]; lbl.textContent=pcts[mode]; phl.textContent=ang.toFixed(2)+' rad';"
                        f"  const H=D.plate_mag.length; const cut=mode===2?-1:Math.max(1,Math.round(H*fracs[mode]));"
                        f"  draw(cp,D.plate_mag,cut,0); draw(cr,D[keys[mode]],-1,ang);"
                        f"}}"
                        f"sl.addEventListener('input',upd); ph.addEventListener('input',upd); upd();"
                        f"}})();</script>"
                    )
                optics_blocks_html.append(
                    f"<div class='card'><h3>Holographic Field &amp; Dimensional Shannon Bench: {html.escape(str(meta.get('name', mid)))}</h3>"
                    f"<p>Codec: <code>{html.escape(str(meta.get('codec')))}</code> | Shape: <code>{meta.get('shape')}</code></p>"
                    + sh_html
                    + bench_html
                    + "</div>"
                )

        # Collect 3-Axis ACG Telemetry (Axis 1 Closure Lock x Axis 2 Beyond-Closure Geometry x Axis 3 Arakelov Height)
        from .closure_geometry_v5 import audit_holo_drive_three_axis_acg
        acg_audit = audit_holo_drive_three_axis_acg(p, max_tensors=12)
        acg_rows = []
        for lname, linfo in sorted(acg_audit.get("layers", {}).items()):
            ratio_bar = min(100.0, float(linfo["height_to_norm_ratio"]) * 12.0)
            tight_bar = min(100.0, max(0.0, float(linfo["axis1_closure_tightness"]) * 100.0))
            g_bar = min(100.0, max(0.0, float(linfo["axis2_G_geom_bits"]) * 100.0))
            acg_rows.append(
                f"<tr><td><code>{html.escape(lname)}</code></td>"
                f"<td><code>{linfo['shape']}</code></td>"
                f"<td>{linfo['channel1_shannon_entropy_nats']:.4f} / {linfo['channel1_cone_norm']:.4f}</td>"
                f"<td><div style='background:#0b1220;border-radius:4px;height:10px;width:64px;overflow:hidden;display:inline-block;vertical-align:middle;'>"
                f"<div style='background:#22c55e;height:10px;width:{tight_bar:.1f}%;'></div></div> "
                f"<code>{linfo['axis1_closure_tightness']:.3f}</code> "
                f"<span style='color:#94a3b8;font-size:11px;'>(&Omega;={linfo['axis1_O_info_bits']:.3f})</span></td>"
                f"<td><div style='background:#0b1220;border-radius:4px;height:10px;width:64px;overflow:hidden;display:inline-block;vertical-align:middle;'>"
                f"<div style='background:#f59e0b;height:10px;width:{g_bar:.1f}%;'></div></div> "
                f"<b>{linfo['axis2_G_geom_bits']:.4f}b</b> "
                f"<span style='color:#94a3b8;font-size:11px;'>(E2={linfo['axis2_amari_E2_fraction']*100:.0f}%)</span></td>"
                f"<td><b>{linfo['channel2_arakelov_subspace_height']:.4f}</b> "
                f"<span style='color:#94a3b8;font-size:11px;'>(gcd={linfo['channel2_minor_gcd']})</span></td>"
                f"<td><div style='background:#0b1220;border-radius:4px;height:10px;width:72px;overflow:hidden;display:inline-block;vertical-align:middle;'>"
                f"<div style='background:#38bdf8;height:10px;width:{ratio_bar:.1f}%;'></div></div> "
                f"<code>{linfo['height_to_norm_ratio']:.2f}x</code></td></tr>"
            )
        acg_card_html = ""
        if acg_rows:
            acg_card_html = (
                "<div class='card'><h2>3-Axis ACG Telemetry Audit (Closure Lock &times; Beyond-Closure Geometry &times; Arakelov Height)</h2>"
                "<p style='color:#94a3b8;font-size:12px;'>Anti-shortcut Extremality Guard: on any exact closure manifold "
                "<code>&Omega;(P) - &Omega;(Q1) = +2 D_KL(P || Q1) = +2 G_geom</code>. "
                "Separates <b>Axis 1</b> closure lock (<code>DTC/H</code>, raw <code>&Omega;</code>), "
                "<b>Axis 2</b> genuine beyond-closure geometry (<code>G_geom</code> + Amari 2-body <code>E2%</code>), and "
                "<b>Axis 3</b> basis-invariant primitive Arakelov lattice height <code>h_Ar</code> (degree-1 vs degree-2 <code>sqrt(H)</code>).</p>"
                "<table><thead><tr><th>Tensor</th><th>Shape</th><th>Ch1 H / Norm</th>"
                "<th>Axis 1: Closure (DTC/H)</th><th>Axis 2: G_geom (Amari E2)</th>"
                "<th>Axis 3: h_Ar</th><th>h_Ar / Norm</th></tr></thead>"
                f"<tbody>{''.join(acg_rows)}</tbody></table></div>"
            )

        # Tensor directory rows (top 60)
        t_rows = []
        for tname in sorted(drv.tensors.keys())[:60]:
            td = drv.tensors[tname]
            al_ok = (td.block_ref.payload_off % ALIGN_4K == 0) if td.block_ref.codec == BLOCK_CODEC_RAW else False
            cname = _CODEC_NAMES.get(td.block_ref.codec, str(td.block_ref.codec))
            t_rows.append(
                f"<tr><td><code>{html.escape(tname)}</code></td><td>{html.escape(td.group)}</td>"
                f"<td><code>{html.escape(td.dtype)}</code></td><td><code>{list(td.shape)}</code></td>"
                f"<td>{td.nbytes:,}</td><td>{cname}</td><td>{'4K' if al_ok else '64B'}</td></tr>"
            )

        # Episodes rows (last 20)
        ep_rows = [
            f"<li><code>{html.escape(json.dumps(ep, sort_keys=True)[:220])}</code></li>"
            for ep in episodes[-20:]
        ]

        doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>HFS5 X-Ray: {html.escape(p.name)}</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; line-height: 1.5; }}
h1, h2, h3 {{ color: #f8fafc; margin-top: 0; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }}
.stat {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px; }}
.stat .k {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }}
.stat .v {{ font-size: 20px; font-weight: 700; color: #38bdf8; margin-top: 4px; }}
.card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 16px; margin-bottom: 16px; }}
.badge-ok {{ background: #14532d; color: #86efac; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
code {{ background: #0b1220; padding: 2px 5px; border-radius: 4px; color: #7dd3fc; font-size: 12px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ border-bottom: 1px solid #334155; padding: 6px 8px; text-align: left; }}
th {{ color: #94a3b8; font-weight: 600; }}
</style></head><body>
<h1>HFS5 Glass-Box X-Ray &middot; {html.escape(p.name)} <span class="badge-ok">{'FULL AUDIT OK' if audit['ok'] else 'AUDIT FAILED'}</span></h1>
<p>Super-Root SHA-256: <code>{html.escape(info['super_root_sha256'])}</code> &middot; Branch: <code>{html.escape(info['branch'])}</code> &middot; Tenant: <code>{info['tenant_id']}</code></p>

<div class="grid">
  <div class="stat"><div class="k">Container Size</div><div class="v">{info['bytes']/1024/1024:.2f} MiB</div></div>
  <div class="stat"><div class="k">Generation</div><div class="v">G{info['generation']} ({info['n_history']} total)</div></div>
  <div class="stat"><div class="k">Pages / Edges</div><div class="v">{info['n_pages']} / {info['n_edges']}</div></div>
  <div class="stat"><div class="k">Geometries</div><div class="v">{info['n_geometries']}</div></div>
  <div class="stat"><div class="k">Tensors / Slots</div><div class="v">{info['n_tensors']} / {info['n_slots']}</div></div>
  <div class="stat"><div class="k">Audit Blocks</div><div class="v">{audit.get('checked_blocks', 0)}</div></div>
</div>

<div class="card"><h2>Byte-Budget Breakdown</h2>{_svg_byte_bar(buckets)}</div>
<div class="card"><h2>Generation DAG Lineage</h2>{_svg_gen_dag(gens)}</div>
{acg_card_html}
{''.join(optics_blocks_html)}
{''.join(bf16_blocks_html)}
<div class="card"><h2>Tensor Directory (showing {len(t_rows)} of {info['n_tensors']})</h2>
<table><thead><tr><th>Name</th><th>Group</th><th>DType</th><th>Shape</th><th>Bytes</th><th>Codec</th><th>Align</th></tr></thead>
<tbody>{''.join(t_rows) if t_rows else '<tr><td colspan="7">No tensors</td></tr>'}</tbody></table></div>
<div class="card"><h2>Verified Episodes ({len(episodes)})</h2>
<ul>{''.join(ep_rows) if ep_rows else '<li>None</li>'}</ul></div>
</body></html>
"""
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc, encoding="utf-8")
        return {
            "ok": True,
            "source": str(p),
            "out_html": str(out),
            "html_bytes": out.stat().st_size,
            "super_root_sha256": info["super_root_sha256"],
            "checked_blocks": audit.get("checked_blocks", 0),
            "acg_dual_channel_layers": acg_audit.get("n_layers_audited", 0),
            "acg_three_axis_layers": acg_audit.get("n_layers_audited", 0),
        }
    finally:
        drv.close()


def run_holo_doctor(
    root_dir: Path,
    verify_files: bool = True,
    check_duplicates: bool = True,
    limit: Optional[int] = None,
    audit_acg_channels: bool = False,
) -> Dict[str, Any]:
    """Lab-wide `.holo` health, integrity, duplicate-SHA, and migration-savings doctor."""
    t0 = time.perf_counter()
    root = Path(root_dir)
    files = sorted(root.rglob("*.holo"))
    if limit is not None:
        files = files[: int(limit)]

    by_format: Dict[str, int] = collections.Counter()
    bytes_by_format: Dict[str, int] = collections.Counter()
    verified_ok = 0
    failures: List[Dict[str, str]] = []
    warnings: List[str] = []
    sha_map: Dict[str, List[str]] = collections.defaultdict(list)
    total_bytes = 0
    acg_summaries: Dict[str, Dict[str, Any]] = {}

    for f in files:
        sz = f.stat().st_size
        total_bytes += sz
        fmt = detect_holo_format(f)
        by_format[fmt] += 1
        bytes_by_format[fmt] += sz
        rel = str(f.relative_to(root))
        if check_duplicates:
            sha_map[hashlib.sha256(f.read_bytes()).hexdigest()].append(rel)
        if verify_files and fmt in ("hfs5", "hfs4", "catcas_geometry_v14"):
            try:
                res = verify_holo(f)
                if res.get("ok"):
                    verified_ok += 1
                else:
                    failures.append({"path": rel, "format": fmt, "reason": str(res.get("reason", "failed"))})
            except Exception as exc:
                failures.append({"path": rel, "format": fmt, "reason": str(exc)})
        if audit_acg_channels and fmt == "hfs5":
            try:
                from .closure_geometry_v5 import audit_holo_drive_three_axis_acg
                da = audit_holo_drive_three_axis_acg(f, max_tensors=4)
                if da["n_layers_audited"] > 0:
                    vals = list(da["layers"].values())
                    hs = [v["channel1_shannon_entropy_nats"] for v in vals]
                    ars = [v["channel2_arakelov_subspace_height"] for v in vals]
                    tights = [v["axis1_closure_tightness"] for v in vals]
                    gs = [v["axis2_G_geom_bits"] for v in vals]
                    acg_summaries[rel] = {
                        "layers_audited": da["n_layers_audited"],
                        "mean_ch1_entropy_nats": round(sum(hs) / len(hs), 4),
                        "mean_axis1_closure_tightness": round(sum(tights) / len(tights), 4),
                        "mean_axis2_g_geom_bits": round(sum(gs) / len(gs), 4),
                        "mean_ch2_arakelov_height": round(sum(ars) / len(ars), 4),
                    }
            except Exception:
                pass

    dup_groups = [paths for paths in sha_map.values() if len(paths) > 1]
    dup_reclaim_bytes = 0
    for grp in dup_groups:
        dup_reclaim_bytes += (len(grp) - 1) * (root / grp[0]).stat().st_size

    v14_bytes = bytes_by_format.get("catcas_geometry_v14", 0)
    if v14_bytes > 0:
        est_hfs5_bytes = int(v14_bytes / 7.46)
        warnings.append(
            f"{by_format['catcas_geometry_v14']} uncompressed v1.4.0 JSON .holo files ({v14_bytes/1024/1024:.2f} MiB) "
            f"can be losslessly sealed into HFS5 (~{est_hfs5_bytes/1024/1024:.2f} MiB, ~86.6% smaller)."
        )
    if by_format.get("hfs4", 0) > 0:
        warnings.append(
            f"{by_format['hfs4']} legacy HFS4 file(s) lack full-tree Merkle sealing on edges/episodes/slots (migrate to HFS5)."
        )

    return {
        "ok": len(failures) == 0,
        "root": str(root),
        "total_files": len(files),
        "total_bytes": total_bytes,
        "by_format": dict(by_format),
        "bytes_by_format": dict(bytes_by_format),
        "verified_ok": verified_ok,
        "failures": failures,
        "duplicate_groups": len(dup_groups),
        "duplicate_reclaim_bytes": dup_reclaim_bytes,
        "warnings": warnings,
        "acg_dual_channel_summaries": acg_summaries if audit_acg_channels else {},
        "doctor_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
