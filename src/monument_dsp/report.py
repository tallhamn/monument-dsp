"""Zero-dependency pure-SVG & HTML Spinorama, Directivity Sonogram, and Route Card generator.

Works offline for any N-way active speaker configured in `speaker.yaml` (no matplotlib or JS CDN).
"""
from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path
import struct
import zlib
import numpy as np
from scipy import ndimage

from . import crossover, optimize, outdoor, spinorama
from .config import SpeakerConfig
from .sweeps import load_wav_mono

WAY_PALETTE = (
    "#2563eb",  # royal blue
    "#ea580c",  # vivid orange
    "#16a34a",  # emerald green
    "#9333ea",  # violet
    "#0891b2",  # cyan
    "#d97706",  # amber
    "#be123c",  # rose
    "#4f46e5",  # indigo
)

SPIN_COLORS = {
    "SUM": "#0f172a",
    "ON": "#0f172a",
    "LW": "#2563eb",
    "ER": "#ea580c",
    "SP": "#dc2626",
    "PIR": "#0d9488",
    "ERDI": "#ea580c",
    "SPDI": "#dc2626",
}


def way_color(index: int) -> str:
    return WAY_PALETTE[index % len(WAY_PALETTE)]


def smooth_log_db(hz: np.ndarray, db_vals: np.ndarray, oct_frac: float | None = 1.0 / 12.0) -> np.ndarray:
    """Fractional-octave Gaussian smoothing on a log-spaced frequency axis."""
    arr = np.asarray(db_vals, dtype=float)
    if oct_frac is None or oct_frac <= 0.0:
        return arr.copy()
    f = np.asarray(hz, dtype=float)
    f_u = np.geomspace(float(f[0]), float(f[-1]), 720)
    y_u = np.interp(np.log2(f_u), np.log2(f), arr)
    pts_per_oct = len(f_u) / max(math.log2(f_u[-1] / f_u[0]), 1e-6)
    sigma = max(0.6, 0.42 * float(oct_frac) * pts_per_oct)
    y_sm = ndimage.gaussian_filter1d(y_u, sigma=sigma, mode="nearest")
    return np.interp(np.log2(f), np.log2(f_u), y_sm)


def _svg_line_chart(
    title: str,
    subtitle: str,
    hz: np.ndarray,
    series: list[dict],
    *,
    y_min: float = -30.0,
    y_max: float = 15.0,
    y_step: float = 5.0,
    y_label: str = "Magnitude (dB)",
    f_min: float = 20.0,
    f_max: float = 20000.0,
    width: int = 860,
    height: int = 430,
    v_markers: list[tuple[float, str, str]] | None = None,
    annotations: list[tuple[float, float, str, str]] | None = None,
) -> str:
    leg_items = [s for s in series if s.get("label")]
    lx_test, leg_rows = 62.0, 1
    for s in leg_items:
        est_w = 22.0 + len(s["label"]) * 6.3 + 14.0
        if lx_test + est_w > width - 24 and lx_test > 62.0:
            lx_test = 62.0
            leg_rows += 1
        lx_test += est_w
    pad_l, pad_r, pad_t, pad_b = 62, 24, (84 if leg_rows == 1 else 100), 52
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    log_lo, log_hi = math.log10(f_min), math.log10(f_max)

    def x_of(f_val: float) -> float:
        u = (math.log10(max(f_val, f_min)) - log_lo) / (log_hi - log_lo)
        return pad_l + u * pw

    def y_of(db_val: float) -> float:
        v = (float(db_val) - y_min) / max(y_max - y_min, 1e-6)
        return pad_t + (1.0 - v) * ph

    clip_id = f"clip-{abs(hash(title)) % 1000000}"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" preserveAspectRatio="xMidYMid meet" '
        f'style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'<text x="{pad_l}" y="26" font-size="15.5" font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
        f'<text x="{pad_l}" y="44" font-size="11" fill="#475569">{html.escape(subtitle)}</text>',
        f'<defs><clipPath id="{clip_id}"><rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}"/></clipPath></defs>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    major_f = [20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000]
    minor_f = [25, 40, 60, 70, 80, 90, 150, 250, 400, 600, 700, 800, 900, 1500, 2500, 4000, 6000, 7000, 8000, 9000, 15000]
    for fm in minor_f:
        if f_min < fm < f_max:
            x = x_of(fm)
            out.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + ph}" stroke="#eef2f6" stroke-width="1"/>')
    for fm in major_f:
        if f_min <= fm <= f_max:
            x = x_of(fm)
            out.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + ph}" stroke="#cbd5e1" stroke-width="1"/>')
            lbl = f"{fm // 1000}k" if fm >= 1000 else str(fm)
            out.append(f'<text x="{x:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" font-size="10.5" fill="#334155">{lbl}</text>')

    y_val = math.ceil(y_min / y_step) * y_step
    while y_val <= y_max + 1e-6:
        y = y_of(y_val)
        is_zero = abs(y_val) < 1e-6
        col = "#94a3b8" if is_zero else "#e2e8f0"
        sw = "1.4" if is_zero else "1"
        out.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + pw}" y2="{y:.1f}" stroke="{col}" stroke-width="{sw}"/>')
        out.append(f'<text x="{pad_l - 8}" y="{y + 3.5:.1f}" text-anchor="end" font-size="10.5" fill="#334155">{y_val:+.0f}</text>')
        y_val += y_step

    out.append(f'<text x="{pad_l + pw / 2:.1f}" y="{height - 10}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Frequency (Hz)</text>')
    out.append(
        f'<text x="16" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" '
        f'transform="rotate(-90 16 {pad_t + ph / 2:.1f})">{html.escape(y_label)}</text>'
    )

    if v_markers:
        for xf, lbl, col in v_markers:
            if f_min <= xf <= f_max:
                x = x_of(xf)
                out.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + ph}" stroke="{col}" stroke-width="1.2" stroke-dasharray="4,4"/>')
                out.append(f'<text x="{x + 4:.1f}" y="{pad_t + 14}" font-size="10" font-weight="600" fill="{col}">{html.escape(lbl)}</text>')

    out.append(f'<g clip-path="url(#{clip_id})">')
    m_f = (hz >= f_min) & (hz <= f_max)
    f_plot = hz[m_f]
    for s in series:
        y_arr = np.asarray(s["y"], dtype=float)[m_f]
        pts = [f"{x_of(float(fv)):.1f},{y_of(float(yv)):.1f}" for fv, yv in zip(f_plot, y_arr) if np.isfinite(yv)]
        if len(pts) >= 2:
            dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
            op = f' opacity="{s["opacity"]}"' if s.get("opacity") is not None else ""
            out.append(
                f'<polyline fill="none" stroke="{s["color"]}" stroke-width="{s.get("width", 2.0)}"'
                f' stroke-linejoin="round" stroke-linecap="round"{dash}{op} points="{" ".join(pts)}"/>'
            )
    if annotations:
        for af, ay, txt, col in annotations:
            ax, ay_px = x_of(af), y_of(ay)
            out.append(f'<circle cx="{ax:.1f}" cy="{ay_px:.1f}" r="3.5" fill="{col}"/>')
            near_right = ax > (pad_l + pw - 190)
            tx = (ax - 7.0) if near_right else (ax + 7.0)
            anch = "end" if near_right else "start"
            out.append(f'<text x="{tx:.1f}" y="{ay_px - 5:.1f}" text-anchor="{anch}" font-size="10.5" font-weight="600" fill="{col}">{html.escape(txt)}</text>')
    out.append("</g>")

    lx, ly = float(pad_l), 66.0
    for s in leg_items:
        lbl = s["label"]
        est_w = 22.0 + len(lbl) * 6.3 + 14.0
        if lx + est_w > pad_l + pw and lx > pad_l:
            lx = float(pad_l)
            ly += 15.0
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        out.append(f'<line x1="{lx:.1f}" y1="{ly - 3.5:.1f}" x2="{lx + 16:.1f}" y2="{ly - 3.5:.1f}" stroke="{s["color"]}" stroke-width="{max(2.2, float(s.get("width", 2.0)))}"{dash}/>')
        out.append(f'<text x="{lx + 20:.1f}" y="{ly:.1f}" font-size="10.5" font-weight="600" fill="#1e293b">{html.escape(lbl)}</text>')
        lx += est_w

    out.append("</svg>")
    return "\n".join(out)


def _encode_png_rgb(rgb: np.ndarray) -> bytes:
    """Minimal zero-dependency RGB PNG encoder (uint8 array shape H x W x 3)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, level=6)) + _chunk(b"IEND", b"")


def _directivity_colormap(norm_db: np.ndarray, vmin: float = -24.0, vmax: float = 3.0) -> np.ndarray:
    stops_db = np.array([-24.0, -18.0, -12.0, -9.0, -6.0, -3.0, 0.0, 3.0])
    stops_rgb = np.array(
        [
            [15, 23, 82],
            [29, 78, 216],
            [6, 148, 162],
            [34, 197, 94],
            [250, 204, 21],
            [249, 115, 22],
            [220, 38, 38],
            [127, 29, 29],
        ],
        dtype=float,
    )
    v = np.clip(norm_db, vmin, vmax)
    rgb = np.empty((*v.shape, 3), dtype=np.uint8)
    for c in range(3):
        rgb[..., c] = np.clip(np.round(np.interp(v, stops_db, stops_rgb[:, c])), 0, 255).astype(np.uint8)
    return rgb


def _svg_directivity_heatmap(
    title: str,
    subtitle: str,
    hz: np.ndarray,
    angles_deg: np.ndarray,
    norm_db_grid: np.ndarray,
    *,
    f_min: float = 20.0,
    f_max: float = 20000.0,
    ang_min: float = -180.0,
    ang_max: float = 180.0,
    ang_ticks: tuple[int, ...] = (-180, -150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150, 180),
    v_markers: list[tuple[float, str, str]] | None = None,
    width: int = 860,
    height: int = 400,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 62, 76, 62, 52
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    log_lo, log_hi = math.log10(f_min), math.log10(f_max)

    w_px, h_px = 480, 240
    f_grid = np.geomspace(f_min, f_max, w_px)
    a_grid = np.linspace(ang_max, ang_min, h_px)

    order = np.argsort(angles_deg)
    ang_s = np.asarray(angles_deg, dtype=float)[order]
    z_s = np.asarray(norm_db_grid, dtype=float)[order]
    z_sm = np.vstack([smooth_log_db(hz, z_s[k], 1.0 / 12.0) for k in range(len(ang_s))])
    z_f = np.vstack([np.interp(np.log10(f_grid), np.log10(hz), z_sm[k]) for k in range(len(ang_s))])
    has_neg = bool(np.any(ang_s < 0))
    min_meas = float(ang_s[0])
    img_db = np.empty((h_px, w_px), dtype=float)
    for yi, av in enumerate(a_grid):
        q = float(av) if (has_neg and av >= min_meas) else abs(float(av))
        q = float(np.clip(q, ang_s[0], ang_s[-1]))
        hi = int(np.searchsorted(ang_s, q))
        if hi <= 0:
            img_db[yi] = z_f[0]
        elif hi >= len(ang_s):
            img_db[yi] = z_f[-1]
        else:
            lo = hi - 1
            t = (q - ang_s[lo]) / max(ang_s[hi] - ang_s[lo], 1e-12)
            img_db[yi] = (1.0 - t) * z_f[lo] + t * z_f[hi]

    img_db = ndimage.gaussian_filter(img_db, sigma=(1.2, 0.8), mode="nearest")
    rgb = _directivity_colormap(img_db, -24.0, 3.0)
    for lvl, col_rgb in ((-3.0, (255, 255, 255)), (-6.0, (15, 23, 42)), (-12.0, (226, 232, 240))):
        above = img_db >= lvl
        mask = np.zeros_like(above)
        mask[:-1, :] |= above[:-1, :] != above[1:, :]
        mask[:, :-1] |= above[:, :-1] != above[:, 1:]
        rgb[mask] = (0.55 * rgb[mask] + 0.45 * np.array(col_rgb)).astype(np.uint8)

    png_b64 = base64.b64encode(_encode_png_rgb(rgb)).decode("ascii")
    cb_vals = np.linspace(3.0, -24.0, 180)[:, None]
    cb_b64 = base64.b64encode(_encode_png_rgb(_directivity_colormap(np.repeat(cb_vals, 14, axis=1), -24.0, 3.0))).decode("ascii")

    def x_of(f_val: float) -> float:
        return pad_l + (math.log10(max(f_val, f_min)) - log_lo) / (log_hi - log_lo) * pw

    def y_of(ang_val: float) -> float:
        return pad_t + (1.0 - (float(ang_val) - ang_min) / max(ang_max - ang_min, 1e-6)) * ph

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" preserveAspectRatio="xMidYMid meet" '
        f'style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'<text x="{pad_l}" y="26" font-size="15.5" font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
        f'<text x="{pad_l}" y="44" font-size="11" fill="#475569">{html.escape(subtitle)}</text>',
        f'<image x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" preserveAspectRatio="none" href="data:image/png;base64,{png_b64}"/>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>',
    ]

    for fm in (20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000):
        if f_min <= fm <= f_max:
            x = x_of(fm)
            out.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + ph}" stroke="rgba(255,255,255,0.28)" stroke-width="0.8"/>')
            lbl = f"{fm // 1000}k" if fm >= 1000 else str(fm)
            out.append(f'<text x="{x:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" font-size="10.5" fill="#334155">{lbl}</text>')

    for av in ang_ticks:
        if ang_min <= av <= ang_max:
            y = y_of(av)
            op = "0.55" if av == 0 else "0.22"
            out.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + pw}" y2="{y:.1f}" stroke="rgba(255,255,255,{op})" stroke-width="{1.2 if av == 0 else 0.8}"/>')
            out.append(f'<text x="{pad_l - 7}" y="{y + 3.5:.1f}" text-anchor="end" font-size="10" fill="#334155">{av:+d}°</text>')

    if v_markers:
        for xf, lbl, _ in v_markers:
            if f_min <= xf <= f_max:
                x = x_of(xf)
                out.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + ph}" stroke="#ffffff" stroke-width="1.3" stroke-dasharray="4,3"/>')
                out.append(f'<rect x="{x + 3:.1f}" y="{pad_t + 4}" width="{len(lbl) * 6.2 + 8:.1f}" height="15" rx="3" fill="rgba(15,23,42,0.72)"/>')
                out.append(f'<text x="{x + 7:.1f}" y="{pad_t + 15}" font-size="9.5" font-weight="600" fill="#ffffff">{html.escape(lbl)}</text>')

    cb_x = pad_l + pw + 14
    out.append(f'<image x="{cb_x}" y="{pad_t}" width="16" height="{ph}" preserveAspectRatio="none" href="data:image/png;base64,{cb_b64}"/>')
    out.append(f'<rect x="{cb_x}" y="{pad_t}" width="16" height="{ph}" fill="none" stroke="#475569" stroke-width="0.8"/>')
    for db_t in (3, 0, -3, -6, -9, -12, -18, -24):
        yc = pad_t + (1.0 - (db_t - (-24.0)) / 27.0) * ph
        out.append(f'<text x="{cb_x + 21}" y="{yc + 3.5:.1f}" font-size="9.5" fill="#334155">{db_t:+d} dB</text>')

    out.append(f'<text x="{pad_l + pw / 2:.1f}" y="{height - 10}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Frequency (Hz)</text>')
    out.append(
        f'<text x="16" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" '
        f'transform="rotate(-90 16 {pad_t + ph / 2:.1f})">Angle (deg)</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def generate_route_card_svg(cfg: SpeakerConfig) -> str:
    """Render a clean zero-dependency SVG outdoor polar measurement route card."""
    route = outdoor.build_route(cfg)
    budget = outdoor.time_budget(cfg, route)
    w, h = 760, 460
    cx, cy, r_px = 230.0, 240.0, 155.0

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        f'<text x="24" y="28" font-size="16" font-weight="700" fill="#0f172a">{html.escape(cfg.project.name)} — Outdoor Polar Route Card</text>',
        f'<text x="24" y="46" font-size="11" fill="#475569">'
        f'Zero-rotation cabinet · {budget["stops"]} stops · {budget["total_sweeps"]} sweeps · '
        f'~{budget["estimated_total_minutes"]:.0f} min ({budget["estimated_total_hours"]:.2f} h) · '
        f'Arc R = {cfg.measurement.outdoor.spin_radius_cm:.0f} cm · Ref H = {cfg.measurement.outdoor.ref_height_cm:.0f} cm</text>',
        f'<circle cx="{cx}" cy="{cy}" r="{r_px}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="5,4"/>',
        f'<circle cx="{cx}" cy="{cy}" r="{r_px * 0.5:.1f}" fill="none" stroke="#e2e8f0" stroke-width="1"/>',
        f'<rect x="{cx - 18:.1f}" y="{cy - 12:.1f}" width="36" height="24" rx="4" fill="#0f172a"/>',
        f'<text x="{cx:.1f}" y="{cy + 4:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">SPK</text>',
        f'<line x1="{cx:.1f}" y1="{cy - 12:.1f}" x2="{cx:.1f}" y2="{cy - r_px - 10:.1f}" stroke="#2563eb" stroke-width="1.2" stroke-dasharray="3,3"/>',
    ]

    for az in cfg.measurement.outdoor.horiz_angles_deg:
        rad = math.radians(float(az))
        px = cx + r_px * math.sin(rad)
        py = cy - r_px * math.cos(rad)
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="#2563eb" stroke="#ffffff" stroke-width="1.5"/>')
        lx = cx + (r_px + 20) * math.sin(rad)
        ly = cy - (r_px + 20) * math.cos(rad)
        out.append(f'<text x="{lx:.1f}" y="{ly + 3.5:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">{int(round(az))}°</text>')

    for az in cfg.measurement.outdoor.flank_angles_deg:
        rad = math.radians(float(az))
        px = cx + r_px * math.sin(rad)
        py = cy - r_px * math.cos(rad)
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.0" fill="#ea580c" stroke="#ffffff" stroke-width="1.5"/>')
        lx = cx + (r_px + 20) * math.sin(rad)
        ly = cy - (r_px + 20) * math.cos(rad)
        out.append(f'<text x="{lx:.1f}" y="{ly + 3.5:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#c2410c">{int(round(az))}°</text>')

    # Stop checklist sidebar
    sx, sy = 445, 78
    out.append(f'<text x="{sx}" y="{sy}" font-size="12.5" font-weight="700" fill="#0f172a">Ways ({cfg.n_ways}) &amp; Campaign Summary</text>')
    sy += 20
    for i, way in enumerate(cfg.ways):
        col = way_color(i)
        out.append(f'<circle cx="{sx + 5}" cy="{sy - 3.5}" r="4.5" fill="{col}"/>')
        out.append(
            f'<text x="{sx + 16}" y="{sy}" font-size="10.5" fill="#1e293b">'
            f'{html.escape(way.id)} ({html.escape(way.enclosure)}, h={way.height_m:.2f}m, L={way.output_left}/R={way.output_right})</text>'
        )
        sy += 17
    sy += 12
    out.append(f'<text x="{sx}" y="{sy}" font-size="12" font-weight="700" fill="#0f172a">Vertical &amp; Special Stops</text>')
    sy += 18
    if cfg.measurement.outdoor.ground_plane.enabled:
        out.append(
            f'<text x="{sx}" y="{sy}" font-size="10.5" fill="#334155">'
            f'• Ground plane: R={cfg.measurement.outdoor.ground_plane.radius_cm:.0f} cm ({", ".join(cfg.measurement.outdoor.ground_plane.ways)})</text>'
        )
        sy += 16
    v_str = ", ".join(f"{vs.elevation_deg:+.0f}°@{vs.radius_cm:.0f}cm" for vs in cfg.measurement.outdoor.vert_stops)
    out.append(f'<text x="{sx}" y="{sy}" font-size="10.5" fill="#334155">• Vertical: {html.escape(v_str or "none")}</text>')
    sy += 16
    if cfg.measurement.outdoor.distortion.enabled:
        steps = ", ".join(f"{s:+.0f}" for s in cfg.measurement.outdoor.distortion.spl_steps_db)
        out.append(f'<text x="{sx}" y="{sy}" font-size="10.5" fill="#334155">• Distortion: {steps} dB + multitone</text>')
        sy += 16
    out.append(
        f'<text x="{sx}" y="{sy}" font-size="10.5" fill="#334155">'
        f'• Left verify angles: {", ".join(f"{a:g}°" for a in cfg.measurement.outdoor.left_verify_angles_deg)}</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def generate_visual_report(
    cfg: SpeakerConfig,
    session_dir: Path,
    design_dir: Path,
    *,
    listen_distance_m: float | None = None,
) -> dict:
    """Build standalone crisp SVGs + an interactive HTML Spinorama & Crossover report in `design_dir`."""
    fs = cfg.sample_rate
    ddir = Path(design_dir)
    plots_dir = ddir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    bundle_json = json.loads((ddir / "design.json").read_text(encoding="utf-8"))
    design = bundle_json.get("design", {})
    eff_dist = float(design.get("listen_distance_m", cfg.measurement.listening.distance_m)) if listen_distance_m is None else float(listen_distance_m)
    eff_height = float(design.get("listen_height_m", cfg.measurement.listening.height_m))
    wcal_info = design.get("windscreen_calibration") or {}
    wcal_path = Path(wcal_info["file"]) if wcal_info.get("applied") and wcal_info.get("file") else None

    loaded = outdoor.load_outdoor_spatial_dataset(
        cfg, Path(session_dir), windscreen_cal_file=wcal_path, allow_partial=True, ignore_distortion_limits=True
    )
    proj, _ = optimize.project_dataset_to_listening_distance(
        cfg, loaded["dataset"], eff_dist, listen_height_m=eff_height, temperature_c=loaded["temp_c"]
    )
    hz = proj.hz
    idx0 = loaded["idx0"]

    taps = np.stack([load_wav_mono(ddir / f"right_{w}.wav", expected_fs=fs) for w in cfg.way_ids], axis=0)
    fir_origin = int(bundle_json.get("fir_origin", (design.get("fir_meta") or {}).get("origin", taps.shape[1] // 2)))
    H_fir = crossover.eval_fir_bank(taps, hz, fs, origin=fir_origin)

    h_contrib = proj.h_resp * H_fir[:, None, :]
    v_contrib = proj.v_resp * H_fir[:, None, :]
    h_sum = np.sum(h_contrib, axis=0)
    v_sum = np.sum(v_contrib, axis=0)
    spin = spinorama.spinorama(hz, proj.h_angles_deg, h_sum, proj.v_angles_deg, v_sum)
    olive = spinorama.olive_preference_score(spin)

    ref_i = cfg.reference_way_index
    m_1k = (hz >= 800.0) & (hz <= 1250.0)
    ref_raw = float(np.median(20.0 * np.log10(np.maximum(np.abs(proj.h_resp[ref_i, idx0, m_1k]), 1e-12))))
    ref_sum = float(np.median(spin["listening_window_db"][(hz >= 300.0) & (hz <= 5000.0)]))

    xo = design.get("crossover", {})
    xo_freqs = [float(x) for x in xo.get("transition_freqs_hz", [])]
    xo_marks = [(xf, f"{xf:.0f} Hz", way_color(i)) for i, xf in enumerate(xo_freqs)]

    # 1) Raw Drivers
    raw_series = []
    for i, way in enumerate(cfg.ways):
        col = way_color(i)
        db = 20.0 * np.log10(np.maximum(np.abs(proj.h_resp[i, idx0]), 1e-12)) - ref_raw
        raw_series.append(dict(y=db, color=col, width=1.0, opacity=0.25))
        raw_series.append(dict(y=smooth_log_db(hz, db, 1.0 / 12.0), color=col, width=2.3, label=f"{way.id} — {way.name}"))
    svg_raw = _svg_line_chart(
        f"1. Measured Raw Drivers ({cfg.project.name}, {eff_dist:.1f} m Projected)",
        f"0 dB = {cfg.ways[ref_i].id} @ 1 kHz | Bold = 1/12-oct smoothed, faint = unsmoothed",
        hz,
        raw_series,
        y_min=-30,
        y_max=20,
        y_step=5,
    )

    # 2) Individual Acoustic Crossover Contributions + Sum
    sum_series = []
    for i, way in enumerate(cfg.ways):
        db = 20.0 * np.log10(np.maximum(np.abs(h_contrib[i, idx0]), 1e-12)) - ref_sum
        sum_series.append(dict(y=smooth_log_db(hz, db, 1.0 / 12.0), color=way_color(i), width=2.0, label=f"{way.id} acoustic"))
    sum_db = 20.0 * np.log10(np.maximum(np.abs(h_sum[idx0]), 1e-12)) - ref_sum
    sum_series.append(dict(y=smooth_log_db(hz, sum_db, 1.0 / 12.0), color=SPIN_COLORS["SUM"], width=2.7, label="Total On-Axis Sum"))
    xo_lbl = " / ".join(f"{xf:.0f} Hz" for xf in xo_freqs) or "Full-range"
    svg_xo = _svg_line_chart(
        f"2. Acoustic Crossover Sum ({xo_lbl})",
        f"Phase mode: {xo.get('phase_mode', cfg.crossover.phase_mode)} | {taps.shape[1]:,} taps @ {fs / 1000.0:g} kHz",
        hz,
        sum_series,
        y_min=-35,
        y_max=10,
        y_step=5,
        v_markers=xo_marks,
    )

    # 3) ANSI/CTA-2034-A Spinorama
    spin_series = [
        dict(y=smooth_log_db(hz, spin["on_axis_db"] - ref_sum, 1.0 / 12.0), color=SPIN_COLORS["ON"], width=2.5, label="On-Axis (ON)"),
        dict(y=smooth_log_db(hz, spin["listening_window_db"] - ref_sum, 1.0 / 12.0), color=SPIN_COLORS["LW"], width=2.2, label="Listening Window (LW)"),
        dict(y=smooth_log_db(hz, spin["early_reflections_db"] - ref_sum, 1.0 / 12.0), color=SPIN_COLORS["ER"], width=2.0, label="Early Reflections (ER)"),
        dict(y=smooth_log_db(hz, spin["sound_power_db"] - ref_sum, 1.0 / 12.0), color=SPIN_COLORS["SP"], width=2.0, label="Sound Power (SP)"),
        dict(y=smooth_log_db(hz, spin["predicted_in_room_db"] - ref_sum, 1.0 / 12.0), color=SPIN_COLORS["PIR"], width=1.8, dash="6,3", label="Predicted In-Room (PIR)"),
    ]
    svg_spin = _svg_line_chart(
        f"3. CTA-2034-A Spinorama (Olive Preference Score: {olive['preference_score']:.2f} / LFX {olive['lfx_hz']:.1f} Hz)",
        f"NBD_ON={olive['nbd_on_db']:.2f} dB · NBD_PIR={olive['nbd_pir_db']:.2f} dB · SM_PIR={olive['sm_pir']:.3f}",
        hz,
        spin_series,
        y_min=-25,
        y_max=10,
        y_step=5,
        v_markers=xo_marks,
    )

    # 4) Horizontal Directivity Sonogram
    h_mag_db = 20.0 * np.log10(np.maximum(np.abs(h_sum), 1e-12))
    h_norm_db = h_mag_db - h_mag_db[idx0 : idx0 + 1, :]
    svg_hmap = _svg_directivity_heatmap(
        "4. Normalized Horizontal Directivity Sonogram (dB re On-Axis)",
        "Contours at -3 dB (white), -6 dB (slate), -12 dB (light gray)",
        hz,
        proj.h_angles_deg,
        h_norm_db,
        v_markers=xo_marks,
    )

    # 5) Vertical Directivity Sonogram
    v_idx0 = int(np.argmin(np.abs(proj.v_angles_deg)))
    v_mag_db = 20.0 * np.log10(np.maximum(np.abs(v_sum), 1e-12))
    v_norm_db = v_mag_db - v_mag_db[v_idx0 : v_idx0 + 1, :]
    v_lo = max(-90.0, float(np.min(proj.v_angles_deg)) - 10.0)
    v_hi = min(90.0, float(np.max(proj.v_angles_deg)) + 10.0)
    svg_vmap = _svg_directivity_heatmap(
        "5. Normalized Vertical Directivity Sonogram (dB re On-Axis)",
        f"Projected to {eff_dist:.1f} m listening distance, h = {eff_height:.2f} m",
        hz,
        proj.v_angles_deg,
        v_norm_db,
        ang_min=v_lo,
        ang_max=v_hi,
        ang_ticks=(-60, -45, -30, -15, 0, 15, 30, 45, 60),
        v_markers=xo_marks,
    )

    # 6) Route card SVG
    svg_route = generate_route_card_svg(cfg)

    svg_files = {
        "01-raw-drivers.svg": svg_raw,
        "02-crossover-sum.svg": svg_xo,
        "03-spinorama.svg": svg_spin,
        "04-horizontal-directivity.svg": svg_hmap,
        "05-vertical-directivity.svg": svg_vmap,
        "06-route-card.svg": svg_route,
    }
    for fname, body in svg_files.items():
        (plots_dir / fname).write_text(body, encoding="utf-8")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(cfg.project.name)} — Spinorama &amp; Crossover Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f1f5f9; color: #0f172a; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 960px; margin: 0 auto; }}
  .card {{ background: #ffffff; border-radius: 10px; box-shadow: 0 1px 4px rgba(15,23,42,0.08); padding: 18px; margin-bottom: 20px; }}
  h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  .meta {{ color: #475569; font-size: 13px; margin-bottom: 12px; }}
  .warn {{ background: #fff7ed; border-left: 4px solid #ea580c; padding: 10px 14px; font-size: 12.5px; color: #7c2d12; margin-bottom: 16px; border-radius: 4px; }}
  svg {{ width: 100%; height: auto; display: block; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>{html.escape(cfg.project.name)} — Spinorama &amp; Crossover Report</h1>
    <div class="meta">{cfg.n_ways}-way active loudspeaker ({", ".join(cfg.way_ids)}) · XO: {html.escape(xo_lbl)} · Olive Score: {olive['preference_score']:.2f} · LFX: {olive['lfx_hz']:.1f} Hz</div>
    <div class="warn"><strong>Active-Speaker Safety Reminder:</strong> Verify channel routing and hardware mute state before playing any exported filters live. All exported bundles default to <code>playback_authorized: false</code>.</div>
  </div>
  <div class="card">{svg_spin}</div>
  <div class="card">{svg_xo}</div>
  <div class="card">{svg_raw}</div>
  <div class="card">{svg_hmap}</div>
  <div class="card">{svg_vmap}</div>
  <div class="card">{svg_route}</div>
</div>
</body>
</html>
"""
    report_html = ddir / "report.html"
    report_html.write_text(html_doc, encoding="utf-8")
    return dict(
        report_html=str(report_html),
        plots_dir=str(plots_dir),
        svg_files=sorted(svg_files.keys()),
        olive_preference_score=olive["preference_score"],
        lfx_hz=olive["lfx_hz"],
    )
