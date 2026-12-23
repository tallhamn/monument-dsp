"""Config-driven N-way outdoor Spinorama route planner, resumable capture runner & design pipeline.

Offline by default; never opens audio devices without explicit live flow. Supports any N-way
speaker configuration from `speaker.yaml` (sealed, vented, dipole, W-frame, waveguide, horn).
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy import signal
from scipy.io import wavfile

from . import calibration, crossover, optimize
from .capture import SimulationLoopbackEngine, open_audio_loopback
from .config import SpeakerConfig
from .distortion import analyze_multitone, extract_farina_thd, recommend_min_crossover_hz, safe_multitone_stimulus
from .physics import estimate_peak_excursion_mm, synthesize_sweep, terminal_v_per_fs
from .spinorama import splice_ground_plane
from .sweeps import (
    atomic_json,
    deconvolve_linear,
    direct_ir_drift_samples,
    fdw_transfer_from_ir,
    find_direct_arrival_index,
    gated_bass_quality,
    load_wav_mono,
    measure_loopback_offset,
    sha256_file,
    subsample_arrival_index,
)

CANONICAL_HZ = np.geomspace(20.0, 20000.0, 240)


@dataclass(frozen=True)
class StopSpec:
    scene: str
    phase: int
    side: str
    kind: str
    radius_cm: float
    height_cm: float
    azimuth_deg: float
    elevation_deg: float
    ways: tuple[str, ...]
    repeats: int
    move_minutes: float
    notes: str = ""
    spl_steps_db: tuple[float, ...] = ()
    target_height_m: float | None = None


def build_route(cfg: SpeakerConfig) -> list[StopSpec]:
    """Build a zero-rotation outdoor Spinorama campaign route from `speaker.yaml`."""
    om = cfg.measurement.outdoor
    way_ids = cfg.way_ids
    r_spin = om.spin_radius_cm
    h_ref = om.ref_height_cm
    reps = om.repeats
    stops: list[StopSpec] = []

    stops.append(
        StopSpec(
            "P0-SETUP", 0, "both", "setup", 0.0, 0.0, 0.0, 0.0, (), 0, 15.0,
            f"Mark stationary cabinet position, {om.ground_plane.radius_cm:.0f} cm GP path, and {r_spin:.0f} cm polar mic arc.",
        )
    )

    if om.ground_plane.enabled and om.ground_plane.ways:
        stops.append(
            StopSpec(
                "R-GP", 1, "right", "ground", om.ground_plane.radius_cm, 1.0, 0.0, 0.0,
                om.ground_plane.ways, reps, 5.0,
                f"{om.ground_plane.radius_cm:.0f} cm flush ground plane for reflection-free LF splicing.",
            )
        )
    for wid in om.nearfield_ways:
        wh_cm = round(cfg.way(wid).height_m * 100.0, 1)
        stops.append(
            StopSpec(
                f"R-NF-{wid}", 1, "right", "nearfield", 3.0, wh_cm, 0.0, 0.0,
                (wid,), reps, 2.0,
                f"Nearfield (<3 cm) check on {wid} (h={wh_cm:.0f} cm) at automatic -15 dB trim.",
            )
        )

    for az in om.horiz_angles_deg:
        stops.append(
            StopSpec(
                f"R-H{int(round(az)):03d}", 2, "right", "horiz", r_spin, h_ref, float(az), 0.0,
                way_ids, reps, 3.0 if abs(az) < 1e-6 else 1.5,
                f"Cabinet stationary at 0 deg; move mic stand to {az:g} deg on {r_spin:.0f} cm arc (h={h_ref:.0f} cm).",
            )
        )

    for az in om.flank_angles_deg:
        stops.append(
            StopSpec(
                f"R-HM{int(round(abs(az))):02d}", 3, "right", "flank", r_spin, h_ref, float(az), 0.0,
                way_ids, reps, 1.5,
                f"Cabinet stationary; move mic stand to opposite flank {az:g} deg on {r_spin:.0f} cm arc.",
            )
        )

    for vs in om.vert_stops:
        el = float(vs.elevation_deg)
        if abs(el) < 1e-6:
            continue
        r_v = float(vs.radius_cm)
        h_cm = round(h_ref + r_v * math.tan(math.radians(el)), 1)
        tag = f"M{int(round(abs(el))):02d}" if el < 0 else f"P{int(round(el)):02d}"
        stops.append(
            StopSpec(
                f"R-V{tag}", 4, "right", "vert", r_v, h_cm, 0.0, el,
                way_ids, reps, 2.0,
                f"Mic at 0 deg ({r_v:.0f} cm); boom height {h_cm:.1f} cm ({el:+.0f} deg).",
            )
        )

    for st in om.standing_stops:
        h_cm = round(h_ref + st.radius_cm * math.tan(math.radians(st.elevation_deg)), 1)
        stops.append(
            StopSpec(
                st.label, 5, "right", "standing", st.radius_cm, h_cm, st.azimuth_deg, st.elevation_deg,
                way_ids, reps, 2.0,
                f"Standing/diagonal check: az={st.azimuth_deg:+.0f} deg, el={st.elevation_deg:+.0f} deg, h={h_cm:.1f} cm.",
                target_height_m=st.target_height_m,
            )
        )

    stops.append(
        StopSpec(
            "R-NEAR-1M", 5, "right", "parallax", 100.0, h_ref, 0.0, 0.0,
            way_ids, reps, 2.0, "1.0 m on-axis parallax cross-check.",
        )
    )
    stops.append(
        StopSpec(
            "R-RETURN", 5, "right", "return", r_spin, h_ref, 0.0, 0.0,
            way_ids, reps, 2.0, f"Return mic to 0 deg ({r_spin:.0f} cm) drift verification.",
        )
    )

    if om.distortion.enabled:
        stops.append(
            StopSpec(
                "R-DIST", 6, "right", "distortion", om.distortion.radius_cm, h_ref, 0.0, 0.0,
                way_ids, 1, 4.0,
                f"Stepped-SPL THD {list(om.distortion.spl_steps_db)} dB + sparse prime-bin multitone IMD.",
                spl_steps_db=om.distortion.spl_steps_db,
            )
        )

    stops.append(
        StopSpec(
            "R-SUM", 7, "right", "sum", r_spin, h_ref, 0.0, 0.0,
            way_ids, reps, 3.0,
            f"Simultaneous {cfg.n_ways}-way filtered acoustic sum verification (Right).",
        )
    )
    stops.append(
        StopSpec(
            "SWAP", 8, "both", "swap", 0.0, 0.0, 0.0, 0.0, (), 0, 12.0,
            "Mute all outputs. Swap Right cabinet out and place Left cabinet on stationary mark.",
        )
    )

    if om.left_ground_plane and om.ground_plane.enabled and om.ground_plane.ways:
        stops.append(
            StopSpec(
                "L-GP", 9, "left", "ground", om.ground_plane.radius_cm, 1.0, 0.0, 0.0,
                om.ground_plane.ways, reps, 4.0,
                "Left ground-plane LF & polarity verification.",
            )
        )
    for az in om.left_verify_angles_deg:
        stops.append(
            StopSpec(
                f"L-H{int(round(az)):03d}", 9, "left", "horiz", r_spin, h_ref, float(az), 0.0,
                way_ids, reps, 2.5 if abs(az) < 1e-6 else 1.5,
                f"Left speaker verification at {az:g} deg ({r_spin:.0f} cm) for L/R trim & polarity match.",
            )
        )
    stops.append(
        StopSpec(
            "L-SUM", 9, "left", "sum", r_spin, h_ref, 0.0, 0.0,
            way_ids, reps, 2.0,
            f"Simultaneous {cfg.n_ways}-way filtered acoustic sum verification (Left).",
        )
    )
    stops.append(
        StopSpec(
            "AUDIT", 10, "both", "audit", 0.0, 0.0, 0.0, 0.0, (), 0, 8.0,
            "Verify archive SHA-256 checksums and completeness before packing up.",
        )
    )
    return stops


def sweep_duration_s(cfg: SpeakerConfig, way_id: str) -> float:
    p = cfg.way(way_id).sweep
    return float(p.lead_s + p.seconds + p.tail_s)


def time_budget(cfg: SpeakerConfig, route: list[StopSpec]) -> dict:
    """Compute sweep count, audio duration, move time, and total wall-clock estimate."""
    total_sweeps = 0
    total_audio_s = 0.0
    total_move_min = 0.0
    for s in route:
        total_move_min += s.move_minutes
        if s.kind == "distortion":
            n_steps = len(s.spl_steps_db)
            for w in s.ways:
                total_sweeps += n_steps + 1
                total_audio_s += n_steps * sweep_duration_s(cfg, w) + 3.3
        elif s.kind == "sum":
            total_sweeps += s.repeats
            total_audio_s += s.repeats * 10.0
        else:
            for w in s.ways:
                total_sweeps += s.repeats
                total_audio_s += s.repeats * sweep_duration_s(cfg, w)
    audio_min = total_audio_s / 60.0
    total_min = audio_min + total_move_min
    return dict(
        stops=len(route),
        total_sweeps=total_sweeps,
        audio_seconds=round(total_audio_s, 1),
        audio_minutes=round(audio_min, 1),
        move_and_setup_minutes=round(total_move_min, 1),
        estimated_total_minutes=round(total_min, 1),
        estimated_total_hours=round(total_min / 60.0, 2),
        within_4h_budget=bool(total_min <= 240.0),
    )


def format_plan(cfg: SpeakerConfig, route: list[StopSpec]) -> str:
    b = time_budget(cfg, route)
    lines = [
        f"{cfg.project.name} — Outdoor Route ({b['stops']} stops · {b['total_sweeps']} sweeps · "
        f"{b['audio_minutes']:.1f} min audio + {b['move_and_setup_minutes']:.0f} min moves = "
        f"{b['estimated_total_minutes']:.0f} min / {b['estimated_total_hours']:.2f} h)",
        "",
    ]
    for s in route:
        ways_str = ",".join(s.ways) if s.ways else "-"
        extra = f" steps={list(s.spl_steps_db)} dB" if s.spl_steps_db else ""
        lines.append(
            f"  P{s.phase:<2d} {s.scene:12s} [{s.side:5s}] {s.kind:10s} "
            f"r={s.radius_cm:5.1f}cm h={s.height_cm:5.1f}cm az={s.azimuth_deg:+5.0f}° el={s.elevation_deg:+4.0f}° "
            f"ways={ways_str:10s} x{s.repeats}{extra}"
        )
    return "\n".join(lines)


def _reflection_free_gate_ms(
    cfg: SpeakerConfig,
    way_id: str,
    radius_cm: float,
    height_cm: float,
    *,
    temperature_c: float = 20.0,
) -> float:
    c = 331.3 + 0.606 * float(temperature_c)
    r_m = max(0.25, float(radius_cm) / 100.0)
    h_src = cfg.way(way_id).height_m
    h_mic = max(0.05, float(height_cm) / 100.0)
    d_direct = math.hypot(r_m, h_mic - h_src)
    d_bounce = math.hypot(r_m, h_mic + h_src)
    dt_ms = (d_bounce - d_direct) / c * 1000.0
    return float(np.clip(0.90 * dt_ms, 1.0, 6.0))


def _is_directional_null(cfg: SpeakerConfig, way_id: str, azimuth_deg: float) -> bool:
    way = cfg.way(way_id)
    az = abs(float(azimuth_deg))
    if way.enclosure in ("dipole", "w_frame"):
        return 70.0 <= az <= 110.0
    return az >= 75.0


def _qc_way_repeats(
    cfg: SpeakerConfig,
    way_id: str,
    waves: list[np.ndarray],
    metas: list[dict],
    takes: list[dict],
    *,
    min_snr_db: float = 20.0,
    min_usable_fraction: float = 0.85,
    max_repeat_diff_db: float = 1.5,
    allow_dipole_null: bool = False,
    ref_ambient_dbfs: float | None = None,
    ground_plane: bool = False,
    off_axis: bool = False,
) -> dict:
    fs = cfg.sample_rate
    way = cfg.way(way_id)
    assert way.qc is not None
    qc_spec = way.qc
    lags = [float(t["timing"]["measured_lag_samples"]) for t in takes]
    corrs = [float(t["timing"]["correlation"]) for t in takes]
    decs = [
        deconvolve_linear(
            t["mic"],
            w,
            sweep_hz=tuple(m["sweep_hz"]),
            origin_samples=t["timing"]["total_origin_samples"],
            lead_s=m["lead_s"],
            fs=fs,
        )
        for t, w, m in zip(takes, waves, metas)
    ]

    pre_roll_dbfs, post_roll_dbfs, active_rms_dbfs = [], [], []
    for t, m in zip(takes, metas):
        y = np.asarray(t["mic"], dtype=float).reshape(-1)
        pre_n = max(1024, min(len(y) // 4, round(max(0.1, float(m["lead_s"]) - 0.05) * fs)))
        seg = y[:pre_n] - float(np.mean(y[:pre_n]))
        pre_roll_dbfs.append(float(20.0 * np.log10(max(float(np.sqrt(np.mean(seg * seg))), 1e-12))))
        post_n = max(1024, min(len(y) // 4, round(0.40 * fs)))
        pseg = y[-post_n:] - float(np.mean(y[-post_n:]))
        post_roll_dbfs.append(float(20.0 * np.log10(max(float(np.sqrt(np.mean(pseg * pseg))), 1e-12))))
        a0 = min(len(y) - 1, round(float(m["lead_s"]) * fs))
        a1 = min(len(y), max(a0 + 1024, len(y) - post_n))
        aseg = y[a0:a1] - float(np.mean(y[a0:a1]))
        active_rms_dbfs.append(float(20.0 * np.log10(max(float(np.sqrt(np.mean(aseg * aseg))), 1e-12))))

    quiet_per_take = [max(a, b) for a, b in zip(pre_roll_dbfs, post_roll_dbfs)]
    max_ambient_dbfs = float(max(quiet_per_take)) if quiet_per_take else -120.0
    ambient_span_db = float(max(quiet_per_take) - min(quiet_per_take)) if len(quiet_per_take) >= 2 else 0.0
    active_span_db = float(max(active_rms_dbfs) - min(active_rms_dbfs)) if len(active_rms_dbfs) >= 2 else 0.0

    max_drift_allowed = qc_spec.max_drift_samples
    acoustic_drift_samples = 0.0
    if len(decs) >= 2:
        worst_drift = 0.0
        for d_other in decs[1:]:
            drift, _ = direct_ir_drift_samples(decs[0]["ir"], d_other["ir"], fs=fs)
            if abs(drift) > abs(worst_drift):
                worst_drift = float(drift)
        acoustic_drift_samples = worst_drift

    breeze_align = acoustic_drift_samples if abs(acoustic_drift_samples) <= max_drift_allowed else 0.0
    snrs_med, snrs_p10, usable_fracs, phase_rel_fracs, in_band_masks = [], [], [], [], []
    subband_report: dict[str, dict] = {}
    subband_issues: list[str] = []
    req_bands = qc_spec.subbands_gp if ground_plane else qc_spec.subbands_elevated
    if off_axis and way.enclosure == "w_frame":
        req_bands = ((26.5, 55.0), (55.0, 150.0))

    use_gated_bass = (len(decs) >= 2) and (qc_spec.gp_bass_hz is not None) and (qc_spec.sub_window is not None)
    gp_band = np.zeros(0, dtype=bool)
    gp_snr = np.zeros((0, 0), dtype=float)
    if use_gated_bass:
        gp_band, gp_snr = gated_bass_quality(cfg, way_id, decs, decs[0]["freq"], repeat_drift_samples=breeze_align)

    for d_idx, (d, m) in enumerate(zip(decs, metas), 1):
        f = d["freq"]
        lo, hi = float(m["sweep_hz"][0]), float(m["sweep_hz"][1])
        in_band = (f >= lo * 1.1) & (f <= hi * 0.9) & (d["power_rel"] >= 1e-4)
        in_band_masks.append(in_band)
        scores = d["snr_db"].copy()
        if use_gated_bass and d_idx <= gp_snr.shape[0] and gp_snr.shape[1] > 0:
            scores[gp_band] = gp_snr[d_idx - 1]
        if np.any(in_band):
            s_ib = scores[in_band]
            snrs_med.append(float(np.median(s_ib)))
            snrs_p10.append(float(np.percentile(s_ib, 10)))
            usable_fracs.append(float(np.mean(s_ib >= min_snr_db)))
            phase_rel_fracs.append(float(np.mean(s_ib >= 15.0)))
        else:
            snrs_med.append(-99.0)
            snrs_p10.append(-99.0)
            usable_fracs.append(0.0)
            phase_rel_fracs.append(0.0)

        for b_lo, b_hi in req_bands:
            if b_hi < lo * 1.05 or b_lo > hi * 0.95:
                continue
            lbl = f"{int(round(b_lo))}-{int(round(b_hi))}Hz"
            bm = (f >= max(b_lo, lo * 1.05)) & (f <= min(b_hi, hi * 0.95)) & (d["power_rel"] >= 1e-4)
            if np.any(bm):
                s_bm = scores[bm]
                b_med = float(np.median(s_bm))
                b_cov = float(np.mean(s_bm >= min_snr_db))
            else:
                b_med, b_cov = -99.0, 0.0
            prev = subband_report.get(lbl)
            if prev is None:
                subband_report[lbl] = dict(min_median_snr_db=round(b_med, 2), min_usable_fraction=round(b_cov, 4))
            else:
                subband_report[lbl] = dict(
                    min_median_snr_db=round(min(prev["min_median_snr_db"], b_med), 2),
                    min_usable_fraction=round(min(prev["min_usable_fraction"], b_cov), 4),
                )
            if b_med < min_snr_db or b_cov < 0.80:
                subband_issues.append(f"r{d_idx} {lbl}: med SNR {b_med:.1f} dB, cov {100 * b_cov:.0f}%")

    repeat_diff_db = 0.0
    repeat_complex_med_db = -99.0
    repeat_complex_p90_db = -99.0
    if len(decs) >= 2:
        ib_cmp = in_band_masks[0] & in_band_masks[1]
        if np.any(ib_cmp):
            lo0, hi0 = float(metas[0]["sweep_hz"][0]) * 1.1, float(metas[0]["sweep_hz"][1]) * 0.9
            hz_cmp = np.geomspace(max(18.0, lo0), min(0.45 * fs, hi0), 250)
            pre_s, post_s, blend_s = qc_spec.sub_window if qc_spec.sub_window else (None, None, None)
            d0_g = find_direct_arrival_index(decs[0]["ir"], search_start=0, search_ms=60.0, fs=fs)
            d1_g = find_direct_arrival_index(decs[1]["ir"], search_start=0, search_ms=60.0, fs=fs)
            t_post = None if (ground_plane or way.role == "sub" or way.enclosure == "w_frame") else 4.0
            w_post = 25.0 if ground_plane else 14.0
            h0 = fdw_transfer_from_ir(
                decs[0]["ir"], hz_cmp, direct_idx=d0_g, pre_ms_wide=qc_spec.wide_pre_ms,
                wide_post_ms=w_post, tight_post_ms=t_post, sub_pre_ms=pre_s, sub_post_ms=post_s, sub_blend_hz=blend_s, fs=fs,
            )
            h1 = fdw_transfer_from_ir(
                decs[1]["ir"], hz_cmp, direct_idx=d1_g, pre_ms_wide=qc_spec.wide_pre_ms,
                wide_post_ms=w_post, tight_post_ms=t_post, sub_pre_ms=pre_s, sub_post_ms=post_s, sub_blend_hz=blend_s, fs=fs,
            )
            m0 = 20.0 * np.log10(np.maximum(np.abs(h0), 1e-12))
            m1 = 20.0 * np.log10(np.maximum(np.abs(h1), 1e-12))
            repeat_diff_db = float(np.median(np.abs(m1 - m0)))
            h1_cmp = h1 * np.exp(+2j * np.pi * hz_cmp * (breeze_align / float(fs))) if abs(breeze_align) > 1e-9 else h1
            denom = np.maximum(np.maximum(np.abs(h0), np.abs(h1_cmp)), 1e-12)
            cdiff_db = 20.0 * np.log10(np.maximum(np.abs(h1_cmp - h0) / denom, 1e-9))
            repeat_complex_med_db = float(np.median(cdiff_db))
            repeat_complex_p90_db = float(np.percentile(cdiff_db, 90))
        else:
            repeat_diff_db, repeat_complex_med_db, repeat_complex_p90_db = 99.0, 0.0, 0.0

    lag_span = float(max(lags) - min(lags)) if lags else 0.0
    min_corr = float(min(corrs)) if corrs else 0.0
    min_snr = float(min(snrs_med)) if snrs_med else -99.0
    min_p10_snr = float(min(snrs_p10)) if snrs_p10 else -99.0
    min_ufrac = float(min(usable_fracs)) if usable_fracs else 0.0
    min_phase_rel = float(min(phase_rel_fracs)) if phase_rel_fracs else 0.0
    ub_vals = [
        float(np.median(20.0 * np.log10(np.maximum(np.abs(d["H"][m]), 1e-12))))
        for d, m in zip(decs, in_band_masks)
        if np.any(m)
    ]
    upper_bound_db = round(float(np.mean(ub_vals)), 2) if ub_vals else -120.0

    noise_limited_null = False
    issues = []
    if min_corr < 0.99:
        issues.append(f"weak loopback corr {min_corr:.4f}")
    if lag_span > 0.15:
        issues.append(f"loopback lag jitter {lag_span:.3f} samples")

    eff_min_ufrac = 0.75 if (off_axis and way.enclosure == "w_frame") else min_usable_fraction
    if allow_dipole_null:
        amb_ceiling = (float(ref_ambient_dbfs) + 6.0) if ref_ambient_dbfs is not None else -60.0
        active_ok = (active_span_db <= 4.0) if way.enclosure in ("dipole", "w_frame") else (repeat_diff_db <= max_repeat_diff_db)
        ambient_clean = (max_ambient_dbfs <= amb_ceiling) and active_ok
        if not ambient_clean:
            issues.append(f"directional-null ambient contaminated: quiet={max_ambient_dbfs:.1f} dBFS (ceiling {amb_ceiling:.1f})")
        low_snr_in_null = (min_snr < min_snr_db) or (min_ufrac < min_usable_fraction) or bool(subband_issues)
        if low_snr_in_null and ambient_clean:
            noise_limited_null = True
            if len(decs) >= 2:
                strong_cmp = in_band_masks[0] & in_band_masks[1] & (decs[0]["snr_db"] >= 18.0) & (decs[1]["snr_db"] >= 18.0)
                if np.sum(strong_cmp) >= 20:
                    s_diff = float(np.median(np.abs(
                        20.0 * np.log10(np.maximum(np.abs(decs[1]["H"][strong_cmp]), 1e-12))
                        - 20.0 * np.log10(np.maximum(np.abs(decs[0]["H"][strong_cmp]), 1e-12))
                    )))
                    if s_diff > max_repeat_diff_db:
                        issues.append(f"null strong-bin repeat mismatch {s_diff:.2f} dB")
        else:
            if min_snr < min_snr_db:
                issues.append(f"low in-band median SNR {min_snr:.1f} dB < {min_snr_db:.0f} dB")
            if min_ufrac < eff_min_ufrac:
                issues.append(f"usable band coverage {100 * min_ufrac:.1f}% < {100 * eff_min_ufrac:.0f}%")
            if subband_issues:
                issues.append("sub-band coverage failure: " + "; ".join(subband_issues))
            if repeat_diff_db > max_repeat_diff_db:
                issues.append(f"repeat mag mismatch {repeat_diff_db:.2f} dB")
            if len(decs) >= 2 and abs(acoustic_drift_samples) > max_drift_allowed:
                issues.append(f"repeat acoustic arrival drift {acoustic_drift_samples:+.3f} samples")
    else:
        if min_snr < min_snr_db:
            issues.append(f"low in-band median SNR {min_snr:.1f} dB < {min_snr_db:.0f} dB")
        if min_ufrac < eff_min_ufrac:
            issues.append(f"usable band coverage {100 * min_ufrac:.1f}% < {100 * eff_min_ufrac:.0f}%")
        if subband_issues:
            issues.append("sub-band coverage failure: " + "; ".join(subband_issues))
        if repeat_diff_db > max_repeat_diff_db:
            issues.append(f"repeat mag mismatch {repeat_diff_db:.2f} dB")
        if len(decs) >= 2 and abs(acoustic_drift_samples) > max_drift_allowed:
            issues.append(f"repeat acoustic arrival drift {acoustic_drift_samples:+.3f} samples > {max_drift_allowed:.2f}")
        if len(decs) >= 2 and (repeat_complex_med_db > -15.0 or repeat_complex_p90_db > -9.0):
            issues.append(f"repeat complex mismatch med={repeat_complex_med_db:.1f} / p90={repeat_complex_p90_db:.1f} dB")

    return dict(
        way=way_id,
        repeats=len(takes),
        min_loopback_corr=round(min_corr, 6),
        lag_span_samples=round(lag_span, 4),
        min_median_snr_db=round(min_snr, 2),
        min_p10_snr_db=round(min_p10_snr, 2),
        min_usable_fraction=round(min_ufrac, 4),
        phase_reliable_fraction=round(min_phase_rel, 4),
        max_ambient_dbfs=round(max_ambient_dbfs, 2),
        ambient_span_db=round(ambient_span_db, 2),
        dipole_null_mode=bool(allow_dipole_null),
        noise_limited_null=bool(noise_limited_null),
        noise_limited_upper_bound_db=upper_bound_db,
        subbands=subband_report,
        ground_plane_gated_bass=ground_plane,
        repeat_median_diff_db=round(repeat_diff_db, 3),
        repeat_complex_median_db=round(repeat_complex_med_db, 2),
        repeat_complex_p90_db=round(repeat_complex_p90_db, 2),
        repeat_acoustic_drift_samples=round(acoustic_drift_samples, 4),
        usable_bins=[int(np.sum(d["usable"])) for d in decs],
        issues=issues,
        passed=len(issues) == 0,
    )


def _expected_stop_files(stop: dict, attempt_num: int) -> list[str]:
    adir = f"stops/{stop['scene']}/attempt-{attempt_num:02d}"
    ways = stop.get("ways") or []
    if not ways:
        return []
    req = [f"{adir}/qc.json"]
    kind = stop.get("kind")
    reps = int(stop.get("repeats", 0))
    if kind == "sum":
        for r in range(1, reps + 1):
            req.extend([f"{adir}/sum_r{r}_mic.wav", f"{adir}/sum_r{r}_lb.wav"])
        return req
    if kind == "distortion":
        n_steps = len(stop.get("spl_steps_db") or ())
        for w in ways:
            for s_idx in range(1, n_steps + 1):
                req.extend([f"{adir}/{w}_step{s_idx}_mic.wav", f"{adir}/{w}_step{s_idx}_lb.wav"])
            req.extend([f"{adir}/{w}_multitone_mic.wav", f"{adir}/{w}_multitone_lb.wav"])
        return req
    for w in ways:
        for r in range(1, reps + 1):
            req.extend([f"{adir}/{w}_r{r}_mic.wav", f"{adir}/{w}_r{r}_lb.wav"])
    return req


def verify_outdoor_archive(cfg: SpeakerConfig, out_dir: Path, *, require_complete: bool = True) -> dict:
    """Verify SHA-256 checksums and canonical route completeness of a recorded outdoor session."""
    out = Path(out_dir)
    sess = json.loads((out / "session.json").read_text(encoding="utf-8"))
    files_map = sess.get("files", {})
    completed = sess.get("completed", {})
    route = sess.get("route", [])
    canonical_route = [asdict(s) for s in build_route(cfg)]

    def _sig(st: dict) -> tuple:
        return (
            st.get("scene"),
            st.get("kind"),
            st.get("side"),
            round(float(st.get("radius_cm", 0.0)), 2),
            round(float(st.get("height_cm", 0.0)), 2),
            round(float(st.get("azimuth_deg", 0.0)), 2),
            round(float(st.get("elevation_deg", 0.0)), 2),
            tuple(st.get("ways") or ()),
            int(st.get("repeats", 0)),
            tuple(float(x) for x in (st.get("spl_steps_db") or ())),
        )

    route_matches = [_sig(s) for s in route] == [_sig(s) for s in canonical_route]
    checked = 0
    mismatches, missing = [], []
    for rel, expected in files_map.items():
        p = out / rel
        if not p.is_file():
            missing.append(rel)
            continue
        actual = sha256_file(p)
        checked += 1
        if actual != expected:
            mismatches.append(dict(file=rel, expected=expected, actual=actual))

    required_stops = [s for s in (canonical_route if require_complete else route) if s.get("kind") != "audit"]
    missing_stops, failed_stops, incomplete_stops = [], [], []
    recorded_wavs = sum(1 for rel in files_map if rel.endswith(".wav") and rel not in missing)

    for st in required_stops:
        sc = st["scene"]
        if sc not in completed:
            missing_stops.append(sc)
            continue
        entry = completed[sc]
        if entry.get("passed") is False:
            failed_stops.append(sc)
        if st.get("ways"):
            att = entry.get("attempt")
            if not isinstance(att, int) or att < 1:
                incomplete_stops.append(dict(scene=sc, missing_files=["<missing attempt>"]))
                continue
            exp_files = _expected_stop_files(st, att)
            absent = [rel for rel in exp_files if rel not in files_map or not (out / rel).is_file()]
            if absent:
                incomplete_stops.append(dict(scene=sc, missing_files=absent))

    integrity_passed = bool(checked > 0 and recorded_wavs > 0 and not missing and not mismatches and not incomplete_stops)
    complete = bool(route_matches and len(required_stops) > 0 and not missing_stops and not failed_stops and not incomplete_stops and recorded_wavs > 0)
    passed = bool(integrity_passed and complete) if require_complete else integrity_passed
    return dict(
        checked_files=checked,
        recorded_wavs=recorded_wavs,
        missing=missing,
        mismatches=mismatches,
        completed_stops=sum(1 for s in required_stops if s["scene"] in completed),
        required_stops=len(required_stops),
        total_stops=len(canonical_route if require_complete else route),
        route_matches_canonical=route_matches,
        missing_stops=missing_stops,
        failed_stops=failed_stops,
        incomplete_stops=incomplete_stops,
        integrity_passed=integrity_passed,
        complete=complete,
        require_complete=require_complete,
        passed=passed,
    )


def prepare_sum_stimulus(
    cfg: SpeakerConfig,
    banks_dir: Path,
    side: str,
    *,
    seconds: float = 6.0,
    peak_dbfs: float | None = None,
    main_db: float | None = None,
    level_offset_db: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Convolve a full-range 20-20k log sweep through all N exported FIRs with safety guards."""
    bdir = Path(banks_dir)
    fs = cfg.sample_rate
    n_ways = cfg.n_ways
    eff_main = cfg.measurement.outdoor.default_main_db if main_db is None else float(main_db)
    if side not in ("left", "right"):
        raise ValueError(f"Expected side 'left' or 'right', got {side!r}")
    design_p = bdir / "design.json"
    if not design_p.is_file():
        raise FileNotFoundError(f"Missing required crossover manifest {design_p}")
    design_bytes = design_p.read_bytes()
    design = json.loads(design_bytes)
    design_sha = hashlib.sha256(design_bytes).hexdigest()
    common_trim_db = float(design.get("common_trim_db", 0.0))

    firs = [load_wav_mono(bdir / f"{side}_{w.id}.wav", expected_fs=fs) for w in cfg.ways]
    filter_check = crossover.validate_crossover_bank_filters(cfg, bdir, side, firs, design=design)
    taps_len = len(firs[0])
    origin = int(design.get("fir_origin", (design.get("design", {}).get("fir_meta") or {}).get("origin", taps_len // 2)))

    n_sw = round(seconds * fs)
    t = np.arange(n_sw, dtype=float) / fs
    hi_sw = min(20000.0, 0.44 * fs)
    raw = signal.chirp(t, 20.0, seconds, hi_sw, method="logarithmic") * signal.windows.tukey(n_sw, 0.04)
    f_inst = 20.0 * (hi_sw / 20.0) ** (t / seconds)
    lf_lift_db = 3.5 * np.log2(100.0 / np.clip(f_inst, 20.0, 100.0))
    raw = raw * (10.0 ** (lf_lift_db / 20.0))
    lead = round(0.5 * fs)
    tail_s = max(1.5, float(taps_len) / float(fs) + 0.85)
    tail = round(tail_s * fs)
    ref_unit = np.pad(raw, (lead, tail))

    conv_unit = np.zeros((n_ways, len(ref_unit)), dtype=float)
    for i in range(n_ways):
        conv_unit[i] = signal.fftconvolve(ref_unit, firs[i], mode="full")[: len(ref_unit)]

    base_req_db = (-14.0 - min(0.0, common_trim_db)) if peak_dbfs is None else float(peak_dbfs)
    fs_dbu = cfg.default_reference_level.full_scale_dbu

    max_allowed_db = 20.0
    for i, way in enumerate(cfg.ways):
        v_fs = terminal_v_per_fs(eff_main, cfg.amp_gain_db_for(way.id), fs_dbu)
        pk_u = max(float(np.max(np.abs(conv_unit[i]))), 1e-12)
        cap_dig = -3.0 - 20.0 * math.log10(pk_u)
        cap_v = 20.0 * math.log10(0.85 * way.sweep.max_v_peak / max(pk_u * v_fs, 1e-12))
        x_u = estimate_peak_excursion_mm(way.driver, conv_unit[i].astype(np.float32), v_fs, fs=fs)
        cap_x = 20.0 * math.log10(0.50 * way.driver.xmax_one_way_mm / max(x_u, 1e-12))
        max_allowed_db = min(max_allowed_db, cap_dig, cap_v, cap_x)

    base_applied_db = min(base_req_db, max_allowed_db)
    applied_db = min(base_applied_db + float(level_offset_db), max_allowed_db)
    scale = 10.0 ** (applied_db / 20.0)
    ref = (ref_unit * scale).astype(np.float32)
    multi = (conv_unit * scale).astype(np.float32)

    per_way_peak_dbfs = {
        way.id: round(20.0 * math.log10(max(float(np.max(np.abs(multi[i]))), 1e-12)), 2)
        for i, way in enumerate(cfg.ways)
    }
    meta = dict(
        side=side,
        sweep_hz=[20.0, hi_sw],
        seconds=float(seconds),
        lead_s=0.5,
        tail_s=round(float(tail_s), 3),
        fir_origin_samples=int(origin),
        fir_taps=int(taps_len),
        ref_peak_dbfs=round(float(applied_db), 2),
        main_db=eff_main,
        level_offset_db=round(float(level_offset_db), 2),
        design_sha256=design_sha,
        filter_check=filter_check,
        per_way_peak_dbfs=per_way_peak_dbfs,
    )
    return multi, ref, meta


def verify_sum_capture(
    cfg: SpeakerConfig,
    mic: np.ndarray,
    ref_sweep: np.ndarray,
    banks_dir: Path,
    side: str,
    *,
    origin_samples: float,
    meta: dict,
    check_band_hz: tuple[float, float] = (35.0, 14000.0),
    cal_file: Path | None = None,
    apply_design_windscreen_cal: bool = True,
) -> dict:
    """Compare measured N-way simultaneous acoustic sum against predicted sum from `banks_dir`."""
    bdir = Path(banks_dir)
    fs = cfg.sample_rate
    dec = deconvolve_linear(
        mic,
        ref_sweep,
        sweep_hz=tuple(meta["sweep_hz"]),
        origin_samples=origin_samples,
        lead_s=meta["lead_s"],
        fs=fs,
    )
    pred_npz = np.load(bdir / "predicted-sum.npz")
    hz_pred = pred_npz["hz"]
    pred = pred_npz[f"{side}_sum"]
    design = json.loads((bdir / "design.json").read_text(encoding="utf-8"))
    common_scale = 10.0 ** (float(design["common_trim_db"]) / 20.0)
    pred_scaled = pred * common_scale

    fir_origin = int(meta.get("fir_origin_samples", 0))
    direct_idx = find_direct_arrival_index(dec["ir"], search_start=fir_origin, search_ms=60.0, fs=fs)
    temp_c = float(design.get("design", {}).get("outdoor_temperature_c", cfg.measurement.listening.temperature_c))
    tight_ms = _reflection_free_gate_ms(
        cfg,
        cfg.ways[-1].id,
        cfg.measurement.outdoor.spin_radius_cm,
        cfg.measurement.outdoor.ref_height_cm,
        temperature_c=temp_c,
    )
    avail_pre_ms = max(2.0, (direct_idx / float(fs)) * 1000.0 - 2.0)
    pre_wide = min(25.0, avail_pre_ms)
    pre_tight = min(6.0, pre_wide)
    sub_pre = min(200.0, avail_pre_ms)
    h_meas = fdw_transfer_from_ir(
        dec["ir"],
        hz_pred,
        direct_idx=direct_idx,
        pre_ms=pre_tight,
        pre_ms_wide=pre_wide,
        wide_post_ms=22.0,
        tight_post_ms=tight_ms,
        blend_hz=None,
        sub_pre_ms=sub_pre,
        sub_post_ms=240.0,
        sub_blend_hz=(50.0, 95.0),
        fs=fs,
    )

    design_body = design.get("design", {})
    cal_info = design_body.get("mic_calibration") or {}
    wind_info = design_body.get("windscreen_calibration") or {}
    cal_tuple = None
    if cal_file is not None:
        cal_tuple = calibration.load_calibration_curve(cal_file)
    elif cal_info.get("applied") and cal_info.get("file"):
        cal_tuple = calibration.load_calibration_curve(Path(cal_info["file"]))
    if apply_design_windscreen_cal and wind_info.get("applied") and wind_info.get("file"):
        w_tuple = calibration.load_calibration_curve(Path(wind_info["file"]))
        cal_tuple = w_tuple if cal_tuple is None else calibration.combine_cal_curves(cal_tuple, w_tuple)
    if cal_tuple is not None:
        h_meas = calibration.apply_cal_curve(hz_pred, h_meas, cal_tuple[0], cal_tuple[1])

    f_dec = dec["freq"]
    sum_scores = dec["snr_db"].copy()
    sub_lo = max(20.0, cfg.crossover.subsonic.hz if cfg.crossover.subsonic.enabled else 20.0)
    lf_m = (f_dec >= max(19.5, sub_lo)) & (f_dec <= 110.0) & (dec["power_rel"] >= 1e-4)
    if np.any(lf_m):
        f_lf = f_dec[lf_m]

        def _sum_gate(d_idx: int) -> np.ndarray:
            return fdw_transfer_from_ir(
                dec["ir"], f_lf, direct_idx=d_idx, pre_ms=pre_tight, pre_ms_wide=pre_wide,
                wide_post_ms=22.0, tight_post_ms=None, sub_pre_ms=sub_pre, sub_post_ms=240.0,
                sub_blend_hz=(50.0, 95.0), fs=fs,
            )

        h_lf_sig = _sum_gate(direct_idx)
        n_lf = np.mean([np.abs(_sum_gate(direct_idx + round(t * fs))) ** 2 for t in (0.8, 1.55, 2.3, 3.05)], axis=0)
        sum_scores[lf_m] = 10.0 * np.log10(np.maximum(np.abs(h_lf_sig) ** 2 / np.maximum(n_lf, 1e-30) - 1.0, 1e-12))

    sub_cov = {}
    bass_issues = []
    check_bands = [
        (f"{int(round(max(26.5, sub_lo)))}-55Hz", max(26.5, sub_lo), 55.0, 0.70, 12.0),
        ("55-110Hz", 55.0, 110.0, 0.75, 15.0),
        ("110-14000Hz", 110.0, 14000.0, 0.80, 15.0),
    ]
    for label, b_lo, b_hi, min_cov, min_s in check_bands:
        if b_hi <= b_lo + 3.0:
            continue
        bm = (f_dec >= b_lo) & (f_dec <= b_hi) & (dec["power_rel"] >= 1e-4)
        if np.any(bm):
            s_bm = sum_scores[bm]
            cov = float(np.mean(s_bm >= min_s))
            med_s = float(np.median(s_bm))
        else:
            cov, med_s = 0.0, -99.0
        sub_cov[label] = dict(usable_fraction=round(cov, 4), median_snr_db=round(med_s, 2))
        if cov < min_cov or med_s < min_s:
            bass_issues.append(f"{label} coverage {100 * cov:.1f}% / med SNR {med_s:.1f} dB")

    usable = np.interp(hz_pred, dec["freq"], dec["usable"].astype(float)) >= 0.5
    band = usable & (hz_pred >= max(check_band_hz[0], sub_lo * 1.1)) & (hz_pred <= check_band_hz[1])
    if np.sum(band) < 10:
        return dict(passed=False, reason="Insufficient usable SNR bins in sum verification band", subband_coverage=sub_cov)

    f_b = hz_pred[band]
    mid = (f_b >= 200.0) & (f_b <= 4000.0)
    f_m = f_b[mid] if np.sum(mid) >= 6 else f_b
    ratio_m = (h_meas[band][mid] * np.conj(pred_scaled[band][mid])) if np.sum(mid) >= 6 else (h_meas[band] * np.conj(pred_scaled[band]))
    unit_m = ratio_m / np.maximum(np.abs(ratio_m), 1e-15)
    taus = np.linspace(-0.008, 0.008, 1601)
    proj = np.real(np.exp(2j * np.pi * np.outer(taus, f_m)) @ np.conj(unit_m)) / max(len(f_m), 1)
    tau_c = float(taus[int(np.argmax(proj))])
    taus_f = np.linspace(tau_c - 2e-5, tau_c + 2e-5, 201)
    proj_f = np.real(np.exp(2j * np.pi * np.outer(taus_f, f_m)) @ np.conj(unit_m)) / max(len(f_m), 1)
    tau_res = -float(taus_f[int(np.argmax(proj_f))])
    h_aligned = h_meas * np.exp(+2j * np.pi * hz_pred * tau_res)

    mag_err_db = (
        20.0 * np.log10(np.maximum(np.abs(h_aligned[band]), 1e-12))
        - 20.0 * np.log10(np.maximum(np.abs(pred_scaled[band]), 1e-12))
    )
    median_offset_db = float(np.median(mag_err_db))
    mag_rms = float(np.sqrt(np.mean((mag_err_db - median_offset_db) ** 2)))
    ph_rms = float(np.sqrt(np.mean(np.angle(h_aligned[band] * np.conj(pred_scaled[band]), deg=True) ** 2)))
    passed = bool(not bass_issues and mag_rms <= 1.0 and ph_rms <= 15.0 and abs(median_offset_db) <= 1.5)
    return dict(
        side=side,
        passed=passed,
        mag_rms_error_db=round(mag_rms, 3),
        phase_rms_error_deg=round(ph_rms, 2),
        level_offset_db=round(median_offset_db, 3),
        residual_delay_us=round(tau_res * 1e6, 2),
        checked_bins=int(np.sum(band)),
        subband_coverage=sub_cov,
        coverage_issues=bass_issues,
    )


def run_outdoor_session(
    cfg: SpeakerConfig,
    out_dir: Path,
    *,
    main_db: float | None = None,
    level_offset_db: float = 0.0,
    temperature_c: float | None = None,
    conditions: str = "",
    redo: str | None = None,
    only: str | None = None,
    confirm_scene: str | None = None,
    banks_dir: Path | None = None,
    min_snr_db: float = 20.0,
    engine_factory=None,
    prompt_fn=None,
    live_fsync: bool = True,
) -> dict:
    """Resumable outdoor capture runner with per-take loopback, sub-band, drift & sum QC."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fs = cfg.sample_rate
    eff_main = cfg.measurement.outdoor.default_main_db if main_db is None else float(main_db)
    eff_temp = cfg.measurement.listening.temperature_c if temperature_c is None else float(temperature_c)

    single_confirmed = bool(only is not None and confirm_scene is not None and only == confirm_scene)
    if confirm_scene is not None and not single_confirmed:
        raise ValueError("--confirm SCENE requires matching --only SCENE")
    if engine_factory is None and prompt_fn is None and not single_confirmed and not sys.stdin.isatty():
        raise ValueError("Live outdoor session requires an interactive terminal (or --only SCENE --confirm SCENE)")
    ask = input if prompt_fn is None else prompt_fn

    lb_dict = asdict(cfg.hardware.loopback)
    route = build_route(cfg)
    sess_path = out / "session.json"
    if sess_path.is_file():
        sess = json.loads(sess_path.read_text(encoding="utf-8"))
        if engine_factory is None and sess.get("mode") != "live":
            raise ValueError(f"Refusing to resume non-live session (mode={sess.get('mode')!r}) on live hardware")
        if abs(float(sess["main_db"]) - eff_main) > 0.05:
            raise ValueError(f"Session main_db mismatch: {sess['main_db']} vs {eff_main}")
        if sess.get("loopback_config") != lb_dict:
            raise ValueError("Session loopback_config mismatch")
        if abs(float(sess.get("level_offset_db", 0.0)) - float(level_offset_db)) > 0.05:
            raise ValueError("Session level_offset_db mismatch")
    else:
        sess = dict(
            version=2,
            project=cfg.project.slug,
            sample_rate=fs,
            ways=list(cfg.way_ids),
            mode="live" if engine_factory is None else "simulated-live",
            created_utc=datetime.now(timezone.utc).isoformat(),
            main_db=eff_main,
            level_offset_db=float(level_offset_db),
            temperature_c=eff_temp,
            conditions=conditions,
            loopback_config=lb_dict,
            route=[asdict(s) for s in route],
            completed={},
            retired=[],
            files={},
            playback_authorized=False,
        )
        atomic_json(sess_path, sess, fsync=live_fsync)

    route_by_scene = {s.scene: s for s in route}

    def _invalidate_dependents(changed_scene: str, reason: str) -> None:
        st_ch = route_by_scene.get(changed_scene)
        if st_ch is None or not st_ch.ways:
            return
        if st_ch.kind == "sum":
            deps = ("AUDIT",)
        elif changed_scene == "R-H000":
            deps = ("R-RETURN", "R-SUM", "L-SUM", "AUDIT")
        elif st_ch.side == "right":
            deps = ("R-SUM", "L-SUM", "AUDIT")
        elif st_ch.side == "left":
            deps = ("L-SUM", "AUDIT")
        else:
            deps = ("AUDIT",)
        for dep in deps:
            if dep in sess["completed"]:
                sess["retired"].append(
                    dict(scene=dep, invalidated_by=changed_scene, reason=reason, entry=sess["completed"].pop(dep))
                )

    if redo is not None and only is not None and redo != only:
        raise ValueError(f"--redo ({redo}) and --only ({only}) must match")
    if redo is not None:
        if redo not in route_by_scene:
            raise ValueError(f"Unknown stop scene to redo: {redo!r}")
        if redo in sess["completed"]:
            sess["retired"].append(dict(scene=redo, entry=sess["completed"].pop(redo)))
        _invalidate_dependents(redo, f"invalidated by --redo {redo}")
        atomic_json(sess_path, sess, fsync=live_fsync)
    if only is not None and only not in route_by_scene:
        raise ValueError(f"Unknown stop scene: {only!r}")

    def _save_wav(rel: str, data: np.ndarray) -> None:
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(p, fs, np.asarray(data, dtype=np.float32))
        sess["files"][rel] = sha256_file(p)

    sess.pop("_last_run_skipped", None)
    conv_d = cfg.hardware.loopback.converter_delay_samples
    lb_clip = cfg.hardware.loopback.clip_limit

    for idx_s, stop in enumerate(route, 1):
        if only is not None and stop.scene != only:
            continue
        if stop.scene in sess["completed"]:
            stale_bank = False
            if stop.kind == "sum" and banks_dir is not None:
                dp_chk = Path(banks_dir) / "design.json"
                if dp_chk.is_file():
                    cur_sha = sha256_file(dp_chk)
                    if sess["completed"][stop.scene].get("design_sha256") != cur_sha:
                        stale_bank = True
                        sess["retired"].append(
                            dict(scene=stop.scene, reason="crossover bank updated", entry=sess["completed"].pop(stop.scene))
                        )
                        _invalidate_dependents(stop.scene, f"{stop.scene} crossover bank updated")
                        atomic_json(sess_path, sess, fsync=live_fsync)
            if not stale_bank:
                if only is not None:
                    sess["_last_run_skipped"] = stop.scene
                continue

        if not stop.ways:
            if stop.kind == "audit":
                audit = verify_outdoor_archive(cfg, out, require_complete=True)
                if not audit["passed"]:
                    sess["last_qc_warning"] = dict(scene=stop.scene, issues="Archive audit failed", audit=audit)
                    atomic_json(sess_path, sess, fsync=live_fsync)
                    return sess
                sess["completed"][stop.scene] = dict(kind="audit", passed=True, audit=audit)
                sess.pop("last_qc_warning", None)
                atomic_json(sess_path, sess, fsync=live_fsync)
                continue
            if not single_confirmed:
                ans = ask(f"[{idx_s}/{len(route)}] {stop.scene} ({stop.kind.upper()}): {stop.notes}\nPress Enter (or 'q'): ").strip().lower()
                if ans == "q":
                    break
            sess["completed"][stop.scene] = dict(kind=stop.kind, confirmed_utc=datetime.now(timezone.utc).isoformat())
            atomic_json(sess_path, sess, fsync=live_fsync)
            continue

        if stop.kind == "sum":
            if banks_dir is None:
                raise ValueError(f"{stop.scene} requires --banks <exported_design_dir>")
            bdir_chk = Path(banks_dir)
            if not ((bdir_chk / "design.json").is_file() and (bdir_chk / "predicted-sum.npz").is_file()):
                raise FileNotFoundError(f"{stop.scene} --banks {bdir_chk} missing design.json / predicted-sum.npz")

        out_map = cfg.outputs_for_side(stop.side)
        active_chs = [out_map[w] for w in stop.ways]
        retired_cnt = sum(1 for r in sess["retired"] if r["scene"] == stop.scene)
        stop_root = out / "stops" / stop.scene
        disk_max = 0
        if stop_root.is_dir():
            for d in stop_root.iterdir():
                if d.is_dir() and d.name.startswith("attempt-"):
                    try:
                        disk_max = max(disk_max, int(d.name.split("-", 1)[1]))
                    except ValueError:
                        pass
        attempt_num = max(1 + retired_cnt, disk_max + 1)
        stop_level_offset = float(level_offset_db) + (-15.0 if stop.kind == "nearfield" else 0.0)

        while True:
            if not single_confirmed:
                ans = ask(
                    f"[{idx_s}/{len(route)}] {stop.scene} ({stop.side.upper()} CH {active_chs}) · "
                    f"az={stop.azimuth_deg:+.0f}° r={stop.radius_cm:.0f}cm h={stop.height_cm:.1f}cm\n"
                    f"  {stop.notes}\nType 'go'/Enter to capture, 's' skip, 'q' pause: "
                ).strip().lower()
                if ans == "q":
                    atomic_json(sess_path, sess, fsync=live_fsync)
                    return sess
                if ans == "s":
                    break

            attempt_dir = f"stops/{stop.scene}/attempt-{attempt_num:02d}"
            stop_qc = {}
            all_passed = True

            if stop.kind == "sum":
                assert banks_dir is not None
                multi, ref_sw, s_meta = prepare_sum_stimulus(
                    cfg, Path(banks_dir), stop.side, main_db=eff_main, level_offset_db=stop_level_offset,
                )
                outs_n = tuple(out_map[w] for w in cfg.way_ids)
                raw_sum_takes = []
                ctx = open_audio_loopback(cfg) if engine_factory is None else nullcontext((engine_factory(cfg), lambda: None, {"mode": "injected"}))
                with ctx as (eng, guard, _):
                    for _ in range(stop.repeats):
                        guard()
                        raw_sum_takes.append(eng.take(multi, outs_n, ref_wave=ref_sw, compute_timing=False))
                        guard()
                ver_list = []
                for rep, take in enumerate(raw_sum_takes, 1):
                    if take["timing"] is None:
                        take["timing"] = measure_loopback_offset(take["loopback"], take["loopback_drive"], converter_delay_samples=conv_d, clip_limit=lb_clip)
                    _save_wav(f"{attempt_dir}/sum_r{rep}_mic.wav", take["mic"])
                    _save_wav(f"{attempt_dir}/sum_r{rep}_lb.wav", take["loopback"])
                    ver = verify_sum_capture(
                        cfg, take["mic"], ref_sw, Path(banks_dir), stop.side,
                        origin_samples=take["timing"]["total_origin_samples"], meta=s_meta,
                    )
                    ver["timing"] = take["timing"]
                    ver_list.append(ver)
                sum_ok = all(v.get("passed", False) for v in ver_list)
                issues = [] if sum_ok else [f"{cfg.n_ways}-way sum mismatch"]
                stop_qc["SUM"] = dict(
                    kind=f"simultaneous_{cfg.n_ways}way_sum", outputs=list(outs_n),
                    meta=s_meta, repeats=ver_list, passed=sum_ok, issues=issues,
                )
                if not sum_ok:
                    all_passed = False

            elif stop.kind == "distortion":
                prepared_dist = []
                for wid in stop.ways:
                    ch = out_map[wid]
                    way = cfg.way(wid)
                    _, base_meta = synthesize_sweep(cfg, wid, main_db=eff_main, level_offset_db=stop_level_offset)
                    max_dig = -1.5 - float(base_meta["peak_dbfs"])
                    max_v = 20.0 * math.log10(0.95 * way.sweep.max_v_peak / max(float(base_meta["estimated_v_peak"]), 1e-9))
                    max_x = 20.0 * math.log10(0.95 * (100.0 * way.sweep.max_xmax_fraction) / max(float(base_meta["modeled_excursion_pct_xmax"]), 1e-9))
                    max_p = 10.0 * math.log10(0.95 * (0.25 * way.driver.power_long_w) / max(float(base_meta["estimated_power_per_driver_w"]), 1e-9))
                    max_off_db = float(min(max_dig, max_v, max_x, max_p))
                    step_stims = []
                    for s_idx, req_off in enumerate(stop.spl_steps_db, 1):
                        off_db = round(min(float(req_off), max_off_db) + stop_level_offset, 2)
                        wave, meta = synthesize_sweep(cfg, wid, main_db=eff_main, level_offset_db=off_db)
                        step_stims.append((s_idx, float(req_off), off_db, wave, meta))
                    mt_wave, mt_meta = safe_multitone_stimulus(cfg, wid, main_db=eff_main, target_spl_db=85.0 + stop_level_offset)
                    prepared_dist.append((wid, ch, step_stims, mt_wave, mt_meta))

                raw_dist = {}
                ctx = open_audio_loopback(cfg) if engine_factory is None else nullcontext((engine_factory(cfg), lambda: None, {"mode": "injected"}))
                with ctx as (eng, guard, _):
                    for wid, ch, step_stims, mt_wave, mt_meta in prepared_dist:
                        s_takes = []
                        for s_idx, req_off, off_db, wave, meta in step_stims:
                            guard()
                            s_takes.append((s_idx, req_off, off_db, wave, meta, eng.take(wave, ch, compute_timing=False)))
                            guard()
                        guard()
                        mt_take = eng.take(mt_wave, ch, compute_timing=False)
                        guard()
                        raw_dist[wid] = (s_takes, mt_wave, mt_meta, mt_take)

                for wid, (s_takes, mt_wave, mt_meta, mt_take) in raw_dist.items():
                    step_reports, dist_issues, lags = [], [], []
                    for s_idx, req_off, off_db, wave, meta, take in s_takes:
                        if take["timing"] is None:
                            take["timing"] = measure_loopback_offset(take["loopback"], take["loopback_drive"], converter_delay_samples=conv_d, clip_limit=lb_clip)
                        _save_wav(f"{attempt_dir}/{wid}_step{s_idx}_mic.wav", take["mic"])
                        _save_wav(f"{attempt_dir}/{wid}_step{s_idx}_lb.wav", take["loopback"])
                        lags.append(float(take["timing"]["measured_lag_samples"]))
                        if float(take["timing"]["correlation"]) < 0.99:
                            dist_issues.append(f"step{s_idx} weak loopback corr")
                        thd = extract_farina_thd(
                            take["mic"], wave, sweep_hz=tuple(meta["sweep_hz"]), seconds=meta["seconds"],
                            origin_samples=take["timing"]["total_origin_samples"], lead_s=meta["lead_s"], fs=fs,
                        )
                        if float(thd["median_snr_db"]) < min_snr_db:
                            dist_issues.append(f"step{s_idx} low SNR {thd['median_snr_db']:.1f} dB")
                        fin_thd = thd["thd_pct"][np.isfinite(thd["thd_pct"])]
                        step_reports.append(dict(
                            requested_offset_db=float(req_off), level_offset_db=float(off_db),
                            median_snr_db=thd["median_snr_db"],
                            median_thd_pct=round(float(np.median(fin_thd)), 3) if len(fin_thd) else None,
                            timing=take["timing"],
                        ))
                    if mt_take["timing"] is None:
                        mt_take["timing"] = measure_loopback_offset(mt_take["loopback"], mt_take["loopback_drive"], converter_delay_samples=conv_d, clip_limit=lb_clip)
                    _save_wav(f"{attempt_dir}/{wid}_multitone_mic.wav", mt_take["mic"])
                    _save_wav(f"{attempt_dir}/{wid}_multitone_lb.wav", mt_take["loopback"])
                    lags.append(float(mt_take["timing"]["measured_lag_samples"]))
                    if float(mt_take["timing"]["correlation"]) < 0.99:
                        dist_issues.append("multitone weak loopback corr")
                    if lags and (max(lags) - min(lags)) > 0.25:
                        dist_issues.append(f"loopback jitter {max(lags) - min(lags):.3f}")
                    mt_res = analyze_multitone(mt_take["mic"], mt_meta, origin_samples=mt_take["timing"]["total_origin_samples"])
                    if float(mt_res["tdn_db"]) > -15.0:
                        dist_issues.append(f"multitone poor TD+N ({mt_res['tdn_db']:.1f} dB)")
                    way_ok = len(dist_issues) == 0
                    stop_qc[wid] = dict(
                        kind="distortion", steps=step_reports, multitone_td_pct=round(float(mt_res["td_pct"]), 3),
                        multitone_target_spl_db=round(float(mt_meta["target_spl_db"]), 2),
                        multitone_timing=mt_take["timing"], passed=way_ok, issues=dist_issues,
                    )
                    if not way_ok:
                        all_passed = False

            else:
                prepared_ways = [
                    (wid, out_map[wid], *synthesize_sweep(cfg, wid, main_db=eff_main, level_offset_db=stop_level_offset))
                    for wid in stop.ways
                ]
                raw_way_takes = {}
                ctx = open_audio_loopback(cfg) if engine_factory is None else nullcontext((engine_factory(cfg), lambda: None, {"mode": "injected"}))
                with ctx as (eng, guard, _):
                    for wid, ch, wave, meta in prepared_ways:
                        takes = []
                        for _ in range(stop.repeats):
                            guard()
                            takes.append(eng.take(wave, ch, compute_timing=False))
                            guard()
                        raw_way_takes[wid] = (wave, meta, takes)

                ref_amb_by_way: dict[str, float] = {}
                if "R-H000" in sess["completed"]:
                    ref_qc_rel = sess["completed"]["R-H000"].get("qc_file")
                    if ref_qc_rel and (out / ref_qc_rel).is_file():
                        ref_qc_data = json.loads((out / ref_qc_rel).read_text(encoding="utf-8"))
                        for rw, rinfo in ref_qc_data.get("ways", {}).items():
                            if isinstance(rinfo, dict) and rinfo.get("max_ambient_dbfs") is not None:
                                ref_amb_by_way[rw] = float(rinfo["max_ambient_dbfs"])

                for wid, (wave, meta, takes) in raw_way_takes.items():
                    for rep, take in enumerate(takes, 1):
                        if take["timing"] is None:
                            take["timing"] = measure_loopback_offset(take["loopback"], take["loopback_drive"], converter_delay_samples=conv_d, clip_limit=lb_clip)
                        _save_wav(f"{attempt_dir}/{wid}_r{rep}_mic.wav", take["mic"])
                        _save_wav(f"{attempt_dir}/{wid}_r{rep}_lb.wav", take["loopback"])
                    is_null = stop.kind in ("horiz", "flank") and _is_directional_null(cfg, wid, stop.azimuth_deg)
                    is_off = (abs(float(stop.azimuth_deg)) >= 45.0) or (abs(float(stop.elevation_deg)) >= 10.0)
                    qc = _qc_way_repeats(
                        cfg, wid, [wave] * len(takes), [meta] * len(takes), takes,
                        min_snr_db=min_snr_db, allow_dipole_null=is_null,
                        ground_plane=stop.kind == "ground", off_axis=is_off,
                        ref_ambient_dbfs=ref_amb_by_way.get(wid),
                    )
                    qc["level_offset_db"] = round(stop_level_offset, 2)
                    stop_qc[wid] = qc
                    if not qc["passed"]:
                        all_passed = False

            qc_rel = f"{attempt_dir}/qc.json"
            qc_payload = dict(
                scene=stop.scene, attempt=attempt_num, level_offset_db=round(stop_level_offset, 2),
                all_passed=all_passed, ways=stop_qc, captured_utc=datetime.now(timezone.utc).isoformat(),
            )
            (out / qc_rel).parent.mkdir(parents=True, exist_ok=True)
            atomic_json(out / qc_rel, qc_payload, fsync=live_fsync)
            sess["files"][qc_rel] = sha256_file(out / qc_rel)

            if all_passed:
                comp_entry = dict(attempt=attempt_num, qc_file=qc_rel, passed=True)
                if stop.kind == "sum" and "SUM" in stop_qc:
                    comp_entry["design_sha256"] = stop_qc["SUM"]["meta"].get("design_sha256")
                sess["completed"][stop.scene] = comp_entry
                _invalidate_dependents(stop.scene, f"invalidated by new capture of {stop.scene}")
                sess.pop("last_qc_warning", None)
                atomic_json(sess_path, sess, fsync=live_fsync)
                break

            issues_txt = "; ".join(f"{w}: {', '.join(q['issues'])}" for w, q in stop_qc.items() if q["issues"])
            if single_confirmed:
                sess["retired"].append(dict(scene=stop.scene, attempt=attempt_num, qc_file=qc_rel, reason=issues_txt))
                sess["last_qc_warning"] = dict(scene=stop.scene, attempt=attempt_num, qc_file=qc_rel, issues=issues_txt)
                atomic_json(sess_path, sess, fsync=live_fsync)
                return sess
            choice = ask(f"  QC WARNING on {stop.scene} ({issues_txt}).\n  [r]eshoot / [a]ccept / [q]uit: ").strip().lower()
            if choice == "r":
                sess["retired"].append(dict(scene=stop.scene, attempt=attempt_num, qc_file=qc_rel, reason=issues_txt))
                attempt_num += 1
                atomic_json(sess_path, sess, fsync=live_fsync)
                continue
            if choice == "a":
                sess["completed"][stop.scene] = dict(attempt=attempt_num, qc_file=qc_rel, passed=False, override=issues_txt)
                atomic_json(sess_path, sess, fsync=live_fsync)
                break
            sess["retired"].append(dict(scene=stop.scene, attempt=attempt_num, qc_file=qc_rel, reason=issues_txt))
            sess["last_qc_warning"] = dict(scene=stop.scene, attempt=attempt_num, qc_file=qc_rel, issues=issues_txt)
            atomic_json(sess_path, sess, fsync=live_fsync)
            return sess

    return sess


def _deconvolve_stop_way(
    cfg: SpeakerConfig,
    out_dir: Path,
    attempt_dir: str,
    way_id: str,
    repeats: int,
    *,
    main_db: float,
    converter_delay_samples: float,
    loopback_gain: float,
    level_offset_db: float = 0.0,
    hz_grid: np.ndarray = CANONICAL_HZ,
    cal_tuple: tuple[np.ndarray, np.ndarray] | None = None,
    wide_post_ms: float = 14.0,
    tight_post_ms: float | None = None,
    allow_low_snr_null: bool = False,
    ground_plane: bool = False,
    return_arrival: bool = False,
):
    fs = cfg.sample_rate
    way = cfg.way(way_id)
    assert way.qc is not None
    qc_spec = way.qc
    wave, meta = synthesize_sweep(cfg, way_id, main_db=main_db, level_offset_db=level_offset_db)
    peak = float(np.max(np.abs(wave)))
    lb_drive = (wave * (loopback_gain / max(peak, 1e-12))).astype(np.float32)

    h_list, ok_list, ir_windows, med_snrs, gp_decs, arrivals = [], [], [], [], [], []
    sub_pre, sub_post, sub_blend = qc_spec.sub_window if qc_spec.sub_window else (None, None, None)

    for rep in range(1, repeats + 1):
        mic_p = out_dir / attempt_dir / f"{way_id}_r{rep}_mic.wav"
        lb_p = out_dir / attempt_dir / f"{way_id}_r{rep}_lb.wav"
        if not (mic_p.is_file() and lb_p.is_file()):
            continue
        mic = load_wav_mono(mic_p, expected_fs=fs)
        lb = load_wav_mono(lb_p, expected_fs=fs)
        tm = measure_loopback_offset(
            lb, lb_drive, converter_delay_samples=converter_delay_samples,
            clip_limit=cfg.hardware.loopback.clip_limit,
        )
        dec = deconvolve_linear(
            mic, wave, sweep_hz=tuple(meta["sweep_hz"]),
            origin_samples=tm["total_origin_samples"], lead_s=meta["lead_s"], fs=fs,
        )
        direct_idx = find_direct_arrival_index(dec["ir"], search_start=0, search_ms=60.0, fs=fs)
        arrivals.append(subsample_arrival_index(dec["ir"], search_start=0, search_ms=60.0, fs=fs))
        h_gated = fdw_transfer_from_ir(
            dec["ir"], hz_grid, direct_idx=direct_idx, pre_ms=1.5, pre_ms_wide=qc_spec.wide_pre_ms,
            wide_post_ms=wide_post_ms, tight_post_ms=tight_post_ms, blend_hz=None,
            sub_pre_ms=sub_pre, sub_post_ms=sub_post, sub_blend_hz=sub_blend, fs=fs,
        )
        if cal_tuple is not None:
            h_gated = calibration.apply_cal_curve(hz_grid, h_gated, cal_tuple[0], cal_tuple[1])
        lo_s, hi_s = float(meta["sweep_hz"][0]), float(meta["sweep_hz"][1])
        ib_m = (dec["freq"] >= lo_s * 1.1) & (dec["freq"] <= hi_s * 0.9) & (dec["power_rel"] >= 1e-4)
        med_snrs.append(float(np.median(dec["snr_db"][ib_m])) if np.any(ib_m) else -99.0)
        u_interp = np.interp(hz_grid, dec["freq"], dec["usable"].astype(float)) >= 0.5
        h_list.append(h_gated)
        ok_list.append(u_interp)
        gp_decs.append(dec)
        ir_windows.append(dec["ir"])

    if not h_list:
        raise FileNotFoundError(f"No takes found for {attempt_dir}/{way_id}")

    phase_reliable = (not allow_low_snr_null) or (min(med_snrs) >= 25.0)
    drifts = [0.0] * len(h_list)
    if len(ir_windows) >= 2 and phase_reliable:
        max_drift = qc_spec.max_drift_samples
        for rep_i, ir_o in enumerate(ir_windows[1:], 2):
            drift, _ = direct_ir_drift_samples(ir_windows[0], ir_o, fs=fs)
            if abs(drift) > max_drift:
                raise ValueError(f"Acoustic arrival drift {drift:+.2f} samp on {attempt_dir}/{way_id} rep {rep_i}")
            drifts[rep_i - 1] = float(drift)
        mean_drift = float(np.mean(drifts))
        for idx_h in range(len(h_list)):
            rel = drifts[idx_h] - mean_drift
            if abs(rel) > 1e-9:
                h_list[idx_h] = h_list[idx_h] * np.exp(+2j * np.pi * hz_grid * (rel / float(fs)))

    h_stack = np.stack(h_list, axis=0)
    h_mean = np.mean(h_stack, axis=0)
    ok_all = np.all(np.stack(ok_list, axis=0), axis=0)
    if len(gp_decs) >= 2 and qc_spec.gp_bass_hz is not None and qc_spec.sub_window is not None:
        breeze_d = drifts[1] if len(drifts) >= 2 else 0.0
        band, scores = gated_bass_quality(cfg, way_id, gp_decs, hz_grid, repeat_drift_samples=breeze_d)
        if scores.shape[1] > 0:
            ok_all[band] = np.all(scores >= 20.0, axis=0)
    if allow_low_snr_null and np.any(~ok_all):
        rms_ub = np.sqrt(np.mean(np.abs(h_stack) ** 2, axis=0))
        h_mean = np.where(ok_all, h_mean, rms_ub.astype(complex))
    if return_arrival:
        return h_mean, ok_all, float(np.mean(arrivals))
    return h_mean, ok_all


def _interp_missing_angles(angles: np.ndarray, resp: np.ndarray, present: np.ndarray) -> np.ndarray:
    out = resp.copy()
    if np.all(present):
        return out
    idx_ok = np.flatnonzero(present)
    if len(idx_ok) == 0:
        raise ValueError("Driver has zero measured angles")
    order = np.argsort(angles[idx_ok])
    ang_s = angles[idx_ok][order]
    r_s = resp[idx_ok[order]]
    mag_s = np.abs(r_s)
    ang_ph = np.unwrap(np.angle(r_s), axis=0)
    for k in np.flatnonzero(~present):
        a = float(angles[k])
        m_i = np.array([float(np.interp(a, ang_s, mag_s[:, fi])) for fi in range(resp.shape[1])])
        p_i = np.array([float(np.interp(a, ang_s, ang_ph[:, fi])) for fi in range(resp.shape[1])])
        out[k] = m_i * np.exp(1j * p_i)
    return out


def _estimate_relative_delay_and_polarity(
    f_band: np.ndarray,
    h_a: np.ndarray,
    h_b: np.ndarray,
    *,
    max_delay_ms: float = 3.0,
) -> tuple[float, int, float]:
    cross = h_a * np.conj(h_b)
    unit = cross / np.maximum(np.abs(cross), 1e-15)
    taus = np.linspace(-max_delay_ms * 1e-3, max_delay_ms * 1e-3, 1201)
    proj = np.real(np.exp(2j * np.pi * np.outer(taus, f_band)) @ np.conj(unit)) / max(len(f_band), 1)
    idx = int(np.argmax(np.abs(proj)))
    tau = float(taus[idx])
    dt = (taus[1] - taus[0]) * 2.0
    taus_fine = np.linspace(tau - dt, tau + dt, 201)
    proj_fine = np.real(np.exp(2j * np.pi * np.outer(taus_fine, f_band)) @ np.conj(unit)) / max(len(f_band), 1)
    idx_f = int(np.argmax(np.abs(proj_fine)))
    val = float(proj_fine[idx_f])
    return float(taus_fine[idx_f]), (1 if val >= 0.0 else -1), abs(val)


def extract_distortion_limits(
    cfg: SpeakerConfig,
    out_dir: Path,
    sess: dict,
    *,
    scene: str = "R-DIST",
    cal_tuple: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Extract distortion-limited minimum crossover frequencies from `R-DIST` for all upper ways."""
    comp = sess.get("completed", {}).get(scene)
    if not comp:
        return {}, []
    route_by_scene = {s["scene"]: s for s in sess["route"]}
    stop = route_by_scene[scene]
    attempt_dir = f"stops/{scene}/attempt-{comp['attempt']:02d}"
    main_db = float(sess["main_db"])
    conv_d = float(sess["loopback_config"]["converter_delay_samples"])
    lb_gain = float(sess["loopback_config"].get("drive_gain", cfg.hardware.loopback.drive_gain))
    fs = cfg.sample_rate

    steps = list(stop.get("spl_steps_db", ()))
    if not steps:
        return {}, []
    qc_path = out_dir / attempt_dir / "qc.json"
    qc_data = json.loads(qc_path.read_text(encoding="utf-8")) if qc_path.is_file() else {}
    cal_fn = (
        (lambda q_hz, tr: calibration.apply_cal_curve(q_hz, tr, cal_tuple[0], cal_tuple[1]))
        if cal_tuple is not None
        else None
    )

    limits: dict[str, float] = {}
    warnings: list[str] = []
    for way in cfg.ways[1:]:
        wid = way.id
        assert way.qc is not None
        if wid not in stop["ways"] or way.qc.distortion_search_hz is None:
            continue
        search_band = way.qc.distortion_search_hz
        thresh = way.qc.max_thd_pct
        way_steps = qc_data.get("ways", {}).get(wid, {}).get("steps", [])
        for step_idx in range(1, len(steps) + 1):
            mic_p = out_dir / attempt_dir / f"{wid}_step{step_idx}_mic.wav"
            lb_p = out_dir / attempt_dir / f"{wid}_step{step_idx}_lb.wav"
            if not (mic_p.is_file() and lb_p.is_file()):
                continue
            off_db = float(way_steps[step_idx - 1]["level_offset_db"]) if len(way_steps) >= step_idx else float(steps[step_idx - 1])
            wave, meta = synthesize_sweep(cfg, wid, main_db=main_db, level_offset_db=off_db)
            peak = float(np.max(np.abs(wave)))
            lb_drive = (wave * (lb_gain / max(peak, 1e-12))).astype(np.float32)
            mic = load_wav_mono(mic_p, expected_fs=fs)
            lb = load_wav_mono(lb_p, expected_fs=fs)
            tm = measure_loopback_offset(lb, lb_drive, converter_delay_samples=conv_d, clip_limit=cfg.hardware.loopback.clip_limit)
            thd = extract_farina_thd(
                mic, wave, sweep_hz=tuple(meta["sweep_hz"]), seconds=meta["seconds"],
                origin_samples=tm["total_origin_samples"], lead_s=meta["lead_s"], cal_fn=cal_fn, fs=fs,
            )
            rec = recommend_min_crossover_hz(thd["hz"], thd["thd_pct"], max_thd_pct=thresh, search_band=search_band)
            step_lim = None
            if rec.get("min_clean_hz") is not None:
                step_lim = round(float(rec["min_clean_hz"]), 1)
            elif rec.get("status") == "exceeds_limit_at_top":
                step_lim = float(search_band[1])
                warnings.append(f"{wid} step {step_idx}: THD exceeded {thresh}% across {search_band}")
            if step_lim is not None:
                limits[wid] = max(limits.get(wid, 0.0), step_lim)
    return limits, warnings


def fit_left_right_trims(
    cfg: SpeakerConfig,
    out_dir: Path,
    sess: dict,
    *,
    hz_grid: np.ndarray = CANONICAL_HZ,
    cal_tuple: tuple[np.ndarray, np.ndarray] | None = None,
    max_trim_db: float = 3.0,
) -> dict:
    """Compute per-way Left-vs-Right sensitivity trims and delay-removed polarity consistency."""
    route_by_scene = {s["scene"]: s for s in sess["route"]}
    comp = sess.get("completed", {})
    main_db = float(sess["main_db"])
    lvl_off = float(sess.get("level_offset_db", 0.0))
    conv_d = float(sess["loopback_config"]["converter_delay_samples"])
    lb_gain = float(sess["loopback_config"].get("drive_gain", cfg.hardware.loopback.drive_gain))
    temp_c = float(sess.get("temperature_c", cfg.measurement.listening.temperature_c))

    gp_ways = set(cfg.measurement.outdoor.ground_plane.ways)
    trims_db = {w: 0.0 for w in cfg.way_ids}
    details = {}
    warnings = []

    for idx, way in enumerate(cfg.ways):
        wid = way.id
        primary = ("L-GP", "R-GP") if (idx == 0 and wid in gp_ways) else ("L-H000", "R-H000")
        fallback = ("L-H000", "R-H000") if primary == ("L-GP", "R-GP") else ("L-GP", "R-GP")
        pair_use = None
        for l_sc, r_sc in (primary, fallback):
            if l_sc in comp and r_sc in comp and wid in route_by_scene[l_sc]["ways"] and wid in route_by_scene[r_sc]["ways"]:
                pair_use = (l_sc, r_sc)
                break
        if pair_use is None:
            details[wid] = dict(matched=False, trim_db=0.0, source=None)
            continue

        # Derive clean interior comparison band for this way.
        b_lo = max(35.0, way.sweep.start_hz * 1.4) if idx == 0 else float(np.median(cfg.crossover.transitions[idx - 1].grid_hz)) * 1.2
        b_hi = min(12000.0, way.sweep.end_hz * 0.7) if idx == cfg.n_ways - 1 else float(np.median(cfg.crossover.transitions[idx].grid_hz)) * 0.85
        if b_hi <= b_lo * 1.3:
            b_lo, b_hi = way.sweep.start_hz * 1.2, way.sweep.end_hz * 0.8

        l_sc, r_sc = pair_use
        l_st, r_st = route_by_scene[l_sc], route_by_scene[r_sc]
        l_dir = f"stops/{l_sc}/attempt-{comp[l_sc]['attempt']:02d}"
        r_dir = f"stops/{r_sc}/attempt-{comp[r_sc]['attempt']:02d}"
        is_gp = l_st["kind"] == "ground"
        tight_ms = None if is_gp else _reflection_free_gate_ms(cfg, wid, l_st["radius_cm"], l_st["height_cm"], temperature_c=temp_c)
        wide_ms = 25.0 if is_gp else 14.0
        hl, okl = _deconvolve_stop_way(
            cfg, out_dir, l_dir, wid, l_st["repeats"],
            main_db=main_db, converter_delay_samples=conv_d, loopback_gain=lb_gain,
            level_offset_db=lvl_off, hz_grid=hz_grid, cal_tuple=cal_tuple,
            wide_post_ms=wide_ms, tight_post_ms=tight_ms, ground_plane=is_gp,
        )
        hr, okr = _deconvolve_stop_way(
            cfg, out_dir, r_dir, wid, r_st["repeats"],
            main_db=main_db, converter_delay_samples=conv_d, loopback_gain=lb_gain,
            level_offset_db=lvl_off, hz_grid=hz_grid, cal_tuple=cal_tuple,
            wide_post_ms=wide_ms, tight_post_ms=tight_ms, ground_plane=is_gp,
        )
        m = okl & okr & (hz_grid >= b_lo) & (hz_grid <= b_hi)
        if np.sum(m) < 4:
            details[wid] = dict(matched=False, trim_db=0.0, source=list(pair_use))
            continue
        delta_db = float(np.median(
            20.0 * np.log10(np.maximum(np.abs(hr[m]), 1e-12))
            - 20.0 * np.log10(np.maximum(np.abs(hl[m]), 1e-12))
        ))
        rel_tau_s, pol_sign, pol_coh = _estimate_relative_delay_and_polarity(hz_grid[m], hl[m], hr[m])
        pol_ok = bool(pol_sign > 0)
        if not pol_ok:
            warnings.append(f"{wid}: possible L/R polarity inversion between {l_sc} and {r_sc}")
        if abs(delta_db) > 2.0:
            warnings.append(f"{wid}: large L/R level mismatch ({delta_db:+.2f} dB)")
        clamped = float(np.clip(delta_db, -max_trim_db, max_trim_db))
        trims_db[wid] = round(clamped, 3)
        details[wid] = dict(
            matched=True,
            source=list(pair_use),
            raw_right_minus_left_db=round(delta_db, 3),
            applied_left_trim_db=round(clamped, 3),
            relative_delay_us=round(rel_tau_s * 1e6, 2),
            polarity_coherence=round(pol_coh, 4),
            polarity_consistent=pol_ok,
        )
    return dict(left_trims_db=trims_db, per_way=details, warnings=warnings)


def _calibrate_ground_plane_physics(
    cfg: SpeakerConfig,
    hz: np.ndarray,
    h_resp: np.ndarray,
    h_valid_all: np.ndarray,
    idx0: int,
    *,
    sdir: Path,
    gp_dir: str,
    gp_st: dict,
    el_st: dict,
    main_db: float,
    conv_d: float,
    lb_gain: float,
    lvl_off: float,
    temp_c: float,
    cal_tuple: tuple[np.ndarray, np.ndarray] | None,
) -> dict | None:
    """Calibrate half-space slab factor & radial offset from 2 configured distinct-height GP ways."""
    cal_ways = cfg.measurement.outdoor.ground_plane.calibration_ways
    if len(cal_ways) != 2 or not all(w in gp_st["ways"] for w in cal_ways):
        return None
    w_a, w_b = cal_ways
    ia, ib = cfg.way_index(w_a), cfg.way_index(w_b)
    c_sound = 331.3 + 0.606 * float(temp_c)
    r0 = float(el_st["radius_cm"]) / 100.0
    h0 = float(el_st["height_cm"]) / 100.0
    rgp = float(gp_st["radius_cm"]) / 100.0

    ha_gp, oka = _deconvolve_stop_way(
        cfg, sdir, gp_dir, w_a, gp_st["repeats"],
        main_db=main_db, converter_delay_samples=conv_d, loopback_gain=lb_gain,
        level_offset_db=lvl_off, hz_grid=hz, cal_tuple=cal_tuple,
        wide_post_ms=25.0, tight_post_ms=4.0, ground_plane=True,
    )
    hb_gp, okb = _deconvolve_stop_way(
        cfg, sdir, gp_dir, w_b, gp_st["repeats"],
        main_db=main_db, converter_delay_samples=conv_d, loopback_gain=lb_gain,
        level_offset_db=lvl_off, hz_grid=hz, cal_tuple=cal_tuple,
        wide_post_ms=25.0, tight_post_ms=4.0, ground_plane=True,
    )
    try:
        spl_a = splice_ground_plane(
            hz, h_resp[ia, idx0], ha_gp, stable_el=h_valid_all[ia], stable_gp=oka,
            overlap_hz=(650.0, 1500.0), splice_hz=(650.0, 1500.0), allow_polarity_flip=False,
        )
        spl_b = splice_ground_plane(
            hz, h_resp[ib, idx0], hb_gp, stable_el=h_valid_all[ib], stable_gp=okb,
            overlap_hz=(500.0, 950.0), splice_hz=(500.0, 950.0), allow_polarity_flip=False,
        )
    except ValueError:
        return None

    za, zb = cfg.way(w_a).height_m, cfg.way(w_b).height_m
    d0_a, dgp_a = math.hypot(r0, h0 - za), math.hypot(rgp, za)
    d0_b, dgp_b = math.hypot(r0, h0 - zb), math.hypot(rgp, zb)
    dt_a_us = (d0_a - dgp_a) / c_sound * 1e6
    dt_b_us = (d0_b - dgp_b) / c_sound * 1e6
    if (
        abs(spl_a["delay_us"] - dt_a_us) > 180.0
        or abs(spl_b["delay_us"] - dt_b_us) > 180.0
        or spl_a["coherence"] < 0.95
        or spl_b["coherence"] < 0.95
    ):
        return None
    dr_a = ((d0_a - spl_a["delay_us"] * 1e-6 * c_sound) - dgp_a) / max(rgp / dgp_a, 1e-6)
    dr_b = ((d0_b - spl_b["delay_us"] * 1e-6 * c_sound) - dgp_b) / max(rgp / dgp_b, 1e-6)
    if abs(dr_a - dr_b) > 0.04:
        return None
    dr_gp = 0.5 * (dr_a + dr_b)
    dgp_a_cal = math.hypot(rgp + dr_gp, za)
    alpha_slab = (10.0 ** (spl_a["gain_db"] / 20.0)) * (d0_a / max(dgp_a_cal, 1e-6))
    if not (0.40 <= alpha_slab <= 0.62):
        return None
    return dict(
        alpha_slab=float(alpha_slab),
        alpha_slab_db=round(20.0 * math.log10(alpha_slab), 3),
        dr_gp_m=float(dr_gp),
        dr_gp_cm=round(dr_gp * 100.0, 2),
        cal_ways=[w_a, w_b],
        r0_m=r0,
        h0_m=h0,
        rgp_m=rgp,
        c_sound=c_sound,
    )


def load_outdoor_spatial_dataset(
    cfg: SpeakerConfig,
    session_dir: Path,
    *,
    cal_file: Path | None = None,
    windscreen_cal_file: Path | None = None,
    allow_partial: bool = False,
    ignore_distortion_limits: bool = False,
    hz: np.ndarray = CANONICAL_HZ,
) -> dict:
    """Load an outdoor session into a calibrated, FDW-gated, GP-spliced `SpatialDriverSet`."""
    sdir = Path(session_dir)
    sess = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
    comp = sess.get("completed", {})
    route_by_scene = {s["scene"]: s for s in sess["route"]}
    main_db = float(sess["main_db"])
    lvl_off = float(sess.get("level_offset_db", 0.0))
    conv_d = float(sess["loopback_config"]["converter_delay_samples"])
    lb_gain = float(sess["loopback_config"].get("drive_gain", cfg.hardware.loopback.drive_gain))
    temp_c = float(sess.get("temperature_c", cfg.measurement.listening.temperature_c))
    c_sound = 331.3 + 0.606 * temp_c
    fs = cfg.sample_rate
    n_w = cfg.n_ways

    eff_cal = cfg.cal_file_path() if cal_file is None else Path(cal_file)
    cal_tuple = None
    cal_meta = dict(applied=False, file=None, sha256=None)
    if eff_cal is not None and eff_cal.is_file():
        cal_tuple = calibration.load_calibration_curve(eff_cal)
        cal_meta = dict(applied=True, file=str(eff_cal), sha256=sha256_file(eff_cal))
    elif sess.get("mode") == "live" and cfg.hardware.microphone.cal_file is not None:
        raise FileNotFoundError(f"Live session requires configured mic calibration file: {eff_cal}")

    eff_wind = cfg.windscreen_cal_path() if windscreen_cal_file is None else Path(windscreen_cal_file)
    wind_meta = dict(applied=False, file=None, sha256=None)
    if eff_wind is not None:
        if not eff_wind.is_file():
            raise FileNotFoundError(f"Windscreen calibration file not found: {eff_wind}")
        w_tuple = calibration.load_calibration_curve(eff_wind)
        cal_tuple = w_tuple if cal_tuple is None else calibration.combine_cal_curves(cal_tuple, w_tuple)
        wind_meta = dict(applied=True, file=str(eff_wind), sha256=sha256_file(eff_wind))

    h_stops = [route_by_scene[sc] for sc in comp if sc in route_by_scene and route_by_scene[sc]["side"] == "right" and route_by_scene[sc]["kind"] in ("horiz", "flank")]
    v_stops = [route_by_scene[sc] for sc in comp if sc in route_by_scene and route_by_scene[sc]["side"] == "right" and route_by_scene[sc]["kind"] == "vert"]
    st_stops = [route_by_scene[sc] for sc in comp if sc in route_by_scene and route_by_scene[sc]["side"] == "right" and route_by_scene[sc]["kind"] == "standing"]
    st_stops.sort(key=lambda s: s["scene"])

    if "R-H000" not in comp:
        raise ValueError("Design requires completed on-axis reference stop R-H000")
    if not any(abs(float(s["elevation_deg"])) < 1e-6 for s in v_stops):
        v_stops.append(route_by_scene["R-H000"])
    if cfg.measurement.outdoor.ground_plane.enabled and "R-GP" not in comp:
        raise ValueError("Design requires completed ground-plane stop R-GP")

    h_az_vals = [float(s["azimuth_deg"]) for s in h_stops]
    v_el_nonzero = [s for s in v_stops if abs(float(s["elevation_deg"])) > 1e-6]
    if len(h_stops) < 3 or (max(h_az_vals) - min(h_az_vals)) < 60.0:
        raise ValueError(f"Incomplete horizontal Spinorama: need >=3 stops spanning >=60 deg (got {h_az_vals})")
    if len(v_el_nonzero) < 2:
        raise ValueError(f"Incomplete vertical arc: need >=2 non-zero elevation stops (got {len(v_el_nonzero)})")

    if not allow_partial and sess.get("mode") == "live":
        req_right = [s.scene for s in build_route(cfg) if s.side == "right" and s.kind in ("ground", "horiz", "flank", "vert")]
        if cfg.measurement.outdoor.distortion.enabled and not ignore_distortion_limits:
            req_right.append("R-DIST")
        missing_live = [sc for sc in req_right if sc not in comp]
        if missing_live:
            raise ValueError(f"Incomplete live campaign; missing stops: {missing_live} (or pass --allow-partial)")

    h_stops.sort(key=lambda s: float(s["azimuth_deg"]))
    v_stops.sort(key=lambda s: float(s["elevation_deg"]))
    h_angles = np.array([float(s["azimuth_deg"]) for s in h_stops], dtype=float)
    v_angles = np.array([float(s["elevation_deg"]) for s in v_stops], dtype=float)
    idx0 = int(np.argmin(np.abs(h_angles)))

    h_resp = np.zeros((n_w, len(h_stops), len(hz)), dtype=complex)
    h_ok_ang = np.zeros((n_w, len(h_stops), len(hz)), dtype=bool)
    h_present = np.zeros((n_w, len(h_stops)), dtype=bool)
    h_valid_all = np.ones((n_w, len(hz)), dtype=bool)
    h_arrivals: dict[tuple[str, str], float] = {}

    for ai, st in enumerate(h_stops):
        adir = f"stops/{st['scene']}/attempt-{comp[st['scene']]['attempt']:02d}"
        for wi, way in enumerate(cfg.ways):
            if way.id in st["ways"]:
                tight_ms = _reflection_free_gate_ms(cfg, way.id, st["radius_cm"], st["height_cm"], temperature_c=temp_c)
                is_null = _is_directional_null(cfg, way.id, st["azimuth_deg"])
                hr, ok, arr_s = _deconvolve_stop_way(
                    cfg, sdir, adir, way.id, st["repeats"],
                    main_db=main_db, converter_delay_samples=conv_d, loopback_gain=lb_gain,
                    level_offset_db=lvl_off, hz_grid=hz, cal_tuple=cal_tuple,
                    wide_post_ms=14.0, tight_post_ms=tight_ms, allow_low_snr_null=is_null, return_arrival=True,
                )
                h_resp[wi, ai] = hr
                h_ok_ang[wi, ai] = ok
                h_present[wi, ai] = True
                h_arrivals[(st["scene"], way.id)] = arr_s
                if ai == idx0:
                    h_valid_all[wi] = ok

    meas_r_m = float(route_by_scene["R-H000"]["radius_cm"]) / 100.0
    meas_h_m = float(route_by_scene["R-H000"]["height_cm"]) / 100.0
    ref_way_ids = [w.id for w in cfg.ways[-min(2, n_w) :]]
    ref_way_offsets_m: dict[str, float] = {}
    for rw in ref_way_ids:
        if ("R-H000", rw) in h_arrivals:
            d_nom = math.hypot(meas_r_m, meas_h_m - cfg.way(rw).height_m)
            ref_way_offsets_m[rw] = (h_arrivals[("R-H000", rw)] / float(fs)) * c_sound - d_nom

    radial_offset_cm: dict[str, float] = {"R-H000": 0.0}
    if ref_way_offsets_m:
        for ai, st in enumerate(h_stops):
            sc = st["scene"]
            if ai == idx0 or abs(float(st["azimuth_deg"])) > 90.0:
                continue
            r_m, h_m = float(st["radius_cm"]) / 100.0, float(st["height_cm"]) / 100.0
            drs = [
                ((h_arrivals[(sc, rw)] / float(fs)) * c_sound - math.hypot(r_m, h_m - cfg.way(rw).height_m)) - ref_way_offsets_m[rw]
                for rw in ref_way_offsets_m
                if (sc, rw) in h_arrivals
            ]
            if drs:
                dr_m = float(np.clip(np.median(drs), -0.10, 0.10))
                if abs(dr_m) > 0.002:
                    radial_offset_cm[sc] = round(dr_m * 100.0, 2)
                    gain_c = (r_m + dr_m) / max(r_m, 1e-6)
                    phase_c = np.exp(+2j * np.pi * hz * (dr_m / c_sound))
                    for wi in range(n_w):
                        if h_present[wi, ai]:
                            h_resp[wi, ai] = h_resp[wi, ai] * gain_c * phase_c
                else:
                    radial_offset_cm[sc] = 0.0

    v_resp = np.zeros((n_w, len(v_stops), len(hz)), dtype=complex)
    v_present = np.zeros((n_w, len(v_stops)), dtype=bool)
    for vi, st in enumerate(v_stops):
        sc = st["scene"]
        adir = f"stops/{sc}/attempt-{comp[sc]['attempt']:02d}"
        r_m, h_m = float(st["radius_cm"]) / 100.0, float(st["height_cm"]) / 100.0
        el_rad = math.radians(float(st["elevation_deg"]))
        h_sphere = meas_h_m + meas_r_m * math.sin(el_rad)
        r_sphere = meas_r_m * math.cos(el_rad)
        v_raw, v_arr = {}, {}
        for way in cfg.ways:
            if way.id in st["ways"]:
                tight_ms = _reflection_free_gate_ms(cfg, way.id, st["radius_cm"], st["height_cm"], temperature_c=temp_c)
                vr, _, arr_s = _deconvolve_stop_way(
                    cfg, sdir, adir, way.id, st["repeats"],
                    main_db=main_db, converter_delay_samples=conv_d, loopback_gain=lb_gain,
                    level_offset_db=lvl_off, hz_grid=hz, cal_tuple=cal_tuple,
                    wide_post_ms=14.0, tight_post_ms=tight_ms, return_arrival=True,
                )
                v_raw[way.id] = vr
                v_arr[way.id] = arr_s
        dr_v = 0.0
        if sc != "R-H000" and ref_way_offsets_m:
            drs_v = [
                ((v_arr[rw] / float(fs)) * c_sound - math.hypot(r_m, h_m - cfg.way(rw).height_m)) - ref_way_offsets_m[rw]
                for rw in ref_way_offsets_m if rw in v_arr
            ]
            if drs_v:
                dr_v = float(np.clip(np.median(drs_v), -0.10, 0.10))
                if abs(dr_v) <= 0.002:
                    dr_v = 0.0
                radial_offset_cm[sc] = round(dr_v * 100.0, 2)
        for wi, way in enumerate(cfg.ways):
            if way.id in v_raw:
                d_meas = math.hypot(r_m, h_m - way.height_m) + dr_v
                d_targ = math.hypot(r_sphere, h_sphere - way.height_m)
                v_resp[wi, vi] = v_raw[way.id] * (d_meas / max(d_targ, 1e-6)) * np.exp(-2j * np.pi * hz * ((d_targ - d_meas) / c_sound))
                v_present[wi, vi] = True

    standing_labels, standing_ref_h, standing_meas_h, standing_targ_h, standing_list = [], [], [], [], []
    for st in st_stops:
        if not all(w in st["ways"] for w in cfg.way_ids):
            continue
        sc = st["scene"]
        adir = f"stops/{sc}/attempt-{comp[sc]['attempt']:02d}"
        r_m, h_m = float(st["radius_cm"]) / 100.0, float(st["height_cm"]) / 100.0
        arr_st = np.zeros((n_w, len(hz)), dtype=complex)
        for wi, way in enumerate(cfg.ways):
            tight_ms = _reflection_free_gate_ms(cfg, way.id, st["radius_cm"], st["height_cm"], temperature_c=temp_c)
            sr_w, _ = _deconvolve_stop_way(
                cfg, sdir, adir, way.id, st["repeats"],
                main_db=main_db, converter_delay_samples=conv_d, loopback_gain=lb_gain,
                level_offset_db=lvl_off, hz_grid=hz, cal_tuple=cal_tuple,
                wide_post_ms=14.0, tight_post_ms=tight_ms,
            )
            arr_st[wi] = sr_w
        standing_labels.append(sc)
        standing_ref_h.append(float(st["azimuth_deg"]))
        standing_meas_h.append(h_m)
        standing_targ_h.append(float(st.get("target_height_m") or h_m))
        standing_list.append(arr_st)

    standing_resp = np.stack(standing_list, axis=1) if standing_list else None
    for wi in range(n_w):
        h_resp[wi] = _interp_missing_angles(h_angles, h_resp[wi], h_present[wi])
        v_resp[wi] = _interp_missing_angles(v_angles, v_resp[wi], v_present[wi])

    unspliced_right_on_axis = h_resp[:, idx0, :].copy()

    # Ground-plane splice onto LF GP ways (skip the highest non-LF way if 3+ ways).
    splice_report = {}
    if "R-GP" in comp:
        gp_st = route_by_scene["R-GP"]
        el_st = route_by_scene["R-H000"]
        gp_dir = f"stops/R-GP/attempt-{comp['R-GP']['attempt']:02d}"
        gp_phys = _calibrate_ground_plane_physics(
            cfg, hz, h_resp, h_valid_all, idx0,
            sdir=sdir, gp_dir=gp_dir, gp_st=gp_st, el_st=el_st,
            main_db=main_db, conv_d=conv_d, lb_gain=lb_gain, lvl_off=lvl_off, temp_c=temp_c, cal_tuple=cal_tuple,
        )
        gp_splice_ways = [w for w in gp_st["ways"] if cfg.way_index(w) < max(1, min(2, n_w - 1))]
        for wid in gp_splice_ways:
            wi = cfg.way_index(wid)
            h_gp, ok_gp = _deconvolve_stop_way(
                cfg, sdir, gp_dir, wid, gp_st["repeats"],
                main_db=main_db, converter_delay_samples=conv_d, loopback_gain=lb_gain,
                level_offset_db=lvl_off, hz_grid=hz, cal_tuple=cal_tuple,
                wide_post_ms=25.0, tight_post_ms=None, ground_plane=True,
            )
            if gp_phys is not None:
                zw = cfg.way(wid).height_m
                d0_w = math.hypot(gp_phys["r0_m"], gp_phys["h0_m"] - zw)
                dgp_w = math.hypot(gp_phys["rgp_m"] + gp_phys["dr_gp_m"], zw)
                g_phys = gp_phys["alpha_slab"] * (dgp_w / max(d0_w, 1e-6))
                dt_phys_s = (d0_w - dgp_w) / gp_phys["c_sound"]
                aligned_gp = h_gp * g_phys * np.exp(-2j * np.pi * hz * dt_phys_s)
                sp_lo, sp_hi = (280.0, 360.0) if wi == 0 else (360.0, 520.0)
                dir_ref_band = (140.0, 240.0) if wi == 0 else (250.0, 380.0)
                u_sp = np.clip(np.log(np.maximum(hz, 1e-6) / sp_lo) / math.log(sp_hi / sp_lo), 0.0, 1.0)
                w_el = np.sin(0.5 * np.pi * u_sp) ** 2
                w_gp = 1.0 - w_el
                spliced = np.where(hz <= sp_lo, aligned_gp, np.where(hz >= sp_hi, h_resp[wi, idx0], w_gp * aligned_gp + w_el * h_resp[wi, idx0]))
                good_sp = np.where(hz <= sp_lo, ok_gp, np.where(hz >= sp_hi, h_valid_all[wi], ok_gp | h_valid_all[wi])) & np.isfinite(spliced)
                applied = True
                spl_entry = dict(
                    method="calibrated_gp_physics", applied=True, consistent=True,
                    gain_db=round(20.0 * math.log10(max(g_phys, 1e-12)), 3),
                    delay_us=round(dt_phys_s * 1e6, 2), splice_hz=[sp_lo, sp_hi],
                    alpha_slab=round(gp_phys["alpha_slab"], 4), dr_gp_cm=gp_phys["dr_gp_cm"],
                )
            else:
                ov_lo, ov_hi, sp_lo, sp_hi = (140.0, 260.0, 180.0, 250.0) if wi == 0 else (160.0, 340.0, 175.0, 270.0)
                dir_ref_band = (140.0, 240.0) if wi == 0 else (250.0, 380.0)
                spl = splice_ground_plane(
                    hz, h_resp[wi, idx0], h_gp,
                    stable_el=h_valid_all[wi] & (hz >= ov_lo) & (hz <= ov_hi * 1.3),
                    stable_gp=ok_gp & (hz >= 20.0) & (hz <= ov_hi * 1.3),
                    overlap_hz=(ov_lo, ov_hi), splice_hz=(sp_lo, sp_hi), allow_polarity_flip=False,
                )
                applied = bool(spl["consistent"])
                aligned_gp = spl["aligned_gp"]
                spliced = spl["spliced"]
                good_sp = spl["valid"] & np.isfinite(spliced)
                u_sp = np.clip(np.log(np.maximum(hz, 1e-6) / sp_lo) / math.log(sp_hi / sp_lo), 0.0, 1.0)
                w_el = np.sin(0.5 * np.pi * u_sp) ** 2
                w_gp = 1.0 - w_el
                spl_entry = dict(
                    method="empirical_overlap", applied=applied, consistent=bool(spl["consistent"]),
                    gain_db=round(float(spl["gain_db"]), 3), delay_us=round(float(spl["delay_us"]), 2),
                    splice_hz=[sp_lo, sp_hi], coherence=round(float(spl["coherence"]), 4),
                )

            if applied:
                lf_mask = ok_gp & (hz <= sp_hi) & np.isfinite(aligned_gp)
                ref_m = h_valid_all[wi] & (hz >= dir_ref_band[0]) & (hz <= dir_ref_band[1])
                base_0 = h_resp[wi, idx0].copy()
                h_resp[wi, idx0, good_sp] = spliced[good_sp]
                grids: list[tuple[np.ndarray, np.ndarray | None, int]] = [(h_resp[wi], h_ok_ang[wi], idx0), (v_resp[wi], None, -1)]
                if standing_resp is not None:
                    grids.append((standing_resp[wi], None, -1))
                for grid_arr, ok_grid, skip_idx in grids:
                    for k_ang in range(grid_arr.shape[0]):
                        if k_ang == skip_idx:
                            continue
                        if np.sum(ref_m) >= 3:
                            ang_gain = float(np.clip(np.median(np.abs(grid_arr[k_ang, ref_m]) / np.maximum(np.abs(base_0[ref_m]), 1e-12)), 0.02, 1.5))
                            ph_ok = True if ok_grid is None else (float(np.mean(ok_grid[k_ang, ref_m])) >= 0.5)
                            tau_ang, ang_sign, _ = _estimate_relative_delay_and_polarity(hz[ref_m], grid_arr[k_ang, ref_m], base_0[ref_m], max_delay_ms=2.0) if ph_ok else (0.0, 1, 1.0)
                        else:
                            ang_gain, ang_sign, tau_ang = 1.0, 1, 0.0
                        gp_ang = aligned_gp * (float(ang_sign) * ang_gain) * np.exp(2j * np.pi * hz * tau_ang)
                        grid_arr[k_ang, lf_mask] = w_gp[lf_mask] * gp_ang[lf_mask] + w_el[lf_mask] * grid_arr[k_ang, lf_mask]
                h_valid_all[wi] = h_valid_all[wi] | (good_sp & (hz <= sp_hi))
            splice_report[wid] = spl_entry

    dataset = optimize.SpatialDriverSet(
        way_ids=cfg.way_ids,
        hz=hz,
        h_angles_deg=h_angles,
        h_resp=h_resp,
        v_angles_deg=v_angles,
        v_resp=v_resp,
        meas_distance_m=meas_r_m,
        meas_height_m=meas_h_m,
        valid=h_valid_all,
        standing_labels=tuple(standing_labels),
        standing_resp=standing_resp,
        standing_ref_h_deg=tuple(standing_ref_h),
        standing_meas_heights_m=tuple(standing_meas_h),
        standing_target_heights_m=tuple(standing_targ_h),
    )
    return dict(
        dataset=dataset, idx0=idx0, session=sess, comp=comp, route_by_scene=route_by_scene,
        cal_tuple=cal_tuple, cal_meta=cal_meta, wind_meta=wind_meta, temp_c=temp_c,
        radial_offset_cm=radial_offset_cm, splice_report=splice_report,
        unspliced_right_on_axis=unspliced_right_on_axis,
    )


def design_from_session(
    cfg: SpeakerConfig,
    session_dir: Path,
    out_dir: Path,
    *,
    listen_distance_m: float | None = None,
    listen_height_m: float | None = None,
    phase_mode: str | None = None,
    target_playback_spl_db: float | None = None,
    cal_file: Path | None = None,
    windscreen_cal_file: Path | None = None,
    camilla_bin: Path | None = None,
    ignore_distortion_limits: bool = False,
    taps: int | None = None,
    subsonic_hz: float | None = None,
    subsonic_order: int | None = None,
    transition_grids_override: list[tuple[float, ...]] | None = None,
    orders_override: list[tuple[int, ...]] | None = None,
    refine_continuous: bool = True,
    allow_partial: bool = False,
    allow_polarity_mismatch: bool = False,
) -> dict:
    """Ingest a recorded outdoor session, optimize N-way crossovers, and export CamillaDSP FIRs."""
    sdir, out = Path(session_dir), Path(out_dir)
    loaded = load_outdoor_spatial_dataset(
        cfg, sdir, cal_file=cal_file, windscreen_cal_file=windscreen_cal_file,
        allow_partial=allow_partial, ignore_distortion_limits=ignore_distortion_limits,
    )
    ds = loaded["dataset"]
    sess = loaded["session"]
    comp = loaded["comp"]
    route_by_scene = loaded["route_by_scene"]
    cal_tuple = loaded["cal_tuple"]
    temp_c = loaded["temp_c"]
    hz = ds.hz
    fs = cfg.sample_rate
    main_db = float(sess["main_db"])
    lvl_off = float(sess.get("level_offset_db", 0.0))
    conv_d = float(sess["loopback_config"]["converter_delay_samples"])
    lb_gain = float(sess["loopback_config"].get("drive_gain", cfg.hardware.loopback.drive_gain))

    dist_limits, dist_warnings = extract_distortion_limits(cfg, sdir, sess, cal_tuple=cal_tuple)
    eff_limits = {} if ignore_distortion_limits else dist_limits

    eff_dist = cfg.measurement.listening.distance_m if listen_distance_m is None else float(listen_distance_m)
    eff_height = cfg.measurement.listening.height_m if listen_height_m is None else float(listen_height_m)

    opt = optimize.optimize_crossover(
        cfg, ds,
        listen_distance_m=eff_dist, listen_height_m=eff_height, temperature_c=temp_c,
        phase_mode=phase_mode, min_crossover_hz=eff_limits,
        target_playback_spl_db=target_playback_spl_db, subsonic_hz=subsonic_hz,
        subsonic_order=subsonic_order, transition_grids_override=transition_grids_override,
        orders_override=orders_override, refine_continuous=refine_continuous, taps=taps,
    )

    lr_match = fit_left_right_trims(cfg, sdir, sess, hz_grid=hz, cal_tuple=cal_tuple)
    inv_ways = [w for w, info in lr_match["per_way"].items() if info.get("matched") and info.get("polarity_consistent") is False]
    if inv_ways and not allow_polarity_mismatch:
        raise ValueError(f"Left/Right acoustic polarity inversion detected on ways {inv_ways}")

    right_taps = opt["taps"].copy()
    left_taps = opt["taps"].copy()
    for wi, wid in enumerate(cfg.way_ids):
        left_taps[wi] *= 10.0 ** (lr_match["left_trims_db"][wid] / 20.0)

    fir_origin = int(opt["fir_meta"]["origin"])
    h_fir_r = crossover.eval_fir_bank(right_taps, hz, fs, origin=fir_origin)
    h_fir_l = crossover.eval_fir_bank(left_taps, hz, fs, origin=fir_origin)
    pred_right_sum = np.sum(loaded["unspliced_right_on_axis"] * h_fir_r, axis=0)
    if "L-H000" in comp:
        l_st = route_by_scene["L-H000"]
        l_dir = f"stops/L-H000/attempt-{comp['L-H000']['attempt']:02d}"
        unspliced_left = np.zeros_like(loaded["unspliced_right_on_axis"])
        for wi, way in enumerate(cfg.ways):
            tight_ms = _reflection_free_gate_ms(cfg, way.id, l_st["radius_cm"], l_st["height_cm"], temperature_c=temp_c)
            hl0, _ = _deconvolve_stop_way(
                cfg, sdir, l_dir, way.id, l_st["repeats"],
                main_db=main_db, converter_delay_samples=conv_d, loopback_gain=lb_gain,
                level_offset_db=lvl_off, hz_grid=hz, cal_tuple=cal_tuple,
                wide_post_ms=14.0, tight_post_ms=tight_ms,
            )
            unspliced_left[wi] = hl0
        pred_left_sum = np.sum(unspliced_left * h_fir_l, axis=0)
    else:
        pred_left_sum = pred_right_sum.copy()

    l1_max = float(max(np.max(np.sum(np.abs(left_taps), axis=1)), np.max(np.sum(np.abs(right_taps), axis=1))))
    wav_scale = min(1.0, (10.0 ** (cfg.crossover.headroom_db / 20.0)) / max(l1_max, 1e-12))
    exported_headroom = optimize.evaluate_exported_bank_headroom(
        cfg, (left_taps * wav_scale).astype(np.float32), (right_taps * wav_scale).astype(np.float32), fir_origin=fir_origin,
    )

    bundle = crossover.export_crossover_bundle(
        cfg, out, left_taps, right_taps,
        meta=dict(
            listen_distance_m=eff_dist,
            listen_height_m=eff_height,
            parallax=opt["parallax"],
            crossover=opt["config"],
            alignment=opt["alignment"],
            trims_db=opt["trims_db"],
            left_right_match=lr_match,
            ground_plane_splice=loaded["splice_report"],
            distortion_limits_hz=eff_limits,
            distortion_warnings=dist_warnings,
            cavity_notches=opt["cavity_notches"],
            windscreen_calibration=loaded["wind_meta"],
            playback_excursion=opt["playback_excursion"],
            exported_headroom=exported_headroom,
            metrics=opt["metrics"],
            fir_meta=opt["fir_meta"],
            mic_calibration=loaded["cal_meta"],
            outdoor_temperature_c=temp_c,
            radial_offset_cm=loaded["radial_offset_cm"],
        ),
        camilla_bin=camilla_bin,
    )
    np.savez_compressed(
        out / "predicted-sum.npz",
        hz=hz, right_sum=pred_right_sum, left_sum=pred_left_sum, on_axis_drivers=loaded["unspliced_right_on_axis"],
    )
    return dict(
        bundle=bundle, optimization=opt, left_right_match=lr_match,
        splice=loaded["splice_report"], exported_headroom=exported_headroom,
    )


def _synthetic_stop_channel_irs(
    cfg: SpeakerConfig,
    stop: StopSpec,
    *,
    temperature_c: float = 20.0,
) -> dict[int, np.ndarray]:
    """Synthesize physically realistic per-channel impulse responses for an outdoor stop."""
    fs = cfg.sample_rate
    c = 331.3 + 0.606 * float(temperature_c)
    r_m = max(0.05, float(stop.radius_cm) / 100.0)
    h_mic_m = max(0.01, float(stop.height_cm) / 100.0)
    az_rad = math.radians(float(stop.azimuth_deg))
    el_rad = math.radians(float(stop.elevation_deg))
    gp_gain = 2.0 if stop.kind == "ground" else 1.0
    nf_gain = 1.5 if stop.kind == "nearfield" else 1.0

    # Derive realistic passband corners from configured transition frequencies.
    trans_mid = [float(np.median(tr.grid_hz)) for tr in cfg.crossover.transitions]
    n_ir = 4096
    ir_map: dict[int, np.ndarray] = {}

    sides = ("left", "right") if stop.side == "both" else (stop.side,)
    for side in sides:
        out_map = cfg.outputs_for_side(side)
        side_trim = 0.96 if side == "left" else 1.0
        for wi, way in enumerate(cfg.ways):
            d_slant = math.hypot(r_m, h_mic_m - way.height_m)
            delay_samp = max(24.0, (d_slant / c) * fs)
            inv_r = min(2.0, 1.0 / max(d_slant, 0.35))

            if way.enclosure in ("dipole", "w_frame"):
                # Figure-8 horizontal directivity with finite baffle fill near 90 deg
                dir_h = max(0.20, abs(math.cos(az_rad)))
            else:
                dir_h = 0.55 + 0.45 * math.cos(0.5 * az_rad)
            dir_v = max(0.45, math.cos(0.7 * el_rad))
            amp = 0.14 * gp_gain * nf_gain * inv_r * dir_h * dir_v * side_trim

            # Integer + fractional impulse at geometric time-of-flight
            d_int = int(math.floor(delay_samp))
            frac = delay_samp - d_int
            imp = np.zeros(n_ir, dtype=float)
            if d_int + 1 < n_ir:
                imp[d_int] = amp * (1.0 - frac)
                imp[d_int + 1] = amp * frac
            else:
                imp[n_ir - 2] = amp

            # Realistic driver acoustic passband (extends comfortably past crossover points)
            lo_cut = max(16.0, way.sweep.start_hz * 0.90)
            hi_cut = min(0.45 * fs, way.sweep.end_hz * 1.02)
            if wi > 0:
                lo_cut = min(lo_cut, trans_mid[wi - 1] * 0.45)
            if wi < cfg.n_ways - 1:
                hi_cut = max(hi_cut, min(0.44 * fs, trans_mid[wi] * 2.2))

            h = signal.sosfilt(signal.butter(2, max(12.0, lo_cut), btype="highpass", fs=fs, output="sos"), imp)
            if hi_cut < 0.44 * fs:
                h = signal.sosfilt(signal.butter(2, hi_cut, btype="lowpass", fs=fs, output="sos"), h)

            # Inject a physical cavity peak when configured so cavity-notch detection is exercised end-to-end
            if way.cavity_notch.enabled:
                fc_cav = 0.5 * (way.cavity_notch.search_band_hz[0] + way.cavity_notch.search_band_hz[1])
                if 30.0 < fc_cav < 0.42 * fs:
                    h = signal.sosfilt(crossover.peaking_biquad_sos(fc_cav, +9.0, 4.0, fs=fs), h)

            ir_map[out_map[way.id]] = h
    return ir_map


def simulate_outdoor_pipeline(
    cfg: SpeakerConfig,
    out_dir: Path,
    *,
    main_db: float | None = None,
    seed: int = 2026,
    taps: int | None = None,
    phase_mode: str | None = None,
) -> dict:
    """Full offline synthetic outdoor Spinorama capture, archive verify, design & acoustic sum verify."""
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)

    eff_main = cfg.measurement.outdoor.default_main_db if main_db is None else float(main_db)
    eff_temp = float(cfg.measurement.listening.temperature_c)
    route = build_route(cfg)
    budget = time_budget(cfg, route)

    session_dir = out / "session"
    design_dir = out / "design"

    # Phase 1: Capture every non-sum, non-audit stop using physically consistent synthetic IRs.
    for idx_s, st in enumerate(route):
        if st.kind in ("sum", "audit"):
            continue
        if not st.ways:
            run_outdoor_session(
                cfg,
                session_dir,
                main_db=eff_main,
                temperature_c=eff_temp,
                only=st.scene,
                confirm_scene=st.scene,
                engine_factory=lambda c: SimulationLoopbackEngine(c, loopback_lag_samples=128.0, noise_rms=1e-6, seed=seed),
                live_fsync=False,
            )
            continue
        ir_map = _synthetic_stop_channel_irs(cfg, st, temperature_c=eff_temp)
        eng = SimulationLoopbackEngine(
            cfg,
            channel_irs=ir_map,
            loopback_lag_samples=128.0,
            noise_rms=1e-6,
            seed=seed + idx_s,
        )
        sess = run_outdoor_session(
            cfg,
            session_dir,
            main_db=eff_main,
            temperature_c=eff_temp,
            only=st.scene,
            confirm_scene=st.scene,
            engine_factory=lambda _c, e=eng: e,
            live_fsync=False,
        )
        if st.scene not in sess["completed"]:
            raise RuntimeError(f"Synthetic outdoor stop {st.scene} failed QC: {sess.get('last_qc_warning')}")

    # Phase 2: Optimize & export N-way crossover FIR bundle from synthetic outdoor session.
    des_res = design_from_session(
        cfg,
        session_dir,
        design_dir,
        phase_mode=phase_mode,
        taps=taps,
        refine_continuous=False,
        allow_partial=True,
        ignore_distortion_limits=True,
    )

    # Phase 3: Run simultaneous N-way acoustic sum verification (R-SUM, L-SUM) & final AUDIT.
    sum_ver: dict[str, dict] = {}
    for idx_s, st in enumerate(route):
        if st.kind == "sum":
            ir_map = _synthetic_stop_channel_irs(cfg, st, temperature_c=eff_temp)
            eng = SimulationLoopbackEngine(
                cfg,
                channel_irs=ir_map,
                loopback_lag_samples=128.0,
                noise_rms=1e-6,
                seed=seed + 500 + idx_s,
            )
            sess = run_outdoor_session(
                cfg,
                session_dir,
                main_db=eff_main,
                temperature_c=eff_temp,
                only=st.scene,
                confirm_scene=st.scene,
                banks_dir=design_dir,
                engine_factory=lambda _c, e=eng: e,
                live_fsync=False,
            )
            if st.scene not in sess["completed"]:
                raise RuntimeError(f"Synthetic sum stop {st.scene} failed QC: {sess.get('last_qc_warning')}")
            qc_rel = sess["completed"][st.scene]["qc_file"]
            qc_doc = json.loads((session_dir / qc_rel).read_text(encoding="utf-8"))
            sum_ver[st.side] = qc_doc["ways"]["SUM"]
        elif st.kind == "audit":
            run_outdoor_session(
                cfg,
                session_dir,
                main_db=eff_main,
                temperature_c=eff_temp,
                only=st.scene,
                confirm_scene=st.scene,
                banks_dir=design_dir,
                engine_factory=lambda c: SimulationLoopbackEngine(c, loopback_lag_samples=128.0, noise_rms=1e-6, seed=seed),
                live_fsync=False,
            )

    archive_verify = verify_outdoor_archive(cfg, session_dir, require_complete=True)
    design_doc = json.loads((design_dir / "design.json").read_text(encoding="utf-8"))

    report = dict(
        mode="simulation",
        project=cfg.project.name,
        ways=list(cfg.way_ids),
        playback_authorized=False,
        session_dir=str(session_dir),
        design_dir=str(design_dir),
        budget=budget,
        archive_verify=archive_verify,
        design=design_doc["design"],
        sum_verify_right=sum_ver.get("right"),
        sum_verify_left=sum_ver.get("left"),
        exported_headroom=des_res["exported_headroom"],
    )
    atomic_json(out / "summary.json", report)
    return report
