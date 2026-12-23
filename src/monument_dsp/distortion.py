"""Calibrated Farina THD (H2-H5), IEC 60268-21 sparse prime-bin multitone IMD, and crossover floors.

Zero audio device I/O. Evaluates nonlinear distortion and compression across stepped SPL
levels so crossover frequencies are bounded by measured driver performance.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np
from scipy import fft as sp_fft, signal

from .config import SpeakerConfig
from .physics import (
    driver_power_from_amp_vrms,
    effective_sensitivity_db_2v83,
    estimate_peak_excursion_mm,
    terminal_v_per_fs,
)
from .sweeps import deconvolve_linear, find_direct_arrival_index


def _harmonic_gate(nfft: int, center: int, half_width: int) -> tuple[np.ndarray, np.ndarray]:
    half_width = max(16, min(half_width, nfft // 4))
    length = 2 * half_width + 1
    win = signal.windows.tukey(length, 0.35)
    idx = (center + np.arange(-half_width, half_width + 1)) % nfft
    return idx, win


def extract_farina_thd(
    mic: np.ndarray,
    stimulus: np.ndarray,
    *,
    sweep_hz: tuple[float, float],
    seconds: float,
    origin_samples: float = 0.0,
    lead_s: float = 0.5,
    orders: tuple[int, ...] = (2, 3, 4, 5),
    eval_hz: np.ndarray | None = None,
    cal_fn=None,
    fs: int = 48000,
) -> dict:
    """Extract calibrated harmonic distortion (H2..Hk) and total THD from a logarithmic sweep.

    Uses the analytic instantaneous-phase reference `|z(t)| * cos(k * angle(z(t)))` deconvolved
    through the identical inverse filter and harmonic time gate so pre-emphasis tilt and
    Butterworth protection group delay cancel out exactly.
    """
    lo, hi = float(sweep_hz[0]), float(sweep_hz[1])
    if not (0.0 < lo < hi < fs / 2.0 and seconds > 0.0):
        raise ValueError("Invalid sweep range or duration")

    deconv = deconvolve_linear(
        mic,
        stimulus,
        sweep_hz=(lo, hi),
        origin_samples=origin_samples,
        lead_s=lead_s,
        fs=fs,
    )
    ir = deconv["ir"]
    nfft = deconv["nfft"]
    f_all = deconv["freq"]
    x_fft = sp_fft.rfft(np.asarray(stimulus, dtype=float), n=nfft)
    p = x_fft.real * x_fft.real + x_fft.imag * x_fft.imag
    inv_taper = (np.conj(x_fft) / (p + float(np.max(p)) * 1e-6)) * deconv["taper"]

    direct_idx = find_direct_arrival_index(ir, search_start=0, search_ms=60.0, fs=fs)

    rate = math.log(hi / lo) / seconds
    dt_h2 = math.log(2.0) / rate
    fund_pre = min(round(0.008 * fs), round(0.25 * dt_h2 * fs))
    fund_post = min(round(0.025 * fs), round(0.40 * dt_h2 * fs))
    fund_idx = (direct_idx + np.arange(-fund_pre, fund_post + 1)) % nfft
    fund_win = signal.windows.tukey(len(fund_idx), 0.20)
    fund_buf = np.zeros(nfft, dtype=float)
    fund_buf[fund_idx] = ir[fund_idx] * fund_win
    h1 = sp_fft.rfft(fund_buf)

    z_stim = signal.hilbert(np.asarray(stimulus, dtype=float))
    z_amp = np.abs(z_stim)
    z_phase = np.angle(z_stim)

    if eval_hz is None:
        f_lo = lo * 1.12
        f_hi = min(hi / 1.12, 0.45 * fs)
        n_pts = max(8, int(round(12.0 * math.log2(f_hi / f_lo))) + 1)
        eval_hz = np.geomspace(f_lo, f_hi, n_pts)
    eval_hz = np.asarray(eval_hz, dtype=float)

    cal_eval = cal_fn(eval_hz, np.ones_like(eval_hz)) if cal_fn is not None else np.ones_like(eval_hz)
    h1_mag = np.interp(eval_hz, f_all, np.abs(h1)) * np.abs(cal_eval)

    dt_max = math.log(max(orders) + 1) / rate
    noise_center = (direct_idx - round(min(seconds * 0.9, dt_max + 0.15) * fs)) % nfft
    noise_hw = min(round(0.020 * fs), max(64, round(0.1 * dt_h2 * fs)))
    n_idx, n_win = _harmonic_gate(nfft, noise_center, noise_hw)
    n_buf = np.zeros(nfft, dtype=float)
    n_buf[n_idx] = ir[n_idx] * n_win
    noise_raw = np.abs(sp_fft.rfft(n_buf))
    k_sm = np.ones(15, dtype=float) / 15.0
    noise_spec = np.sqrt(np.convolve(noise_raw ** 2, k_sm, mode="same"))

    harmonics_ratio = {}
    harmonics_db = {}
    harmonics_pct = {}
    harmonics_resolved = {}
    harmonics_floor_ratio = {}

    for k in orders:
        dt_k = math.log(float(k)) / rate
        dt_prev = math.log(float(k - 1)) / rate if k > 2 else 0.0
        dt_next = math.log(float(k + 1)) / rate
        gap_s = min(dt_k - dt_prev, dt_next - dt_k)
        half_w = max(32, min(round(0.020 * fs), round(0.38 * gap_s * fs)))
        center_meas = (direct_idx - round(dt_k * fs)) % nfft
        center_ref = (nfft - round(dt_k * fs)) % nfft
        g_idx_m, g_win = _harmonic_gate(nfft, center_meas, half_w)
        g_idx_r, _ = _harmonic_gate(nfft, center_ref, half_w)

        hk_buf = np.zeros(nfft, dtype=float)
        hk_buf[g_idx_m] = ir[g_idx_m] * g_win
        hk = np.abs(sp_fft.rfft(hk_buf))

        ref_wave = z_amp * np.cos(k * z_phase)
        ref_ir = sp_fft.irfft(sp_fft.rfft(ref_wave, n=nfft) * inv_taper, n=nfft)
        rk_buf = np.zeros(nfft, dtype=float)
        rk_buf[g_idx_r] = ref_ir[g_idx_r] * g_win
        rk = np.abs(sp_fft.rfft(rk_buf))

        kf = k * eval_hz
        in_band = (kf >= lo * 1.06) & (kf <= min(hi * 0.94, 0.47 * fs))
        hk_at_kf = np.interp(kf, f_all, hk)
        rk_at_kf = np.interp(kf, f_all, rk)
        nk_at_kf = np.interp(kf, f_all, noise_spec)
        cal_kf = np.abs(cal_fn(kf, np.ones_like(kf))) if cal_fn is not None else np.ones_like(kf)

        valid = in_band & (rk_at_kf > 1e-6) & (h1_mag > 1e-12)
        ratio = np.full_like(eval_hz, np.nan)
        ratio[valid] = (hk_at_kf[valid] * cal_kf[valid]) / (rk_at_kf[valid] * h1_mag[valid])
        floor_r = np.full_like(eval_hz, np.nan)
        floor_r[valid] = (3.162 * np.maximum(nk_at_kf[valid], 1e-15) * cal_kf[valid]) / (
            rk_at_kf[valid] * h1_mag[valid]
        )
        resolved = valid & (hk_at_kf > 3.162 * np.maximum(nk_at_kf, 1e-15))

        harmonics_ratio[k] = ratio
        harmonics_floor_ratio[k] = floor_r
        harmonics_pct[k] = 100.0 * ratio
        harmonics_db[k] = np.where(np.isfinite(ratio), 20.0 * np.log10(np.maximum(ratio, 1e-9)), np.nan)
        harmonics_resolved[k] = resolved

    sq_sum = np.zeros_like(eval_hz)
    sq_raw = np.zeros_like(eval_hz)
    worst_floor = np.zeros_like(eval_hz)
    any_valid = np.zeros(len(eval_hz), dtype=bool)
    any_resolved = np.zeros(len(eval_hz), dtype=bool)
    for k in orders:
        r = harmonics_ratio[k]
        fr = harmonics_floor_ratio[k]
        ok = np.isfinite(r)
        res_k = ok & harmonics_resolved[k]
        sq_raw[ok] += r[ok] ** 2
        sq_sum[res_k] += r[res_k] ** 2
        worst_floor[ok] = np.maximum(worst_floor[ok], fr[ok])
        any_valid |= ok
        any_resolved |= res_k

    noise_masked = any_valid & (~any_resolved) & (worst_floor > 0.01)
    thd_ratio = np.where(any_valid & (~noise_masked), np.sqrt(sq_sum), np.nan)
    thd_unfiltered_ratio = np.where(any_valid, np.sqrt(sq_raw), np.nan)
    thd_pct = 100.0 * thd_ratio
    thd_db = np.where(np.isfinite(thd_ratio), 20.0 * np.log10(np.maximum(thd_ratio, 1e-9)), np.nan)
    noise_floor_pct = np.where(any_valid, 100.0 * worst_floor, np.nan)

    ib_dec = (deconv["freq"] >= lo * 1.1) & (deconv["freq"] <= hi * 0.9) & (deconv["power_rel"] >= 1e-4)
    med_snr = float(np.median(deconv["snr_db"][ib_dec])) if np.any(ib_dec) else -99.0

    return dict(
        hz=eval_hz,
        fundamental_mag=h1_mag,
        direct_idx=int(direct_idx),
        median_snr_db=round(med_snr, 2),
        noise_floor_pct=noise_floor_pct,
        orders=list(orders),
        harmonic_pct=harmonics_pct,
        harmonic_db=harmonics_db,
        harmonic_resolved=harmonics_resolved,
        thd_pct=thd_pct,
        thd_unfiltered_pct=100.0 * thd_unfiltered_ratio,
        thd_db=thd_db,
        any_resolved=any_resolved,
        deconv=deconv,
    )


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _nearest_prime(n: int, used: set[int]) -> int:
    k = max(3, int(round(n)))
    for delta in range(0, 500):
        for cand in (k + delta, k - delta):
            if cand >= 3 and cand not in used and _is_prime(cand):
                return cand
    raise ValueError("Unable to allocate prime multitone bin")


def multitone_stimulus(
    cfg: SpeakerConfig,
    way_id: str,
    *,
    lo_hz: float | None = None,
    hi_hz: float | None = None,
    tones_per_decade: int = 10,
    frame_seconds: float = 2.0,
    lead_s: float = 0.5,
    fade_s: float = 0.15,
    settle_s: float = 0.06,
    tail_s: float = 0.75,
    main_db: float | None = None,
    amp_gain_db: float | None = None,
    target_spl_db: float = 85.0,
    max_v_peak: float | None = None,
) -> tuple[np.ndarray, dict]:
    """IEC 60268-21 / Klippel-style sparse prime-bin multitone stimulus with low crest factor."""
    way = cfg.way(way_id)
    assert way.qc is not None
    driver = way.driver
    fs = cfg.sample_rate
    eff_main = cfg.measurement.outdoor.default_main_db if main_db is None else float(main_db)
    eff_amp = cfg.amp_gain_db_for(way_id) if amp_gain_db is None else float(amp_gain_db)
    eff_fs_dbu = cfg.default_reference_level.full_scale_dbu

    lo = float(way.qc.multitone_band_hz[0] if lo_hz is None else lo_hz)
    hi = float(way.qc.multitone_band_hz[1] if hi_hz is None else hi_hz)
    if not (10.0 <= lo < hi <= 0.45 * fs):
        raise ValueError(f"Invalid multitone band {(lo, hi)} for fs={fs}")

    n_frame = round(frame_seconds * fs)
    df = fs / n_frame
    n_tones = max(6, int(round(tones_per_decade * math.log10(hi / lo))) + 1)
    targets = np.geomspace(lo, hi, n_tones)

    used: set[int] = set()
    bins: list[int] = []
    for f_t in targets:
        b = _nearest_prime(round(f_t / df), used)
        if lo * 0.9 <= b * df <= hi * 1.05:
            used.add(b)
            bins.append(b)
    bins.sort()
    tone_hz = np.array(bins, dtype=float) * df

    # Van der Ouderaa iterative clipping phase minimization (~5-7 dB crest factor on prime bins).
    n_fade = round(fade_s * fs)
    n_settle = max(0, round(settle_s * fs))
    n_active = n_frame + n_settle + 2 * n_fade
    t = np.arange(n_active, dtype=float) / fs
    bins_arr = np.array(bins, dtype=int)
    rng = np.random.default_rng(120626 + len(bins))
    best_crest = math.inf
    best_phases = np.zeros(len(bins), dtype=float)
    for trial in range(4):
        if trial == 0:
            ph = np.pi * (np.arange(len(bins), dtype=float) ** 2) / max(1, len(bins))
        else:
            ph = rng.uniform(0.0, 2.0 * np.pi, len(bins))
        for it in range(10):
            spec = np.zeros(n_frame // 2 + 1, dtype=complex)
            spec[bins_arr] = np.exp(1j * ph)
            x_t = sp_fft.irfft(spec, n=n_frame)
            rms = max(float(np.sqrt(np.mean(x_t * x_t))), 1e-15)
            cf = float(np.max(np.abs(x_t)) / rms)
            if cf < best_crest:
                best_crest = cf
                best_phases = ph.copy()
            clip_lvl = rms * max(2.2, 3.2 - 0.10 * it)
            x_clip = np.clip(x_t, -clip_lvl, clip_lvl)
            ph = np.angle(sp_fft.rfft(x_clip, n=n_frame)[bins_arr])

    sig = np.zeros(n_active, dtype=float)
    for f_i, ph in zip(tone_hz, best_phases):
        sig += np.cos(2.0 * np.pi * f_i * t + ph)

    ramp_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_fade) / n_fade))
    sig[:n_fade] *= ramp_in
    sig[-n_fade:] *= ramp_in[::-1]

    n_lead = round(lead_s * fs)
    n_tail = round(tail_s * fs)
    wave_raw = np.pad(sig, (n_lead, n_tail))

    steady_s0 = n_lead + n_fade + n_settle // 2
    steady = wave_raw[steady_s0 : steady_s0 + n_frame]
    rms_raw = float(np.sqrt(np.mean(steady ** 2)))
    v_fs = terminal_v_per_fs(eff_main, eff_amp, eff_fs_dbu)
    eff_sens = effective_sensitivity_db_2v83(driver)
    target_vrms = 2.83 * (10.0 ** ((target_spl_db - eff_sens) / 20.0))
    scale = (target_vrms / v_fs) / rms_raw
    wave = (wave_raw * scale).astype(np.float32)

    peak_fs = float(np.max(np.abs(wave)))
    peak_dbfs = 20.0 * math.log10(max(peak_fs, 1e-15))
    v_peak = peak_fs * v_fs
    v_rms = float(np.sqrt(np.mean(wave[steady_s0 : steady_s0 + n_frame].astype(float) ** 2))) * v_fs
    crest_db = 20.0 * math.log10(max(v_peak / max(v_rms, 1e-15), 1.0))
    xmax_mm = estimate_peak_excursion_mm(driver, wave, v_fs, fs=fs)
    power_per_driver_w, total_power_w = driver_power_from_amp_vrms(driver, v_rms)

    cap = float(way.qc.multitone_max_v_peak if max_v_peak is None else max_v_peak)
    if peak_dbfs > -1.0:
        raise ValueError(f"{way_id} multitone peak {peak_dbfs:.2f} dBFS exceeds -1 dBFS")
    if v_peak > cap:
        raise ValueError(f"{way_id} multitone V_peak {v_peak:.2f} V exceeds cap {cap:.2f} V")
    if power_per_driver_w > 0.15 * driver.power_long_w:
        raise ValueError(f"{way_id} multitone RMS power {power_per_driver_w:.1f} W/driver exceeds 15% thermal cap")
    if xmax_mm > 0.50 * driver.xmax_one_way_mm:
        raise ValueError(f"{way_id} multitone excursion {xmax_mm:.2f} mm exceeds 50% Xmax")

    meta = dict(
        way=way_id,
        sample_rate=fs,
        frames=len(wave),
        band_hz=[lo, hi],
        bins=bins,
        tone_hz=tone_hz.tolist(),
        steady_start=steady_s0,
        settle_frames=n_settle,
        frame_length=n_frame,
        lead_frames=n_lead,
        main_db=eff_main,
        amp_gain_db=eff_amp,
        target_spl_db=float(target_spl_db),
        peak_dbfs=round(peak_dbfs, 3),
        crest_factor_db=round(crest_db, 2),
        estimated_v_peak=round(v_peak, 4),
        estimated_v_rms=round(v_rms, 4),
        estimated_power_per_driver_w=round(power_per_driver_w, 3),
        estimated_power_rms_w=round(total_power_w, 3),
        modeled_excursion_mm=round(xmax_mm, 4),
        sha256=hashlib.sha256(wave.tobytes()).hexdigest(),
    )
    return wave, meta


def safe_multitone_stimulus(
    cfg: SpeakerConfig,
    way_id: str,
    *,
    main_db: float | None = None,
    target_spl_db: float = 85.0,
) -> tuple[np.ndarray, dict]:
    """Synthesize multitone stimulus auto-clamped within digital, V_peak, Xmax, and thermal caps."""
    spl = float(target_spl_db)
    for _ in range(18):
        try:
            return multitone_stimulus(cfg, way_id, main_db=main_db, target_spl_db=spl)
        except ValueError:
            spl -= 1.5
            if spl < 58.0:
                raise
    return multitone_stimulus(cfg, way_id, main_db=main_db, target_spl_db=spl)


def analyze_multitone(
    mic: np.ndarray,
    meta: dict,
    *,
    origin_samples: float = 0.0,
    cal_fn=None,
) -> dict:
    """Separate excited prime-bin fundamentals from intermodulation/harmonic distortion bins."""
    y = np.asarray(mic, dtype=float).reshape(-1)
    fs = int(meta["sample_rate"])
    n_frame = int(meta["frame_length"])
    start = int(meta["steady_start"]) + int(round(origin_samples))
    if start < 0 or start + n_frame > len(y):
        raise ValueError(
            f"Capture too short for steady multitone frame (start={start}, n_frame={n_frame}, len={len(y)})"
        )

    frame = y[start : start + n_frame]
    frame = frame - np.mean(frame)
    spec = sp_fft.rfft(frame)
    f = sp_fft.rfftfreq(n_frame, 1.0 / fs)
    cal = np.abs(cal_fn(f, np.ones_like(f))) if cal_fn is not None else np.ones_like(f)
    mag_sq = (spec.real * spec.real + spec.imag * spec.imag) * (cal * cal)

    lead_n = max(1024, min(int(meta["lead_frames"]) - round(0.05 * fs), len(y) // 4))
    lead = y[:lead_n]
    fn, psd = signal.welch(lead, fs=fs, nperseg=min(8192, lead_n), detrend="constant")
    noise_bin_sq = np.interp(f, fn, psd) * (n_frame * fs / 2.0) * (cal * cal)

    bins = np.asarray(meta["bins"], dtype=int)
    lo, hi = float(meta["band_hz"][0]), float(meta["band_hz"][1])
    in_band = (f >= lo * 0.95) & (f <= min(hi * 1.05, 0.48 * fs))

    fund_mask = np.zeros(len(f), dtype=bool)
    for b in bins:
        fund_mask[max(0, b - 1) : min(len(f), b + 2)] = True
    dist_mask = in_band & (~fund_mask)

    fund_power = float(np.sum(mag_sq[bins]))
    sig_dist = dist_mask & (mag_sq > 4.0 * np.maximum(noise_bin_sq, 1e-30))
    dist_power = float(np.sum(np.maximum(0.0, mag_sq[sig_dist] - noise_bin_sq[sig_dist])))
    noise_power = float(np.sum(noise_bin_sq[dist_mask]))

    td_ratio = math.sqrt(dist_power / max(fund_power, 1e-30))
    tdn_ratio = math.sqrt((dist_power + noise_power) / max(fund_power, 1e-30))
    tone_levels_db = [float(10.0 * math.log10(max(mag_sq[b], 1e-30))) for b in bins]

    band_edges = np.geomspace(lo, hi, max(2, int(round(3.0 * math.log2(hi / lo))) + 1))
    bands = []
    for a, b_hi in zip(band_edges[:-1], band_edges[1:]):
        sel_f = (f[bins] >= a) & (f[bins] <= b_hi)
        sel_d = sig_dist & (f >= a) & (f <= b_hi)
        bp_fund = float(np.sum(mag_sq[bins[sel_f]])) if np.any(sel_f) else 0.0
        bp_dist = float(np.sum(np.maximum(0.0, mag_sq[sel_d] - noise_bin_sq[sel_d])))
        if bp_fund > 0:
            r = math.sqrt(bp_dist / bp_fund)
            bands.append(
                dict(
                    low_hz=float(a),
                    high_hz=float(b_hi),
                    td_pct=100.0 * r,
                    td_db=float(20.0 * math.log10(max(r, 1e-9))),
                    resolved_bins=int(np.sum(sel_d)),
                )
            )

    return dict(
        way=meta["way"],
        target_spl_db=meta["target_spl_db"],
        td_pct=100.0 * td_ratio,
        td_db=float(20.0 * math.log10(max(td_ratio, 1e-9))),
        tdn_pct=100.0 * tdn_ratio,
        tdn_db=float(20.0 * math.log10(max(tdn_ratio, 1e-9))),
        resolved_distortion_bins=int(np.sum(sig_dist)),
        tone_hz=meta["tone_hz"],
        tone_levels_db=tone_levels_db,
        bands=bands,
    )


def compression_db(
    low_level_mag: np.ndarray,
    high_level_mag: np.ndarray,
    drive_step_db: float,
) -> np.ndarray:
    """Dynamic compression in dB (negative = output grew less than the drive step)."""
    actual_step = 20.0 * np.log10(np.maximum(high_level_mag, 1e-15) / np.maximum(low_level_mag, 1e-15))
    return actual_step - float(drive_step_db)


def recommend_min_crossover_hz(
    hz: np.ndarray,
    thd_pct: np.ndarray,
    *,
    max_thd_pct: float = 1.0,
    search_band: tuple[float, float] | None = None,
    compression: np.ndarray | None = None,
    max_compression_db: float = 1.0,
    min_consecutive_bad: int = 2,
) -> dict:
    """Find the lowest frequency above which THD (and optional compression) stays within limits."""
    f = np.asarray(hz, dtype=float)
    thd = np.asarray(thd_pct, dtype=float)
    sel = np.isfinite(thd)
    if search_band is not None:
        sel &= (f >= search_band[0]) & (f <= search_band[1])
    if not np.any(sel):
        return dict(min_clean_hz=None, status="insufficient_data")

    f_s = f[sel]
    ok = thd[sel] <= float(max_thd_pct)
    if compression is not None:
        comp_s = np.asarray(compression, dtype=float)[sel]
        ok &= np.isfinite(comp_s) & (comp_s >= -abs(float(max_compression_db)))

    req = min(max(1, int(min_consecutive_bad)), len(ok))
    if req >= 2 and len(ok) >= 4:
        bad_run = np.zeros(len(ok), dtype=bool)
        run = 0
        for i in range(len(ok)):
            run = 0 if ok[i] else run + 1
            if run >= req:
                bad_run[i - req + 1 : i + 1] = True
    else:
        bad_run = ~ok

    if bad_run[-1]:
        return dict(
            min_clean_hz=None,
            status="exceeds_limit_at_top",
            worst_thd_pct=float(np.nanmax(thd[sel])),
        )
    bad = np.flatnonzero(bad_run)
    first_clean = int(bad[-1] + 1) if len(bad) else 0
    return dict(
        min_clean_hz=float(f_s[first_clean]),
        status="ok",
        max_thd_above_pct=float(np.nanmax(thd[sel][first_clean:])),
    )
