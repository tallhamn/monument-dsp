"""Electro-mechanical driver physics, voltage/excursion/thermal limits, and sweep synthesis.

Zero audio device I/O. Every electrical and mechanical bound is derived from the validated
`SpeakerConfig` (DAC reference level, amplifier gain, Thiele-Small driver parameters, and
multi-driver wiring topology).
"""
from __future__ import annotations

import hashlib
import math
import numpy as np
from scipy import fft as sp_fft, signal

from .config import DriverSpec, SpeakerConfig, SweepProfile

DBV_TO_DBU = 20.0 * math.log10(1.0 / math.sqrt(0.6))


def dbu_to_vrms(dbu: float) -> float:
    """Convert dBu (0 dBu = sqrt(0.6) Vrms = 0.7746 Vrms) to Vrms."""
    return 0.7745966692414834 * (10.0 ** (float(dbu) / 20.0))


def vrms_to_dbu(vrms: float) -> float:
    """Convert Vrms to dBu."""
    if vrms <= 0.0:
        raise ValueError("vrms must be positive")
    return 20.0 * math.log10(float(vrms) / 0.7745966692414834)


def terminal_v_per_fs(
    main_db: float,
    amp_gain_db: float,
    full_scale_dbu: float,
) -> float:
    """Peak amplifier terminal voltage for a 0 dBFS (1.0 peak) digital sine wave."""
    vrms_fs = dbu_to_vrms(float(full_scale_dbu) + float(main_db) + float(amp_gain_db))
    return vrms_fs * math.sqrt(2.0)


def cone_voltage_scale(driver: DriverSpec) -> float:
    """Fraction of amplifier terminal voltage seen across each individual voice coil."""
    if driver.wiring == "series" and driver.count > 1:
        return 1.0 / float(driver.count)
    return 1.0


def effective_sensitivity_db_2v83(driver: DriverSpec) -> float:
    """Effective 1 m SPL for 2.83 Vrms at the amplifier terminals accounting for count & wiring."""
    if driver.count <= 1:
        return float(driver.sensitivity_db_2v83)
    if driver.wiring == "parallel":
        # Parallel cones receive identical voltage and sum coherently in volume velocity (+20*log10(N)).
        return float(driver.sensitivity_db_2v83) + 20.0 * math.log10(float(driver.count))
    # Series cones divide terminal voltage by N (-20*log10(N)) and sum volume velocity (+20*log10(N)).
    return float(driver.sensitivity_db_2v83)


def driver_power_from_amp_vrms(driver: DriverSpec, amp_vrms: float) -> tuple[float, float]:
    """Return (power_per_driver_w, total_amp_power_w) for RMS terminal voltage `amp_vrms`."""
    v_cone = float(amp_vrms) * cone_voltage_scale(driver)
    p_per_drv = (v_cone ** 2) / driver.re_ohm
    return float(p_per_drv), float(p_per_drv * driver.count)


def driver_excursion_tf_mm_per_v(driver: DriverSpec, f: np.ndarray) -> np.ndarray:
    """Complex linear free-air cone displacement transfer X(f)/V_amp(f) in mm per amplifier volt."""
    hz = np.asarray(f, dtype=float)
    s = 2j * np.pi * hz
    re = driver.re_ohm
    le = driver.le_mh * 1e-3
    mms = driver.mms_g * 1e-3
    cms = driver.cms_mm_n * 1e-3
    rms = driver.rms_ns_m
    bl = driver.bl_na
    mech = mms * s * s + rms * s + 1.0 / cms
    denom = (re + s * le) * mech + (bl * bl) * s
    tf_per_cone_v = np.where(hz > 0.0, bl / denom, bl * cms / re) * 1000.0
    return tf_per_cone_v * cone_voltage_scale(driver)


def excursion_mm_per_v(driver: DriverSpec, hz: np.ndarray) -> np.ndarray:
    """Magnitude of linear free-air cone displacement |X(f)/V_amp(f)| in mm per amplifier volt."""
    return np.abs(driver_excursion_tf_mm_per_v(driver, hz))


def estimate_peak_excursion_mm(
    driver: DriverSpec,
    wave: np.ndarray,
    v_per_fs: float,
    *,
    fs: int,
) -> float:
    """Exact time-domain peak one-way cone excursion (mm) via linear T/S transfer function."""
    n = len(wave)
    f = sp_fft.rfftfreq(n, 1.0 / fs)
    tf_mm = driver_excursion_tf_mm_per_v(driver, f)
    v_spec = sp_fft.rfft(np.asarray(wave, dtype=float)) * float(v_per_fs)
    x_mm = sp_fft.irfft(v_spec * tf_mm, n=n)
    return float(np.max(np.abs(x_mm)))


def synthesize_sweep(
    cfg: SpeakerConfig,
    way_id: str,
    *,
    main_db: float | None = None,
    amp_gain_db: float | None = None,
    full_scale_dbu: float | None = None,
    level_offset_db: float = 0.0,
    max_v_peak: float | None = None,
    max_xmax_fraction: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate a protected, pre-emphasized log sweep with datasheet safety checks."""
    way = cfg.way(way_id)
    prof: SweepProfile = way.sweep
    driver: DriverSpec = way.driver
    fs = cfg.sample_rate

    eff_main_db = cfg.measurement.outdoor.default_main_db if main_db is None else float(main_db)
    eff_amp_gain = cfg.amp_gain_db_for(way_id) if amp_gain_db is None else float(amp_gain_db)
    eff_fs_dbu = cfg.default_reference_level.full_scale_dbu if full_scale_dbu is None else float(full_scale_dbu)

    if not (-90.0 <= eff_main_db <= 12.0) or not (0.0 <= eff_amp_gain <= 50.0):
        raise ValueError(f"Main fader ({eff_main_db}) or amplifier gain ({eff_amp_gain}) out of bounds")

    n_sig = round(fs * prof.seconds)
    n_lead = round(fs * prof.lead_s)
    n_tail = round(fs * prof.tail_s)
    t = np.arange(n_sig, dtype=float) / fs
    raw = signal.chirp(t, prof.start_hz, prof.seconds, prof.end_hz, method="logarithmic")
    raw *= signal.windows.tukey(n_sig, prof.tukey_alpha)

    if prof.slope_db_oct > 0.0:
        f_inst = prof.start_hz * (prof.end_hz / prof.start_hz) ** (t / prof.seconds)
        f_eff = np.clip(f_inst, prof.clamp_hz, prof.anchor_hz)
        lift_db = prof.slope_db_oct * np.log2(prof.anchor_hz / f_eff)
        raw *= 10.0 ** (lift_db / 20.0)

    x = np.pad(raw, (n_lead, n_tail))
    hp = signal.butter(prof.filter_order, prof.hp_hz, "highpass", fs=fs, output="sos")
    lp = signal.butter(prof.filter_order, min(prof.lp_hz, 0.49 * fs), "lowpass", fs=fs, output="sos")
    x = signal.sosfilt(lp, signal.sosfilt(hp, x))
    # Preserve clean silent lead-in and silent tail guard for ambient noise measurement.
    lead_zero = min(n_lead, round(max(0.1, prof.lead_s - 0.05) * fs))
    tail_zero = min(n_tail, round(min(0.5, prof.tail_s * 0.5) * fs))
    x[:lead_zero] = 0.0
    x[-tail_zero:] = 0.0

    desired_spl = prof.target_spl_db + float(level_offset_db)
    eff_sens = effective_sensitivity_db_2v83(driver)
    target_vrms_anchor = 2.83 * (10.0 ** ((desired_spl - eff_sens) / 20.0))

    rate = math.log(prof.end_hz / prof.start_hz) / prof.seconds
    t_anchor = math.log(np.clip(prof.anchor_hz, prof.start_hz, prof.end_hz) / prof.start_hz) / rate
    i0 = n_lead + max(0, round((t_anchor - 0.15) * fs))
    i1 = n_lead + min(n_sig, round((t_anchor + 0.15) * fs))
    anchor_rms = float(np.sqrt(np.mean(x[i0:i1] ** 2)))
    if anchor_rms <= 1e-12:
        raise ValueError(f"{way_id}: zero anchor excitation in synthesized sweep")

    v_fs = terminal_v_per_fs(eff_main_db, eff_amp_gain, eff_fs_dbu)
    scale = (target_vrms_anchor / v_fs) / anchor_rms
    wave = (x * scale).astype(np.float32)

    peak_fs = float(np.max(np.abs(wave)))
    peak_dbfs = 20.0 * math.log10(max(peak_fs, 1e-15))
    v_peak = peak_fs * v_fs
    active = wave[n_lead : n_lead + n_sig]
    v_rms_active = float(np.sqrt(np.mean(active.astype(float) ** 2))) * v_fs
    power_per_driver_w, power_rms_w = driver_power_from_amp_vrms(driver, v_rms_active)
    xmax_mm = estimate_peak_excursion_mm(driver, wave, v_fs, fs=fs)
    xmax_frac = xmax_mm / driver.xmax_one_way_mm

    v_cap = prof.max_v_peak if max_v_peak is None else float(max_v_peak)
    x_cap = prof.max_xmax_fraction if max_xmax_fraction is None else float(max_xmax_fraction)

    if peak_dbfs > -1.0:
        raise ValueError(
            f"{way_id}: digital peak {peak_dbfs:.2f} dBFS exceeds -1 dBFS headroom at Main {eff_main_db} dB"
        )
    if v_peak > v_cap:
        raise ValueError(f"{way_id}: peak terminal voltage {v_peak:.2f} V exceeds cap {v_cap:.2f} V")
    if xmax_frac > x_cap:
        raise ValueError(
            f"{way_id}: modeled peak excursion {xmax_mm:.2f} mm ({100 * xmax_frac:.1f}% Xmax) "
            f"exceeds cap {100 * x_cap:.1f}%"
        )
    if power_per_driver_w > 0.25 * driver.power_long_w:
        raise ValueError(
            f"{way_id}: active RMS power {power_per_driver_w:.1f} W/driver exceeds 25% of long-term rating"
        )

    spec = sp_fft.rfft(wave.astype(float))
    f = sp_fft.rfftfreq(len(wave), 1.0 / fs)
    p = spec.real * spec.real + spec.imag * spec.imag
    g_lo = prof.start_hz / (2.0 ** prof.guard_margin_oct)
    g_hi = min(fs / 2.0, prof.end_hz * (2.0 ** prof.guard_margin_oct))
    outside_db = float(10.0 * math.log10(max(1e-30, float(p[(f < g_lo) | (f > g_hi)].sum()) / max(float(p.sum()), 1e-30))))

    meta = dict(
        way=way_id,
        model=driver.model,
        sample_rate=fs,
        frames=len(wave),
        sweep_hz=[prof.start_hz, prof.end_hz],
        seconds=prof.seconds,
        lead_s=prof.lead_s,
        tail_s=prof.tail_s,
        hp_hz=prof.hp_hz,
        lp_hz=prof.lp_hz,
        filter_order=prof.filter_order,
        slope_db_oct=prof.slope_db_oct,
        anchor_hz=prof.anchor_hz,
        clamp_hz=prof.clamp_hz,
        main_db=float(eff_main_db),
        amp_gain_db=float(eff_amp_gain),
        full_scale_dbu=float(eff_fs_dbu),
        target_spl_db=float(desired_spl),
        peak_dbfs=round(peak_dbfs, 3),
        estimated_v_peak=round(v_peak, 4),
        estimated_v_rms_active=round(v_rms_active, 4),
        estimated_power_per_driver_w=round(power_per_driver_w, 4),
        estimated_power_rms_w=round(power_rms_w, 4),
        modeled_excursion_mm=round(xmax_mm, 4),
        modeled_excursion_pct_xmax=round(100.0 * xmax_frac, 2),
        outside_guard_db=round(outside_db, 2),
        guard_hz=[round(g_lo, 2), round(g_hi, 2)],
        sha256=hashlib.sha256(wave.tobytes()).hexdigest(),
    )
    return wave, meta
