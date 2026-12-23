"""Target curves, FDW room matching, excess-phase linearization, stereo alignment & loudness matching.

Generalized to arbitrary N-way active speaker configurations defined in `speaker.yaml`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy import fft as sp_fft, ndimage, signal as sp_sig

from . import calibration, crossover
from .config import ExcessPhaseConfig, SpeakerConfig, TargetCurveConfig, VoicingEqSection
from .physics import synthesize_sweep
from .sweeps import (
    deconvolve_linear,
    find_direct_arrival_index,
    gate_impulse_response,
    load_wav_mono,
    measure_loopback_offset,
    subsample_arrival_index,
)


def minimum_phase_from_logmag_fft(log_mag_pos: np.ndarray) -> np.ndarray:
    """Exact discrete-time minimum-phase spectrum from real natural-log magnitude on rfft bins."""
    n_pos = len(log_mag_pos)
    nfft = 2 * (n_pos - 1)
    ceps = sp_fft.irfft(log_mag_pos, n=nfft)
    w = np.zeros(nfft, dtype=float)
    w[0] = 1.0
    w[1 : nfft // 2] = 2.0
    w[nfft // 2] = 1.0
    return np.exp(sp_fft.rfft(ceps * w, n=nfft))


def smooth_log_grid(hz: np.ndarray, vals: np.ndarray, oct_bw: float) -> np.ndarray:
    """Gaussian smoothing on a uniform log-frequency grid, interpolated back to `hz`."""
    f = np.asarray(hz, dtype=float)
    pos = f[f > 0]
    f_lo = max(float(pos.min()) if len(pos) else 10.0, 10.0)
    f_hi = max(float(f.max()), f_lo * 1.1)
    log_f = np.geomspace(f_lo, f_hi, 1024)
    v_log = np.interp(np.log(log_f), np.log(np.maximum(f, f_lo)), vals)
    pts_per_oct = len(log_f) / math.log2(f_hi / f_lo)
    sigma = max(0.8, 0.42 * oct_bw * pts_per_oct)
    sm = ndimage.gaussian_filter1d(v_log, sigma=sigma, mode="nearest")
    return np.interp(np.log(np.clip(f, f_lo, f_hi)), np.log(log_f), sm)


def target_curve_db(hz: np.ndarray, target_cfg: TargetCurveConfig) -> np.ndarray:
    """Evaluate configured in-room tonal target curve (dB, anchored ~0 dB in midrange)."""
    f = np.asarray(hz, dtype=float)
    if target_cfg.type == "flat":
        return np.zeros_like(f, dtype=float)
    if target_cfg.type == "harman_tilt":
        # Straight log-frequency downward tilt anchored at 1 kHz plus optional low-bass shelf.
        tilt = float(target_cfg.tilt_db_per_decade) * np.log10(np.maximum(f, 10.0) / 1000.0)
        if abs(target_cfg.bass_shelf_db) > 1e-6:
            shelf_hi = max(float(target_cfg.shelf_hi_hz), 120.0)
            u_b = np.clip(np.log(shelf_hi / np.maximum(f, 20.0)) / math.log(shelf_hi / 95.0), 0.0, 1.0)
            tilt = tilt + float(target_cfg.bass_shelf_db) * (np.sin(0.5 * np.pi * u_b) ** 2)
        return tilt
    # Default: "knee_shelf" (flat through midrange to knee_hz, smooth drop to 20 kHz, smooth LF shelf).
    knee = max(float(target_cfg.knee_hz), 500.0)
    u_hf = np.clip(np.log(np.maximum(f, 10.0) / knee) / math.log(20000.0 / knee), 0.0, 1.0)
    t_knee = smooth_log_grid(f, float(target_cfg.drop_20k_db) * u_hf, oct_bw=0.35)
    shelf_hi = max(float(target_cfg.shelf_hi_hz), 120.0)
    u_b = np.clip(np.log(shelf_hi / np.maximum(f, 20.0)) / math.log(shelf_hi / 95.0), 0.0, 1.0)
    t_bass = float(target_cfg.bass_shelf_db) * (np.sin(0.5 * np.pi * u_b) ** 2)
    return t_knee + t_bass


def voicing_section_sos(section: VoicingEqSection, fs: int) -> np.ndarray:
    """RBJ cookbook biquad SOS for peaking, low-shelf, or high-shelf voicing sections."""
    a = 10.0 ** (float(section.gain_db) / 40.0)
    w0 = 2.0 * math.pi * float(section.freq_hz) / float(fs)
    cos_w = math.cos(w0)
    sin_w = math.sin(w0)
    q = float(section.q)
    alpha = sin_w / (2.0 * q)
    if section.type == "peaking":
        b0 = 1.0 + alpha * a
        b1 = -2.0 * cos_w
        b2 = 1.0 - alpha * a
        a0 = 1.0 + alpha / a
        a1 = -2.0 * cos_w
        a2 = 1.0 - alpha / a
    elif section.type == "low_shelf":
        sq = 2.0 * math.sqrt(a) * alpha
        b0 = a * ((a + 1.0) - (a - 1.0) * cos_w + sq)
        b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w)
        b2 = a * ((a + 1.0) - (a - 1.0) * cos_w - sq)
        a0 = (a + 1.0) + (a - 1.0) * cos_w + sq
        a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w)
        a2 = (a + 1.0) + (a - 1.0) * cos_w - sq
    elif section.type == "high_shelf":
        sq = 2.0 * math.sqrt(a) * alpha
        b0 = a * ((a + 1.0) + (a - 1.0) * cos_w + sq)
        b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w)
        b2 = a * ((a + 1.0) + (a - 1.0) * cos_w - sq)
        a0 = (a + 1.0) - (a - 1.0) * cos_w + sq
        a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w)
        a2 = (a + 1.0) - (a - 1.0) * cos_w - sq
    else:
        raise ValueError(f"Unsupported voicing section type: {section.type!r}")
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=float)


def voicing_eq_response_db(hz: np.ndarray, sections: tuple[VoicingEqSection, ...] | list[VoicingEqSection], fs: int) -> np.ndarray:
    """Combined magnitude response (dB) of optional preset voicing EQ sections."""
    f = np.asarray(hz, dtype=float)
    if not sections:
        return np.zeros_like(f, dtype=float)
    sos = np.vstack([voicing_section_sos(s, fs) for s in sections])
    _, h = sp_sig.sosfreqz(sos, worN=np.clip(f, 0.0, 0.5 * fs), fs=fs)
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))


def voicing_eq_minimum_phase_rfft(f_fft: np.ndarray, sections: tuple[VoicingEqSection, ...] | list[VoicingEqSection], fs: int) -> np.ndarray:
    """Minimum-phase complex spectrum on `f_fft` for a list of voicing EQ sections."""
    if not sections:
        return np.ones(len(f_fft), dtype=complex)
    db_v = voicing_eq_response_db(f_fft, sections, fs)
    db_v[0] = 0.0
    db_v[-1] = 0.0
    return minimum_phase_from_logmag_fft(db_v * (math.log(10.0) / 20.0))


def apply_spectral_filter_to_bank(
    bank_taps: np.ndarray,
    H_corr_rfft: np.ndarray,
    *,
    taps: int | None = None,
) -> np.ndarray:
    """Apply zero-centered complex spectrum `H_corr_rfft` cleanly to any `(N, taps)` FIR bank."""
    arr = np.asarray(bank_taps, dtype=float)
    n_ways, n_in = arr.shape
    n_out = n_in if taps is None else int(taps)
    nfft = 2 * (len(H_corr_rfft) - 1)
    if nfft < max(n_in, n_out):
        raise ValueError(f"FFT length {nfft} too small for FIR bank taps {max(n_in, n_out)}")
    out = np.zeros((n_ways, n_out), dtype=float)
    win = sp_sig.windows.tukey(n_out, alpha=0.04)
    for wi in range(n_ways):
        x = np.zeros(nfft, dtype=float)
        x[:n_in] = arr[wi]
        y = sp_fft.irfft(sp_fft.rfft(x, n=nfft) * H_corr_rfft, n=nfft)
        out[wi] = y[:n_out] * win
    return out


def fdw_ir_spectrum(
    ir: np.ndarray,
    direct_idx: int,
    hz_grid: np.ndarray,
    fs: int,
    *,
    cycles_lf: float = 15.0,
    cycles_hf: float = 10.0,
    f_blend: tuple[float, float] = (150.0, 1500.0),
    pre_ms_max: float = 80.0,
    post_ms_max: float = 350.0,
    post_ms_min: float = 1.5,
) -> np.ndarray:
    """Frequency-Dependent Windowing (FDW) complex spectrum on `hz_grid` (demodulated to direct arrival)."""
    post_grid_ms = np.geomspace(post_ms_max, post_ms_min, 8)
    pre_grid_ms = np.minimum(pre_ms_max, np.maximum(1.5, 0.35 * post_grid_ms))
    hs = [
        gate_impulse_response(ir, hz_grid, direct_idx=direct_idx, pre_ms=float(pr), post_ms=float(po), fs=fs)
        * np.exp(+2j * np.pi * hz_grid * (direct_idx / float(fs)))
        for pr, po in zip(pre_grid_ms, post_grid_ms)
    ]
    hs_arr = np.stack(hs, axis=0)
    u = np.clip(np.log(np.maximum(hz_grid, 1.0) / f_blend[0]) / math.log(f_blend[1] / f_blend[0]), 0.0, 1.0)
    cycles = cycles_lf * (1.0 - u) + cycles_hf * u
    target_post_ms = np.clip(1000.0 * cycles / np.maximum(hz_grid, 10.0), post_ms_min, post_ms_max)
    lp = np.log(post_grid_ms)
    lt = np.log(target_post_ms)
    out = np.zeros(len(hz_grid), dtype=complex)
    for fi in range(len(hz_grid)):
        v = lt[fi]
        idx = int(np.searchsorted(-lp, -v))
        if idx <= 0:
            out[fi] = hs_arr[0, fi]
        elif idx >= len(lp):
            out[fi] = hs_arr[-1, fi]
        else:
            t = (v - lp[idx - 1]) / (lp[idx] - lp[idx - 1])
            out[fi] = (1.0 - t) * hs_arr[idx - 1, fi] + t * hs_arr[idx, fi]
    return out


def load_center_ways_irs(cfg: SpeakerConfig, cdir: Path) -> dict[str, dict[str, np.ndarray]]:
    """Deconvolve and average per-way in-room impulse responses from `center-ways.json`."""
    cpath = Path(cdir)
    cmeta = json.loads((cpath / "center-ways.json").read_text(encoding="utf-8"))
    fs = cfg.sample_rate
    main_db = float(cmeta["main_db"])
    lvl_off = float(cmeta.get("level_offset_db", 0.0))
    conv_d = float(cmeta["loopback_config"]["converter_delay_samples"])
    lb_gain = float(cmeta["loopback_config"].get("drive_gain", cmeta["loopback_config"].get("loopback_gain", 0.25)))
    reps = int(cmeta.get("repeats", 2))
    ways = [w for w in cfg.way_ids if w in cmeta.get("ways", cfg.way_ids)]
    way_irs: dict[str, dict[str, np.ndarray]] = {"left": {}, "right": {}}
    for w in ways:
        sw, sm = synthesize_sweep(cfg, w, main_db=main_db, level_offset_db=lvl_off)
        lb_d = (sw * (lb_gain / max(float(np.max(np.abs(sw))), 1e-12))).astype(np.float32)
        for side in ("left", "right"):
            irs = []
            for r in range(1, reps + 1):
                mic = load_wav_mono(cpath / "center" / f"{side}_{w}_r{r}_mic.wav", expected_fs=fs)
                lb = load_wav_mono(cpath / "center" / f"{side}_{w}_r{r}_lb.wav", expected_fs=fs)
                tm = measure_loopback_offset(lb, lb_d, converter_delay_samples=conv_d)
                dec = deconvolve_linear(
                    mic,
                    sw,
                    sweep_hz=tuple(sm["sweep_hz"]),
                    origin_samples=tm["total_origin_samples"],
                    lead_s=sm["lead_s"],
                    fs=fs,
                )
                irs.append(dec["ir"])
            way_irs[side][w] = np.mean(irs, axis=0)
    return way_irs


def synthesize_assembled_ir(
    cfg: SpeakerConfig,
    way_irs_side: dict[str, np.ndarray],
    bank_taps: np.ndarray,
    *,
    origin: int,
) -> tuple[np.ndarray, int]:
    """Synthesize physical in-room assembled IR from per-way room IRs convolved with `(N, taps)` FIR bank."""
    fs = cfg.sample_rate
    taps = bank_taps.shape[1]
    n_ir_min = min(len(v) for v in way_irs_side.values())
    n_keep = min(n_ir_min // 3, int(1.2 * fs))
    pre_n = min(n_ir_min // 4, round(0.090 * fs))
    nfft = sp_fft.next_fast_len(n_keep + taps + 2 * pre_n, real=True)
    pre_taper = 0.5 * (1.0 - np.cos(np.pi * np.arange(pre_n) / max(pre_n, 1)))
    acc_fft = np.zeros(nfft // 2 + 1, dtype=complex)
    for wi, w in enumerate(cfg.way_ids):
        if w not in way_irs_side:
            continue
        ir_w = way_irs_side[w]
        x = np.zeros(nfft, dtype=float)
        x[:n_keep] = ir_w[:n_keep]
        if pre_n > 0:
            x[nfft - pre_n :] = ir_w[len(ir_w) - pre_n :] * pre_taper
        h = np.zeros(nfft, dtype=float)
        h[:taps] = bank_taps[wi]
        h = np.roll(h, -int(origin))
        acc_fft += sp_fft.rfft(x, n=nfft) * sp_fft.rfft(h, n=nfft)
    ir_syn = sp_fft.irfft(acc_fft, n=nfft)
    d = find_direct_arrival_index(ir_syn, search_start=0, search_ms=50.0, fs=fs)
    return ir_syn, d


def linearize_anechoic_phase(
    cfg: SpeakerConfig,
    left_taps: np.ndarray,
    right_taps: np.ndarray,
    H_on: np.ndarray,
    hz_ds: np.ndarray,
    *,
    origin: int,
    nfft_conv: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply smooth all-pass anechoic phase linearization to any `(N, taps)` crossover bank."""
    fs = cfg.sample_rate
    taps = right_taps.shape[1]
    nfft = (sp_fft.next_fast_len(4 * taps, real=True)) if nfft_conv is None else int(nfft_conv)
    H_fir_r = crossover.eval_fir_bank(right_taps, hz_ds, fs, origin=origin) * np.exp(
        +2j * np.pi * hz_ds[None, :] * (origin / float(fs))
    )
    H_tot = np.sum(H_on * H_fir_r, axis=0)
    hf_hi = min(14000.0, float(hz_ds[-1]) * 0.9, 0.35 * fs)
    hf_lo = min(3000.0, hf_hi * 0.35)
    m_hf = (hz_ds >= hf_lo) & (hz_ds <= hf_hi)
    if np.sum(m_hf) < 8:
        m_hf = (hz_ds >= float(hz_ds[0]) * 4.0) & (hz_ds <= float(hz_ds[-1]) * 0.9)
    Hn = H_tot[m_hf] / np.maximum(np.abs(H_tot[m_hf]), 1e-12)
    taus = np.linspace(-0.004, 0.020, 24001)
    sc = np.abs(np.exp(+2j * np.pi * taus[:, None] * hz_ds[m_hf][None, :]) @ Hn)
    coherence = float(np.max(sc)) / max(float(np.sum(m_hf)), 1.0)
    tau_bulk = float(taus[int(np.argmax(sc))])
    if coherence <= 0.75:
        raise RuntimeError(f"Anechoic HF phase coherence too low ({coherence:.3f}) for bulk delay estimation")

    H_al = H_tot * np.exp(+2j * np.pi * hz_ds * tau_bulk)
    sign_hf = 1.0 if float(np.median(np.cos(np.angle(H_al[m_hf])))) >= 0 else -1.0
    ph_raw = np.unwrap(np.angle(H_al * sign_hf))
    anc_lo = min(5000.0, hf_hi * 0.5)
    anc_hi = min(12000.0, hf_hi * 0.95)
    m_anc = (hz_ds >= anc_lo) & (hz_ds <= anc_hi)
    if not np.any(m_anc):
        m_anc = m_hf
    ph_sm = smooth_log_grid(hz_ds, ph_raw - float(np.median(ph_raw[m_anc])), oct_bw=1.0 / 6.0)

    f_fft = sp_fft.rfftfreq(nfft, 1.0 / fs)
    ph_fft = np.interp(np.log(np.clip(f_fft, hz_ds[0], hz_ds[-1])), np.log(hz_ds), ph_sm)
    sub_lo = max(20.0, cfg.crossover.subsonic.hz if cfg.crossover.subsonic.enabled else 20.0)
    taper_lo = np.sin(0.5 * np.pi * np.clip(np.log(np.maximum(f_fft, 1.0) / sub_lo) / math.log((sub_lo * 1.6) / sub_lo), 0.0, 1.0)) ** 2
    hi_end = min(22500.0, 0.47 * fs)
    hi_start = min(18000.0, 0.38 * fs)
    taper_hi = np.sin(0.5 * np.pi * np.clip((hi_end - f_fft) / max(hi_end - hi_start, 100.0), 0.0, 1.0)) ** 2
    ph_corr = -ph_fft * taper_lo * taper_hi
    ph_corr[0] = 0.0
    ph_corr[-1] = 0.0
    H_ap = np.exp(1j * ph_corr)

    tl_lin = apply_spectral_filter_to_bank(left_taps, H_ap, taps=taps)
    tr_lin = apply_spectral_filter_to_bank(right_taps, H_ap, taps=taps)
    return tl_lin, tr_lin, dict(
        tau_bulk_ms=round(tau_bulk * 1000.0, 4),
        hf_coherence=round(coherence, 4),
        sign_hf=int(sign_hf),
    )


def estimate_stereo_arrival_delay_s(
    cfg: SpeakerConfig,
    way_irs: dict[str, dict[str, np.ndarray]],
    left_taps: np.ndarray,
    right_taps: np.ndarray,
    *,
    origin: int,
) -> tuple[float, float]:
    """Measure exact sub-sample R-L direct arrival difference at primary seat (seconds, samples).

    Positive `left_delay_s` means Left arrived earlier than Right, so delaying Left by
    `+left_delay_s` aligns both speakers to 0.00 ms at the primary listening seat.
    """
    fs = cfg.sample_rate
    irl, _ = synthesize_assembled_ir(cfg, way_irs["left"], left_taps, origin=origin)
    irr, _ = synthesize_assembled_ir(cfg, way_irs["right"], right_taps, origin=origin)
    al = subsample_arrival_index(irl, search_start=0, search_ms=50.0, fs=fs)
    ar = subsample_arrival_index(irr, search_start=0, search_ms=50.0, fs=fs)
    # Cross-correlate windowed direct arrivals for sub-sample precision even with phase asymmetry.
    dl = int(round(al))
    dr = int(round(ar))
    win_n = max(16, round(0.0025 * fs))
    wl = irl[(dl + np.arange(-win_n, win_n + 1)) % len(irl)]
    wr = irr[(dr + np.arange(-win_n, win_n + 1)) % len(irr)]
    cc = sp_sig.correlate(wr, wl, mode="full")
    pk = int(np.argmax(np.abs(cc)))
    frac = 0.0
    if 0 < pk < len(cc) - 1:
        y0, y1, y2 = float(cc[pk - 1]), float(cc[pk]), float(cc[pk + 1])
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-15:
            frac = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    diff_samples = float((dr - dl) + (pk - (len(wl) - 1)) + frac)
    return diff_samples / float(fs), diff_samples


def compute_direct_lr_balance_db(
    cfg: SpeakerConfig,
    way_irs: dict[str, dict[str, np.ndarray]],
    left_taps: np.ndarray,
    right_taps: np.ndarray,
    *,
    origin: int,
    direct_ms: float = 3.5,
) -> tuple[float, float, int]:
    """Compute direct-window L-minus-R energy balance (dB), IACC (%), and R-L integer arrival diff."""
    fs = cfg.sample_rate
    irl, dl = synthesize_assembled_ir(cfg, way_irs["left"], left_taps, origin=origin)
    irr, dr = synthesize_assembled_ir(cfg, way_irs["right"], right_taps, origin=origin)
    pre = max(8, round(0.5 * fs / 1000.0))
    post = max(16, round(float(direct_ms) * fs / 1000.0))
    sl = irl[(dl + np.arange(-pre, post)) % len(irl)]
    sr = irr[(dr + np.arange(-pre, post)) % len(irr)]
    el = float(np.sum(sl ** 2))
    er = float(np.sum(sr ** 2))
    bal_l_minus_r_db = 10.0 * math.log10(max(el, 1e-30) / max(er, 1e-30))
    iacc_pct = float(np.dot(sl, sr) / (np.linalg.norm(sl) * np.linalg.norm(sr) + 1e-12)) * 100.0
    return bal_l_minus_r_db, iacc_pct, int(dr - dl)


def build_fdw_reference_correction(
    hz_room: np.ndarray,
    f_fft: np.ndarray,
    *,
    H_250: dict[str, np.ndarray],
    H_fdw_amp: dict[str, np.ndarray],
    H_fdw_ex: dict[str, np.ndarray],
    H_dir4: dict[str, np.ndarray],
    zone_db: dict[str, np.ndarray],
    target_rel_db: np.ndarray,
    excess_phase_cfg: ExcessPhaseConfig,
    left_delay_s: float = 0.0,
    subsonic_hz: float = 28.0,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Build FDW minimum-phase + optional smooth excess-phase + stereo-delay correction spectra."""
    m_ref = (hz_room >= 300.0) & (hz_room <= 1500.0)
    m_dir = (hz_room >= 400.0) & (hz_room <= 4000.0)
    f_show = [40, 63, 80, 100, 200, 500, 1000, 2000, 4000, 8000, 12500]

    m250_raw = {s: 20.0 * np.log10(np.maximum(np.abs(H_250[s]), 1e-12)) for s in ("left", "right")}
    mfdw_raw = {s: 20.0 * np.log10(np.maximum(np.abs(H_fdw_amp[s]), 1e-12)) for s in ("left", "right")}
    ref_250 = 0.5 * (float(np.median(m250_raw["left"][m_ref])) + float(np.median(m250_raw["right"][m_ref])))
    ref_zone = 0.5 * (float(np.median(zone_db["left"][m_ref])) + float(np.median(zone_db["right"][m_ref])))
    dir_l_db = 10.0 * np.log10(max(float(np.mean(np.abs(H_dir4["left"][m_dir]) ** 2)), 1e-30))
    dir_r_db = 10.0 * np.log10(max(float(np.mean(np.abs(H_dir4["right"][m_dir]) ** 2)), 1e-30))
    dir_mid_db = 0.5 * (dir_l_db + dir_r_db)

    tap_lo_start = max(20.0, float(subsonic_hz))
    tap_lo_end = max(tap_lo_start * 1.35, 38.0)

    H_corr: dict[str, np.ndarray] = {}
    eq_summary: dict[str, dict[str, float]] = {}
    for side in ("left", "right"):
        c250_rel = smooth_log_grid(hz_room, m250_raw[side] - ref_250, oct_bw=1.0 / 5.0)
        z_lo_rel = smooth_log_grid(hz_room, zone_db[side] - ref_zone, oct_bw=1.0 / 3.0)
        bass_eff = 0.70 * c250_rel + 0.30 * z_lo_rel

        own_fdw_ref = float(np.median(mfdw_raw[side][m_ref]))
        own_dir_offset = (dir_l_db if side == "left" else dir_r_db) - dir_mid_db
        fdw_rel_raw = (mfdw_raw[side] - own_fdw_ref) + own_dir_offset
        cfdw_lo = smooth_log_grid(hz_room, fdw_rel_raw, oct_bw=1.0 / 3.0)
        cfdw_hi = smooth_log_grid(hz_room, fdw_rel_raw, oct_bw=0.50)
        u_hf = np.clip(np.log(hz_room / 1200.0) / math.log(4000.0 / 1200.0), 0.0, 1.0)
        cfdw_rel = (1.0 - u_hf) * cfdw_lo + u_hf * cfdw_hi

        own_zone_ref = float(np.median(zone_db[side][m_ref]))
        czone_rel = smooth_log_grid(hz_room, (zone_db[side] - own_zone_ref) + own_dir_offset, oct_bw=0.50)

        u_mid = np.clip(np.log(hz_room / 220.0) / math.log(550.0 / 220.0), 0.0, 1.0)
        u_air = np.clip(np.log(hz_room / 1500.0) / math.log(5000.0 / 1500.0), 0.0, 1.0)
        m_hi = (1.0 - 0.45 * u_air) * cfdw_rel + (0.45 * u_air) * czone_rel
        m_eff_rel = (1.0 - u_mid) * bass_eff + u_mid * m_hi

        err_db = target_rel_db - m_eff_rel
        max_b = smooth_log_grid(hz_room, np.where(hz_room < 220.0, 4.2, np.where(hz_room < 2500.0, 2.8, 3.2)), 1.0 / 3.0)
        max_c = smooth_log_grid(hz_room, np.where(hz_room < 220.0, -3.2, np.where(hz_room < 2500.0, -3.5, -2.0)), 1.0 / 3.0)
        eq_db = np.clip(err_db, max_c, max_b)
        tap_lo = np.sin(0.5 * np.pi * np.clip(np.log(hz_room / tap_lo_start) / math.log(tap_lo_end / tap_lo_start), 0.0, 1.0)) ** 2
        tap_hi = np.sin(0.5 * np.pi * np.clip((20000.0 - hz_room) / (20000.0 - 15000.0), 0.0, 1.0)) ** 2
        eq_db = smooth_log_grid(hz_room, eq_db * tap_lo * tap_hi, oct_bw=1.0 / 3.0)

        eq_fft_db = np.interp(np.log(np.clip(f_fft, hz_room[0], hz_room[-1])), np.log(hz_room), eq_db)
        eq_fft_db[(f_fft < 24.0) | (f_fft > 20000.0)] = 0.0
        H_mp_fft = minimum_phase_from_logmag_fft(eq_fft_db * (math.log(10.0) / 20.0))

        if excess_phase_cfg.enabled:
            ex_mag_db = 20.0 * np.log10(np.maximum(np.abs(H_fdw_ex[side]), 1e-12))
            ex_mag_fft = np.interp(np.log(np.clip(f_fft, hz_room[0], hz_room[-1])), np.log(hz_room), ex_mag_db)
            H_ex_mp_fft = minimum_phase_from_logmag_fft(ex_mag_fft * (math.log(10.0) / 20.0))
            H_ex_mp_room = np.interp(hz_room, f_fft, H_ex_mp_fft.real) + 1j * np.interp(hz_room, f_fft, H_ex_mp_fft.imag)
            H_ex = H_fdw_ex[side] / np.where(np.abs(H_ex_mp_room) > 1e-12, H_ex_mp_room, 1e-12)
            m_ex_ref = (hz_room >= 1000.0) & (hz_room <= 4000.0)
            ph_ex = np.unwrap(np.angle(H_ex))
            sl_ex, ic_ex = np.polyfit(2.0 * np.pi * hz_room[m_ex_ref], ph_ex[m_ex_ref], 1)
            lim_rad = math.radians(float(excess_phase_cfg.max_deg))
            ph_ex_sm = np.clip(
                smooth_log_grid(hz_room, ph_ex - (sl_ex * 2.0 * np.pi * hz_room + ic_ex), oct_bw=0.50),
                -lim_rad,
                lim_rad,
            )
            ex_lo_hz, ex_hi_hz = excess_phase_cfg.band_hz
            ex_lo = np.sin(0.5 * np.pi * np.clip(np.log(hz_room / (ex_lo_hz * 0.77)) / math.log((ex_lo_hz * 1.31) / (ex_lo_hz * 0.77)), 0.0, 1.0)) ** 2
            ex_hi = np.sin(0.5 * np.pi * np.clip(np.log((ex_hi_hz * 1.33) / np.maximum(hz_room, 1.0)) / math.log((ex_hi_hz * 1.33) / (ex_hi_hz * 0.67)), 0.0, 1.0)) ** 2
            ph_ex_fft = np.interp(np.log(np.clip(f_fft, hz_room[0], hz_room[-1])), np.log(hz_room), -ph_ex_sm * ex_lo * ex_hi)
            ph_ex_fft[0] = 0.0
            ph_ex_fft[-1] = 0.0
            H_ex_fft = np.exp(1j * ph_ex_fft)
        else:
            H_ex_fft = np.ones(len(f_fft), dtype=complex)

        # Positive left_delay_s delays Left; negative delays Right so both stay causal!
        delay_s = max(0.0, float(left_delay_s)) if side == "left" else max(0.0, -float(left_delay_s))
        H_delay = np.exp(-2j * np.pi * f_fft * delay_s)
        H_delay[0] = 1.0
        H_delay[-1] = 1.0
        H_corr[side] = H_mp_fft * H_ex_fft * H_delay
        eq_summary[side] = {f"{fp}": round(float(np.interp(fp, hz_room, eq_db)), 2) for fp in f_show if fp <= float(hz_room[-1])}

    return H_corr, eq_summary


def build_multi_seat_correction(
    hz_room: np.ndarray,
    f_fft: np.ndarray,
    *,
    zone_db: dict[str, np.ndarray],
    target_rel_db: np.ndarray,
    subsonic_hz: float = 28.0,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Build smooth zero-delay minimum-phase multi-seat spatial average EQ spectra."""
    m_ref = (hz_room >= 300.0) & (hz_room <= 1500.0)
    ref_zone = 0.5 * (float(np.median(zone_db["left"][m_ref])) + float(np.median(zone_db["right"][m_ref])))
    f_show = [40, 63, 80, 100, 200, 500, 1000, 2000, 4000, 8000, 12500]
    tap_lo_start = max(20.0, float(subsonic_hz))
    tap_lo_end = max(tap_lo_start * 1.35, 38.0)

    H_corr: dict[str, np.ndarray] = {}
    eq_summary: dict[str, dict[str, float]] = {}
    for side in ("left", "right"):
        err_db = (ref_zone + target_rel_db) - zone_db[side]
        max_b = smooth_log_grid(hz_room, np.where(hz_room < 220.0, 3.5, np.where(hz_room < 2500.0, 2.0, 2.5)), 1.0 / 3.0)
        max_c = smooth_log_grid(hz_room, np.where(hz_room < 220.0, -3.5, -2.5), 1.0 / 3.0)
        eq_db = np.clip(err_db, max_c, max_b)
        tap_lo = np.sin(0.5 * np.pi * np.clip(np.log(hz_room / tap_lo_start) / math.log(tap_lo_end / tap_lo_start), 0.0, 1.0)) ** 2
        tap_hi = np.sin(0.5 * np.pi * np.clip((20000.0 - hz_room) / (20000.0 - 15000.0), 0.0, 1.0)) ** 2
        eq_db = smooth_log_grid(hz_room, eq_db * tap_lo * tap_hi, oct_bw=1.0 / 3.0)
        eq_fft_db = np.interp(np.log(np.clip(f_fft, hz_room[0], hz_room[-1])), np.log(hz_room), eq_db)
        eq_fft_db[(f_fft < 24.0) | (f_fft > 20000.0)] = 0.0
        H_corr[side] = minimum_phase_from_logmag_fft(eq_fft_db * (math.log(10.0) / 20.0))
        eq_summary[side] = {f"{fp}": round(float(np.interp(fp, hz_room, eq_db)), 2) for fp in f_show if fp <= float(hz_room[-1])}

    return H_corr, eq_summary


def a_weighting_power(hz: np.ndarray) -> np.ndarray:
    """IEC 61672 A-weighting power curve normalized to 1.0 at 1 kHz."""
    f = np.asarray(hz, dtype=float)
    f2 = f * f
    num = (12194.0 ** 2) * (f2 ** 2)
    den = (f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2)
    ra = num / np.maximum(den, 1e-30)
    ra1k = (12194.0 ** 2 * 1e12) / (
        (1e6 + 20.6 ** 2) * math.sqrt((1e6 + 107.7 ** 2) * (1e6 + 737.9 ** 2)) * (1e6 + 12194.0 ** 2)
    )
    return (ra / ra1k) ** 2


def compute_inroom_a_pink_loudness_db(
    cfg: SpeakerConfig,
    left_taps: np.ndarray,
    right_taps: np.ndarray,
    way_irs: dict[str, dict[str, np.ndarray]],
    *,
    origin: int,
    cal_tuple: tuple[np.ndarray, np.ndarray] | None = None,
    hz: np.ndarray | None = None,
) -> float:
    """Primary-seat in-room A-weighted pink-noise loudness (dB, L/R power average on log grid)."""
    fs = cfg.sample_rate
    hi_f = min(18000.0, 0.42 * fs)
    grid = np.geomspace(25.0, hi_f, 500) if hz is None else np.asarray(hz, dtype=float)
    irl, dl = synthesize_assembled_ir(cfg, way_irs["left"], left_taps, origin=origin)
    irr, dr = synthesize_assembled_ir(cfg, way_irs["right"], right_taps, origin=origin)
    hl = gate_impulse_response(irl, grid, direct_idx=dl, pre_ms=120.0, post_ms=500.0, fs=fs)
    hr = gate_impulse_response(irr, grid, direct_idx=dr, pre_ms=120.0, post_ms=500.0, fs=fs)
    if cal_tuple is not None:
        hl = calibration.apply_cal_curve(grid, hl, cal_tuple[0], cal_tuple[1])
        hr = calibration.apply_cal_curve(grid, hr, cal_tuple[0], cal_tuple[1])
    pavg = 0.5 * (np.abs(hl) ** 2 + np.abs(hr) ** 2)
    aw = a_weighting_power(grid)
    return float(10.0 * math.log10(max(float(np.mean(pavg * aw)), 1e-30)))


def reference_way_1khz_gain_db(
    cfg: SpeakerConfig,
    bank_taps: np.ndarray,
    *,
    origin: int,
) -> float:
    """Median electrical FIR gain (dB) of the configured reference way around its mid-passband."""
    fs = cfg.sample_rate
    ref_i = cfg.reference_way_index
    w = cfg.ways[ref_i]
    # Use 600-1400 Hz when inside the reference way's band, otherwise center of its sweep band.
    if w.sweep.start_hz <= 600.0 and w.sweep.end_hz >= 1400.0:
        f_lo, f_hi = 600.0, 1400.0
    else:
        f_mid = math.sqrt(max(w.sweep.start_hz, 40.0) * min(w.sweep.end_hz, 0.4 * fs))
        f_lo, f_hi = max(30.0, f_mid / 1.4), min(0.42 * fs, f_mid * 1.4)
    f1 = np.geomspace(f_lo, f_hi, 40)
    h = crossover.eval_fir_bank(bank_taps, f1, fs, origin=origin)[ref_i]
    return float(np.median(20.0 * np.log10(np.maximum(np.abs(h), 1e-12))))
