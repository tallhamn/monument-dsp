"""Generalized N-way mixed/linear/minimum-phase crossover FIR engine, cavity notch & pre-linearization.

Architecture:
- Exact N-way all-pass-matched Linkwitz-Riley cascade tree supporting any N >= 1 ways and any
  per-transition mix of minimum-phase LR4 (zero bass pre-ringing) and linear-phase LR4/LR6/LR8
  (symmetric vertical lobing, <2 ms HF pre-ringing).
- Global minimum-phase subsonic protection HPF preserving exact 0 deg inter-way crossover phase.
- Generic automatic cavity-resonance notch detector and bounded minimum-phase skirt pre-EQ.
- SHA-256 + frequency-domain band-routing safety verification on every exported FIR bank.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import numpy as np
from scipy import fft as sp_fft, ndimage, signal
from scipy.io import wavfile

from .config import SpeakerConfig


@dataclass(frozen=True)
class CrossoverDesign:
    """Concrete realized N-way crossover design specification."""

    way_ids: tuple[str, ...]
    transition_freqs_hz: tuple[float, ...]
    transition_orders: tuple[int, ...]
    transition_phases: tuple[str, ...]
    phase_mode: str = "mixed"
    subsonic_hz: float = 20.0
    subsonic_order: int = 4
    taps: int = 16385
    fs: int = 48000

    def validate(self) -> None:
        n = len(self.way_ids)
        if n < 1:
            raise ValueError("CrossoverDesign requires at least 1 way")
        if not (
            len(self.transition_freqs_hz) == n - 1
            and len(self.transition_orders) == n - 1
            and len(self.transition_phases) == n - 1
        ):
            raise ValueError("Transition arrays must have length len(way_ids) - 1")
        if self.phase_mode not in ("mixed", "linear", "minimum"):
            raise ValueError(f"Unknown phase_mode {self.phase_mode!r}")
        if not (4097 <= self.taps <= 65537 and self.taps % 2 == 1):
            raise ValueError(f"Taps must be odd in [4097, 65537], got {self.taps}")
        prev = 10.0
        for fc, order, ph in zip(self.transition_freqs_hz, self.transition_orders, self.transition_phases):
            if not (prev < fc < self.fs * 0.45):
                raise ValueError(f"Crossover frequencies must be strictly increasing in (10, 0.45*fs): {self.transition_freqs_hz}")
            if order not in (4, 6, 8):
                raise ValueError(f"Supported LR orders are 4, 6, 8; got {order}")
            if ph not in ("minimum", "linear"):
                raise ValueError(f"Unknown transition phase {ph!r}")
            prev = fc


def _lr4_analog_split(f: np.ndarray, fc: float, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact discrete-time minimum-phase Linkwitz-Riley 4th-order LP/HP pair (|L + H| == 1)."""
    sos_lp = signal.butter(2, fc, btype="lowpass", fs=fs, output="sos")
    sos_hp = signal.butter(2, fc, btype="highpass", fs=fs, output="sos")
    _, b_lp = signal.sosfreqz(sos_lp, worN=f, fs=fs)
    _, b_hp = signal.sosfreqz(sos_hp, worN=f, fs=fs)
    return b_lp * b_lp, b_hp * b_hp


def _butter_hpf_resp(f: np.ndarray, fc: float, order: int, fs: int) -> np.ndarray:
    if fc <= 0.0:
        return np.ones(len(f), dtype=complex)
    sos = signal.butter(order, fc, btype="highpass", fs=fs, output="sos")
    _, h = signal.sosfreqz(sos, worN=f, fs=fs)
    return h


def _linear_lr_lowpass(f: np.ndarray, fc: float, order: int) -> np.ndarray:
    """Zero-phase amplitude-complementary Linkwitz-Riley magnitude weighting."""
    if order not in (4, 6, 8):
        raise ValueError(f"Supported LR orders are 4, 6, 8; got {order}")
    ratio = np.maximum(f, 0.0) / float(fc)
    with np.errstate(over="ignore"):
        denom = 1.0 + np.power(ratio, order)
    return np.where(np.isfinite(denom), 1.0 / denom, 0.0)


def minimum_phase_from_mag(mag: np.ndarray) -> np.ndarray:
    """Exact discrete-time minimum-phase spectrum from one-sided positive magnitude array."""
    m = np.maximum(np.asarray(mag, dtype=float), 1e-12)
    nfft = 2 * (len(m) - 1)
    cep = sp_fft.irfft(np.log(m), n=nfft)
    win = np.zeros(nfft, dtype=float)
    win[0] = 1.0
    win[1 : nfft // 2] = 2.0
    win[nfft // 2] = 1.0
    return np.exp(sp_fft.rfft(cep * win, n=nfft))


def effective_transition_phases(design: CrossoverDesign) -> tuple[str, ...]:
    """Resolve effective per-transition phase mode ('minimum' or 'linear')."""
    if design.phase_mode == "linear":
        return tuple("linear" for _ in design.transition_freqs_hz)
    if design.phase_mode == "minimum":
        return tuple("minimum" for _ in design.transition_freqs_hz)
    return tuple(design.transition_phases)


def default_origin(design: CrossoverDesign) -> int:
    """Choose physically minimal causal pre-delay (samples) for the crossover phase architecture."""
    half = design.taps // 2
    eff_ph = effective_transition_phases(design)
    if design.phase_mode == "minimum" or (eff_ph and all(p == "minimum" for p in eff_ph)):
        return min(half, 1024)
    if design.phase_mode == "linear":
        return half
    # Mixed mode (or single linear transition above ~200 Hz): low latency with full HF symmetry.
    min_lin_fc = min(
        (fc for fc, p in zip(design.transition_freqs_hz, eff_ph) if p == "linear"),
        default=1000.0,
    )
    if min_lin_fc < 180.0:
        return half
    return min(half, 4096)


def _design_window(taps: int, phase_mode: str, origin: int) -> np.ndarray:
    """Window preserving minimum-phase bass decay while maintaining clean HF stopbands."""
    if phase_mode == "linear" and origin == taps // 2:
        return signal.windows.kaiser(taps, beta=8.6)
    if origin == taps // 2:
        return signal.windows.tukey(taps, alpha=0.25)
    left_fade = max(64, min(origin // 2, 2048))
    right_fade = max(64, (taps - origin) // 4)
    win = np.ones(taps, dtype=float)
    win[:left_fade] = 0.5 * (1.0 - np.cos(np.pi * np.arange(left_fade) / left_fade))
    win[taps - right_fade :] = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, right_fade + 1) / right_fade))
    return win


def analytic_branch_spectra(f: np.ndarray, design: CrossoverDesign) -> np.ndarray:
    """Exact frequency-domain N-way all-pass-matched Linkwitz-Riley branch responses `(N, len(f))`.

    Guarantees `|sum(branches, axis=0)| == 1.0` across DC..Nyquist (before subsonic HPF) and
    exact 0 deg inter-driver relative phase across every crossover for any N >= 1 and any mix
    of minimum-phase and linear-phase transitions.
    """
    design.validate()
    hz = np.asarray(f, dtype=float)
    eff_ph = effective_transition_phases(design)

    branches: list[np.ndarray] = []
    top = np.ones(len(hz), dtype=complex)
    for fc, order, ph in zip(design.transition_freqs_hz, design.transition_orders, eff_ph):
        if ph == "minimum":
            lp, hp = _lr4_analog_split(hz, fc, fs=design.fs)
            ap = lp + hp
            for j in range(len(branches)):
                branches[j] = branches[j] * ap
        else:
            w = _linear_lr_lowpass(hz, fc, order)
            lp = w.astype(complex)
            hp = (1.0 - w).astype(complex)
        branches.append(top * lp)
        top = top * hp
    branches.append(top)

    out = np.vstack(branches)
    if design.subsonic_hz > 0.0:
        out = out * _butter_hpf_resp(hz, design.subsonic_hz, design.subsonic_order, design.fs)[None, :]
    return out


def eval_fir_bank(
    taps: np.ndarray,
    freq_hz: np.ndarray,
    fs: int,
    *,
    origin: int | None = None,
) -> np.ndarray:
    """Accurate DTFT of an `(N, taps)` FIR bank evaluated on an arbitrary frequency grid."""
    arr = np.asarray(taps, dtype=float)
    n_taps = arr.shape[1]
    orig = (n_taps // 2) if origin is None else int(origin)
    nfft = max(65536, sp_fft.next_fast_len(8 * n_taps, real=True))
    padded = np.zeros((arr.shape[0], nfft), dtype=float)
    padded[:, :n_taps] = arr
    shifted = np.roll(padded, -orig, axis=1)
    f_fft = sp_fft.rfftfreq(nfft, 1.0 / fs)
    h0 = sp_fft.rfft(shifted, n=nfft, axis=1)
    phase_restore = np.exp(-2j * np.pi * freq_hz * (orig / float(fs)))
    out = np.empty((arr.shape[0], len(freq_hz)), dtype=complex)
    for i in range(arr.shape[0]):
        out[i] = (np.interp(freq_hz, f_fft, h0[i].real) + 1j * np.interp(freq_hz, f_fft, h0[i].imag)) * phase_restore
    return out


def design_crossover_bank(
    design: CrossoverDesign,
    *,
    per_way_eq_fn=None,
    per_way_delay_s: dict[str, float] | None = None,
    per_way_trim_db: dict[str, float] | None = None,
    per_way_polarity: dict[str, int] | None = None,
    origin: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Synthesize an `(N, taps)` FIR crossover bank with exact delay, polarity, trim & EQ."""
    design.validate()
    n_ways = len(design.way_ids)
    nfft = sp_fft.next_fast_len(8 * design.taps, real=True)
    f = sp_fft.rfftfreq(nfft, 1.0 / design.fs)
    orig = default_origin(design) if origin is None else int(origin)
    if not (256 <= orig <= design.taps - 256):
        raise ValueError(f"Invalid FIR origin {orig} for taps={design.taps}")

    h_ways = analytic_branch_spectra(f, design)
    win = _design_window(design.taps, design.phase_mode, orig)
    taps_out = np.zeros((n_ways, design.taps), dtype=float)
    base_delay_s = orig / float(design.fs)

    for idx, wid in enumerate(design.way_ids):
        spec = h_ways[idx].astype(complex).copy()
        if per_way_eq_fn is not None:
            eq_resp = np.asarray(per_way_eq_fn(wid, f), dtype=complex)
            if eq_resp.shape != f.shape:
                raise ValueError(f"per_way_eq_fn returned shape {eq_resp.shape}, expected {f.shape}")
            spec *= eq_resp
        if per_way_trim_db and wid in per_way_trim_db:
            spec *= 10.0 ** (float(per_way_trim_db[wid]) / 20.0)
        if per_way_polarity and wid in per_way_polarity:
            spec *= -1.0 if int(per_way_polarity[wid]) < 0 else 1.0
        extra_s = float(per_way_delay_s.get(wid, 0.0)) if per_way_delay_s else 0.0
        if extra_s < -base_delay_s * 0.4 or extra_s > (design.taps - orig) / float(design.fs) * 0.2:
            raise ValueError(f"Delay {extra_s * 1e3:.2f} ms for {wid} exceeds safe FIR delay budget")
        shifted = spec * np.exp(-2j * np.pi * f * (base_delay_s + extra_s))
        ir_full = sp_fft.irfft(shifted, n=nfft)
        taps_out[idx] = ir_full[: design.taps] * win

    f_eval = np.geomspace(20.0, min(20000.0, 0.44 * design.fs), 600)
    h_eval = eval_fir_bank(taps_out, f_eval, design.fs, origin=orig)
    h_sum = np.sum(h_eval, axis=0)
    sum_db = 20.0 * np.log10(np.maximum(np.abs(h_sum), 1e-12))
    pass_band = (f_eval >= max(40.0, design.subsonic_hz * 2.0)) & (f_eval <= min(18000.0, 0.40 * design.fs))

    # Measure pre-ringing energy on the lowest-frequency branch before its impulse onset.
    low_id = design.way_ids[0]
    low_ir = taps_out[0]
    low_delay_samp = round(float(per_way_delay_s.get(low_id, 0.0)) * design.fs) if per_way_delay_s else 0
    low_onset = max(2, min(design.taps - 2, orig + low_delay_samp))
    pre_energy = float(np.sum(low_ir[: low_onset - 1] ** 2))
    tot_energy = float(np.sum(low_ir ** 2))
    low_pre_ring_db = float(10.0 * np.log10(max(pre_energy, 1e-30) / max(tot_energy, 1e-30)))

    meta = dict(
        config=asdict(design),
        origin=orig,
        sum_ripple_db=float(np.max(sum_db[pass_band]) - np.min(sum_db[pass_band])),
        low_way_pre_ring_db=low_pre_ring_db,
        l1_bounds={w: float(np.sum(np.abs(taps_out[i]))) for i, w in enumerate(design.way_ids)},
        max_l1_bound=float(np.max(np.sum(np.abs(taps_out), axis=1))),
        nominal_delay_ms=float(orig / design.fs * 1000.0),
    )
    return taps_out, meta


def peaking_biquad_sos(fc_hz: float, gain_db: float, q: float, *, fs: int = 48000) -> np.ndarray:
    """Audio EQ Cookbook peaking filter (minimum-phase 2nd-order IIR SOS)."""
    if not (5.0 < fc_hz < 0.45 * fs and q > 0.1):
        raise ValueError(f"Invalid biquad parameters: fc={fc_hz}, q={q}, fs={fs}")
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc_hz / fs
    alpha = math.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * math.cos(w0)
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * math.cos(w0)
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=float)


def detect_cavity_notch(
    hz: np.ndarray,
    h_driver: np.ndarray,
    *,
    valid: np.ndarray | None = None,
    search_band: tuple[float, float] = (120.0, 320.0),
    min_prominence_db: float = 2.0,
    max_cut_db: float = 18.0,
    fs: int = 48000,
) -> dict:
    """Detect a sharp enclosure/cavity resonance peak and fit a minimum-phase parametric notch."""
    f = np.asarray(hz, dtype=float)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h_driver), 1e-12))
    v_mask = np.isfinite(mag_db) if valid is None else (np.asarray(valid, dtype=bool) & np.isfinite(mag_db))
    if np.sum(v_mask) < 12:
        return dict(found=False, reason="Insufficient valid bins in cavity band")

    f_v = f[v_mask]
    m_v = mag_db[v_mask]
    f_fit_lo = max(float(search_band[0]) * 0.72, float(f_v[0]))
    f_fit_hi = min(float(search_band[1]) * 1.40, float(f_v[-1]) * 0.92)
    s_lo = max(float(search_band[0]), f_fit_lo * 1.05)
    s_hi = min(float(search_band[1]), float(f_v[-1]) * 0.88)
    band = v_mask & (f >= s_lo) & (f <= s_hi)
    if np.sum(band) < 10 or s_hi <= s_lo * 1.15:
        return dict(found=False, reason="Insufficient frequency resolution in valid cavity band")

    log_f = np.geomspace(f_fit_lo, f_fit_hi, 128)
    m_log = np.interp(log_f, f_v, m_v)
    x_oct = np.log2(log_f) - np.mean(np.log2(log_f))
    coef = np.polyfit(x_oct, m_log, 2)
    for _ in range(4):
        resid = m_log - np.polyval(coef, x_oct)
        keep_new = resid <= (np.median(resid) + 0.75)
        if np.sum(keep_new) < 20:
            break
        coef = np.polyfit(x_oct[keep_new], m_log[keep_new], 2)
    trend = np.polyval(coef, x_oct)
    excess = m_log - trend
    in_search = (log_f >= s_lo) & (log_f <= s_hi)
    idx_candidates = np.flatnonzero(in_search)
    local_pks = [
        int(k)
        for k in idx_candidates
        if 0 < k < len(log_f) - 1 and excess[k] >= excess[k - 1] and excess[k] >= excess[k + 1]
    ]
    if not local_pks:
        return dict(found=False, peak_excess_db=float(np.max(excess[in_search])), peak_hz=float(log_f[idx_candidates[0]]))

    idx_pk = max(local_pks, key=lambda k: float(excess[k]))
    pk_db = float(excess[idx_pk])
    f0 = float(log_f[idx_pk])
    if pk_db < min_prominence_db:
        return dict(found=False, peak_excess_db=pk_db, peak_hz=f0)

    half_lvl = pk_db * 0.5
    lo_idx = idx_pk
    while lo_idx > 0 and excess[lo_idx] > half_lvl:
        lo_idx -= 1
    hi_idx = idx_pk
    while hi_idx < len(log_f) - 1 and excess[hi_idx] > half_lvl:
        hi_idx += 1
    bw_hz = max(log_f[hi_idx] - log_f[lo_idx], f0 / 18.0)
    q_est = float(np.clip(f0 / bw_hz, 2.0, 16.0))
    cut_db = -float(min(pk_db, max_cut_db))

    best = (1e18, f0, q_est, cut_db)
    win_eval = (log_f >= f0 / 1.4) & (log_f <= f0 * 1.4)
    f_eval = log_f[win_eval]
    target_err = excess[win_eval]
    for df_mult in (0.985, 1.0, 1.015):
        for q_mult in (0.75, 1.0, 1.35):
            for g_mult in (0.85, 1.0, 1.12):
                fc_try = f0 * df_mult
                q_try = float(np.clip(q_est * q_mult, 1.5, 18.0))
                g_try = float(np.clip(cut_db * g_mult, -max_cut_db, -1.0))
                sos = peaking_biquad_sos(fc_try, g_try, q_try, fs=fs)
                _, h_eq = signal.sosfreqz(sos, worN=f_eval, fs=fs)
                res = target_err + 20.0 * np.log10(np.maximum(np.abs(h_eq), 1e-12))
                cost = float(np.sqrt(np.mean(res ** 2)))
                if cost < best[0]:
                    best = (cost, fc_try, q_try, g_try)

    _, fc_opt, q_opt, g_opt = best
    sos_opt = peaking_biquad_sos(fc_opt, g_opt, q_opt, fs=fs)
    _, h_notch = signal.sosfreqz(sos_opt, worN=f, fs=fs)
    after_db = mag_db + 20.0 * np.log10(np.maximum(np.abs(h_notch), 1e-12))
    return dict(
        found=True,
        frequency_hz=round(fc_opt, 2),
        q=round(q_opt, 2),
        gain_db=round(g_opt, 2),
        raw_peak_excess_db=round(pk_db, 2),
        residual_rms_db=round(best[0], 3),
        sos=sos_opt.tolist(),
        corrected_h=h_driver * h_notch,
        after_peak_db=float(np.max(after_db[band]) - np.min(after_db[band])),
    )


def prelinearize_driver(
    hz: np.ndarray,
    h_driver: np.ndarray,
    valid: np.ndarray,
    passband: tuple[float, float],
    *,
    skirt_octaves: float = 0.75,
    max_boost_db: float = 3.0,
    max_cut_db: float = 9.0,
    ref_percentile: float = 50.0,
    hold_upper_cut: bool = False,
    smooth_oct: float = 1.0 / 6.0,
    nfft_minphase: int = 32768,
    fs: int = 48000,
) -> dict:
    """Compute bounded minimum-phase pre-linearization EQ through passband + crossover skirts."""
    f = np.asarray(hz, dtype=float)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h_driver), 1e-12))
    ok = np.asarray(valid, dtype=bool) & np.isfinite(mag_db)
    lo_pass, hi_pass = float(passband[0]), float(passband[1])
    in_pass = ok & (f >= lo_pass) & (f <= hi_pass)
    if np.sum(in_pass) < 5:
        raise ValueError(f"Insufficient valid passband bins in {passband}")

    ref_db = float(np.percentile(mag_db[in_pass], float(np.clip(ref_percentile, 5.0, 95.0))))
    lo_ext = max(float(f[ok][0]), lo_pass / (2.0 ** skirt_octaves))
    hi_ext = min(float(f[ok][-1]), hi_pass * (2.0 ** skirt_octaves))

    f_log = np.geomspace(max(10.0, float(f[0])), min(fs * 0.48, float(f[-1])), 512)
    m_log = np.interp(f_log, f[ok], mag_db[ok])
    pts_per_oct = len(f_log) / math.log2(f_log[-1] / f_log[0])
    sigma = max(0.8, 0.42 * smooth_oct * pts_per_oct)
    m_smooth = ndimage.gaussian_filter1d(m_log, sigma=sigma, mode="nearest")

    raw_corr = ref_db - m_smooth
    log2_f = np.log2(f_log)
    cap_ramp_oct = min(0.30, max(0.08, skirt_octaves * 0.5))
    boost_taper = np.zeros_like(f_log)
    boost_taper[(f_log >= lo_pass) & (f_log <= hi_pass)] = 1.0
    lo_cap_end = max(lo_ext, lo_pass / (2.0 ** cap_ramp_oct))
    hi_cap_end = min(hi_ext, hi_pass * (2.0 ** cap_ramp_oct))
    if lo_cap_end < lo_pass:
        m_l = (f_log >= lo_cap_end) & (f_log < lo_pass)
        u_l = (log2_f[m_l] - math.log2(lo_cap_end)) / max(1e-9, math.log2(lo_pass / lo_cap_end))
        boost_taper[m_l] = 0.5 * (1.0 - np.cos(np.pi * u_l))
    if hi_cap_end > hi_pass:
        m_h = (f_log > hi_pass) & (f_log <= hi_cap_end)
        u_h = (math.log2(hi_cap_end) - log2_f[m_h]) / max(1e-9, math.log2(hi_cap_end / hi_pass))
        boost_taper[m_h] = 0.5 * (1.0 - np.cos(np.pi * u_h))
    corr_db = np.clip(raw_corr, -abs(max_cut_db), abs(max_boost_db) * boost_taper)

    taper_lo = np.ones_like(f_log)
    taper_lo[f_log < lo_ext] = 0.0
    if lo_ext < lo_pass:
        left_ramp = (f_log >= lo_ext) & (f_log < lo_pass)
        u = (log2_f[left_ramp] - math.log2(lo_ext)) / max(1e-9, math.log2(lo_pass / lo_ext))
        taper_lo[left_ramp] = 0.5 * (1.0 - np.cos(np.pi * u))
    corr_db = corr_db * taper_lo

    if hold_upper_cut:
        idx_hi = int(np.argmin(np.abs(f_log - hi_pass)))
        idx_he = int(np.argmin(np.abs(f_log - hi_ext)))
        c_hi = min(0.0, float(corr_db[idx_hi]))
        c_he = min(c_hi, float(corr_db[idx_he]))
        corr_db[f_log > hi_pass] = np.minimum(corr_db[f_log > hi_pass], c_hi)
        corr_db[f_log > hi_ext] = c_he
    else:
        taper_hi = np.ones_like(f_log)
        taper_hi[f_log > hi_ext] = 0.0
        if hi_ext > hi_pass:
            right_ramp = (f_log > hi_pass) & (f_log <= hi_ext)
            u = (math.log2(hi_ext) - log2_f[right_ramp]) / max(1e-9, math.log2(hi_ext / hi_pass))
            taper_hi[right_ramp] = 0.5 * (1.0 - np.cos(np.pi * u))
        corr_db = corr_db * taper_hi

    f_lin = sp_fft.rfftfreq(nfft_minphase, 1.0 / fs)
    corr_lin_db = np.interp(f_lin, f_log, corr_db, left=0.0, right=float(corr_db[-1]))
    h_min = minimum_phase_from_mag(10.0 ** (corr_lin_db / 20.0))

    def eq_fn(query_hz: np.ndarray) -> np.ndarray:
        q = np.asarray(query_hz, dtype=float)
        if q.ndim == 1 and len(q) >= 1025 and q[0] == 0.0 and abs(float(q[-1]) - fs * 0.5) < 1e-6:
            if len(q) == len(f_lin):
                return h_min.copy()
            corr_q = np.interp(q, f_log, corr_db, left=0.0, right=float(corr_db[-1]))
            return minimum_phase_from_mag(10.0 ** (corr_q / 20.0))
        return np.interp(q, f_lin, h_min.real) + 1j * np.interp(q, f_lin, h_min.imag)

    after_db = mag_db[in_pass] + 20.0 * np.log10(np.maximum(np.abs(eq_fn(f[in_pass])), 1e-12))
    return dict(
        ref_level_db=round(ref_db, 3),
        passband_hz=[lo_pass, hi_pass],
        extended_band_hz=[round(lo_ext, 2), round(hi_ext, 2)],
        max_boost_applied_db=round(float(np.max(corr_db)), 3),
        max_cut_applied_db=round(float(np.min(corr_db)), 3),
        before_passband_rms_db=round(float(np.sqrt(np.mean((mag_db[in_pass] - ref_db) ** 2))), 3),
        after_passband_rms_db=round(float(np.sqrt(np.mean((after_db - ref_db) ** 2))), 3),
        eq_fn=eq_fn,
    )


def validate_crossover_bank_filters(
    cfg: SpeakerConfig,
    banks_dir: Path,
    side: str,
    firs: list[np.ndarray],
    *,
    design: dict | None = None,
) -> dict:
    """Authenticate exported FIR WAV SHA-256 digests and independently verify N-way band routing.

    Prevents hardware destruction from misplaced filters (e.g. woofer lowpass loaded onto a
    tweeter channel) regardless of filenames or manifest metadata.
    """
    bdir = Path(banks_dir)
    n_ways = cfg.n_ways
    way_ids = cfg.way_ids
    fs = cfg.sample_rate
    if len(firs) != n_ways:
        raise ValueError(f"Expected {n_ways} FIR arrays for {way_ids}, got {len(firs)}")

    hash_verified = False
    if design is not None and isinstance(design.get("wav_sha256"), dict) and design["wav_sha256"]:
        expected_map = design["wav_sha256"]
        for wid in way_ids:
            fname = f"{side}_{wid}.wav"
            p = bdir / fname
            if fname not in expected_map:
                raise ValueError(f"Missing wav_sha256 entry for {fname} in {bdir / 'design.json'}")
            actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if actual_sha != expected_map[fname]:
                raise ValueError(
                    f"FIR integrity mismatch on {fname}: expected {expected_map[fname][:12]}, "
                    f"got {actual_sha[:12]} (refusing to drive speakers!)"
                )
        hash_verified = True

    # Derive expected transition frequencies from design.json or speaker.yaml transition grids.
    xo_dict = ((design or {}).get("design") or {}).get("crossover") or {}
    if isinstance(xo_dict.get("transition_freqs_hz"), list) and len(xo_dict["transition_freqs_hz"]) == n_ways - 1:
        fcs = [float(x) for x in xo_dict["transition_freqs_hz"]]
    else:
        fcs = [float(np.median(tr.grid_hz)) for tr in cfg.crossover.transitions]

    nfft = max(16384, 1 << int(math.ceil(math.log2(max(len(x) for x in firs)))))
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    sub_hz = float(xo_dict.get("subsonic_hz", cfg.crossover.subsonic.hz if cfg.crossover.subsonic.enabled else 20.0))

    routing_stats = {}
    for idx, way in enumerate(cfg.ways):
        wid = way.id
        h_mag = np.abs(np.fft.rfft(np.asarray(firs[idx], dtype=float), n=nfft))
        pb_lo = max(25.0, sub_hz * 1.1) if idx == 0 else fcs[idx - 1]
        pb_hi = min(0.40 * fs, way.sweep.end_hz * 0.85) if idx == n_ways - 1 else fcs[idx]
        if pb_hi <= pb_lo * 1.05:
            pb_hi = pb_lo * 1.25
        pb_mask = (f >= pb_lo) & (f <= pb_hi)
        pb_peak = float(np.max(h_mag[pb_mask])) if np.any(pb_mask) else 0.0
        if pb_peak <= 1e-5:
            raise ValueError(f"FIR {side}_{wid} has dead passband in ({pb_lo:.0f}, {pb_hi:.0f}) Hz")
        tot_e = float(np.sum(h_mag ** 2))
        if tot_e <= 1e-12:
            raise ValueError(f"FIR {side}_{wid} has zero energy")

        # Low-frequency stopband protection for every non-bottom way (critical for tweeters/mids!).
        if idx > 0:
            s_hi = min(pb_lo * 0.30, pb_lo - 40.0)
            if s_hi >= 35.0:
                sm = (f >= 20.0) & (f <= s_hi)
                if np.any(sm):
                    max_rel = -30.0 if way.role == "tweeter" else -22.0
                    rel_db = float(20.0 * math.log10(max(float(np.max(h_mag[sm])), 1e-15) / pb_peak))
                    if rel_db > max_rel:
                        raise ValueError(
                            f"FIR {side}_{wid} failed LF band-routing protection: 20-{s_hi:.0f} Hz gain "
                            f"{rel_db:+.1f} dB rel passband exceeds {max_rel:.0f} dB (swapped filter?)"
                        )
                em = (f >= 10.0) & (f <= min(pb_lo * 0.35, pb_lo - 30.0))
                max_frac = 0.005 if way.role == "tweeter" else 0.02
                if np.any(em):
                    frac = float(np.sum(h_mag[em] ** 2) / tot_e)
                    if frac > max_frac:
                        raise ValueError(
                            f"FIR {side}_{wid} failed LF energy protection: {100 * frac:.2f}% energy "
                            f"below {pb_lo * 0.35:.0f} Hz exceeds {100 * max_frac:.2f}% (swapped filter?)"
                        )

        # High-frequency stopband protection for every non-top way.
        if idx < n_ways - 1:
            s_lo = min(0.42 * fs, max(pb_hi * 4.5, pb_hi + 1000.0))
            if s_lo < 0.44 * fs:
                sm = (f >= s_lo) & (f <= 0.46 * fs)
                if np.any(sm):
                    rel_db = float(20.0 * math.log10(max(float(np.max(h_mag[sm])), 1e-15) / pb_peak))
                    if rel_db > -20.0:
                        raise ValueError(
                            f"FIR {side}_{wid} failed HF band-routing protection: {s_lo:.0f}-{0.46*fs:.0f} Hz "
                            f"gain {rel_db:+.1f} dB rel passband exceeds -20 dB (swapped filter?)"
                        )

        routing_stats[wid] = dict(passband_hz=[round(pb_lo, 1), round(pb_hi, 1)], passband_peak=round(pb_peak, 5))

    return dict(hash_verified=hash_verified, routing_ok=True, ways=routing_stats)


def export_crossover_bundle(
    cfg: SpeakerConfig,
    out_dir: Path,
    left_taps: np.ndarray,
    right_taps: np.ndarray,
    *,
    meta: dict,
    headroom_db: float | None = None,
    camilla_bin: Path | None = None,
) -> dict:
    """Write `2*N`-channel CamillaDSP WAV FIRs + file-render parity config (`playback_authorized=False`)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_ways = cfg.n_ways
    fs = cfg.sample_rate
    hd_db = cfg.crossover.headroom_db if headroom_db is None else float(headroom_db)
    if left_taps.shape != right_taps.shape or left_taps.ndim != 2 or left_taps.shape[0] != n_ways:
        raise ValueError(f"Expected ({n_ways}, taps) FIR arrays for left and right")

    l1_max = float(max(np.max(np.sum(np.abs(left_taps), axis=1)), np.max(np.sum(np.abs(right_taps), axis=1))))
    scale = min(1.0, (10.0 ** (hd_db / 20.0)) / max(l1_max, 1e-12))
    taps_count = left_taps.shape[1]

    channels: list[tuple[str, str, str]] = []
    scaled: dict[tuple[str, str], np.ndarray] = {}
    wav_sha256: dict[str, str] = {}
    for w_idx, way in enumerate(cfg.ways):
        wid = way.id
        for side_name, arr in (("left", left_taps[w_idx]), ("right", right_taps[w_idx])):
            fir = (arr * scale).astype(np.float32)
            fname = f"{side_name}_{wid}.wav"
            fpath = out / fname
            wavfile.write(fpath, fs, fir)
            wav_sha256[fname] = hashlib.sha256(fpath.read_bytes()).hexdigest()
            channels.append((side_name, wid, fname))
            scaled[(side_name, wid)] = fir

    n_out = 2 * n_ways
    n_in = 256
    probes = np.zeros((n_in, 2), dtype=np.float32)
    probes[19, 0] = 0.5
    probes[127, 1] = -0.35
    frames = ((n_in + taps_count - 1 + 1023) // 1024) * 1024
    stim = np.zeros((frames, 2), dtype=np.float32)
    stim[:n_in] = probes
    wavfile.write(out / "stimulus.wav", fs, stim)

    config: dict = {
        "devices": {
            "samplerate": fs,
            "chunksize": 1024,
            "capture": {"type": "WavFile", "filename": "stimulus.wav"},
            "playback": {"type": "File", "channels": n_out, "format": "F32_LE", "filename": "render.f32"},
        },
        "mixers": {"stereo_to_ways": {"channels": {"in": 2, "out": n_out}, "mapping": []}},
        "filters": {},
        "pipeline": [{"type": "Mixer", "name": "stereo_to_ways"}],
    }
    expected = np.zeros((frames, n_out), dtype=np.float32)
    for idx, (side_name, wid, fname) in enumerate(channels):
        src = 0 if side_name == "left" else 1
        key = f"{side_name}_{wid}"
        config["mixers"]["stereo_to_ways"]["mapping"].append(
            {"dest": idx, "sources": [{"channel": src, "gain": 0}]}
        )
        config["filters"][key] = {"type": "Conv", "parameters": {"type": "Wav", "filename": fname}}
        config["pipeline"].append({"type": "Filter", "channels": [idx], "names": [key]})
        expected[:, idx] = signal.fftconvolve(stim[:, src].astype(float), scaled[(side_name, wid)].astype(float))[:frames]

    (out / "file-render.yml").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    np.save(out / "expected.npy", expected)

    camilla_error = None
    if camilla_bin is not None and Path(camilla_bin).is_file():
        binary = str(Path(camilla_bin).resolve())
        subprocess.run([binary, "--check", "file-render.yml"], cwd=out, check=True, timeout=15)
        (out / "render.f32").unlink(missing_ok=True)
        subprocess.run([binary, "file-render.yml"], cwd=out, check=True, timeout=30)
        actual = np.fromfile(out / "render.f32", dtype="<f4").reshape(expected.shape)
        camilla_error = float(np.max(np.abs(actual - expected)))
        if camilla_error > 2e-6:
            raise ValueError(f"CamillaDSP render mismatch {camilla_error:.3g} > 2e-6 FS")

    fir_origin = int((meta.get("fir_meta") or {}).get("origin", taps_count // 2))
    report = dict(
        playback_authorized=False,
        sample_rate=fs,
        ways=list(cfg.way_ids),
        taps=taps_count,
        fir_origin=fir_origin,
        nominal_delay_ms=round(float(fir_origin / float(fs) * 1000.0), 2),
        common_trim_db=round(20.0 * math.log10(scale), 4),
        peak_l1_upper_bound=round(l1_max * scale, 5),
        channel_order=[f"{s}_{w}" for s, w, _ in channels],
        wav_sha256=wav_sha256,
        camilla_max_abs_error=camilla_error,
        design=meta,
    )
    (out / "design.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
