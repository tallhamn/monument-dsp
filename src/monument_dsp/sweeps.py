"""Zero-padded linear FFT deconvolution, loopback timing lock, causal FDW gating, and QC helpers.

Zero audio device I/O. Operates at arbitrary `sample_rate` from `SpeakerConfig`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
from scipy import fft as sp_fft, signal
from scipy.io import wavfile

from .config import SpeakerConfig


def atomic_json(path: Path, data: dict, *, fsync: bool = False) -> None:
    """Atomically write finite JSON to `path` via temporary sibling file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with tmp.open("wb") as fh:
        fh.write(raw)
        if fsync:
            fh.flush()
            os.fsync(fh.fileno())
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_wav_mono(path: Path, *, expected_fs: int) -> np.ndarray:
    """Load mono WAV as float64 normalized to [-1, 1] and verify sample rate & finiteness."""
    sr, data = wavfile.read(path)
    if sr != expected_fs:
        raise ValueError(f"Expected {expected_fs} Hz WAV at {path}, got {sr}")
    arr = np.asarray(data, dtype=float)
    if np.issubdtype(data.dtype, np.integer):
        arr /= float(np.iinfo(data.dtype).max)
    out = arr.reshape(-1)
    if not len(out) or not np.isfinite(out).all():
        raise ValueError(f"Empty or non-finite WAV at {path}")
    return out


def measure_loopback_offset(
    loopback: np.ndarray,
    stimulus: np.ndarray,
    *,
    converter_delay_samples: float = 0.0,
    min_correlation: float = 0.98,
    clip_limit: float = 0.95,
) -> dict:
    """Measure exact sub-sample round-trip delay from a simultaneous loopback capture.

    Returns effective acoustic origin offset = measured_lag_samples + converter_delay_samples.
    For analog cable loopback, pass converter_delay_samples=0.0.
    For internal mixer digital loopback, pass the interface's nominal DAC+ADC group delay.
    """
    ref = np.asarray(loopback, dtype=float).reshape(-1)
    x = np.asarray(stimulus, dtype=float).reshape(-1)
    if len(ref) != len(x) or not np.isfinite(ref).all() or not np.isfinite(x).all():
        raise ValueError("Loopback and stimulus must be finite and equal length")
    if float(np.max(np.abs(ref))) >= clip_limit:
        raise ValueError("Loopback channel clipped")
    x_norm = float(np.linalg.norm(x))
    r_norm = float(np.linalg.norm(ref))
    if x_norm <= 1e-12 or r_norm <= 1e-12:
        raise ValueError("Missing loopback or stimulus signal")

    n = len(x)
    nfft = sp_fft.next_fast_len(2 * n - 1, real=True)
    r_fft = sp_fft.rfft(ref, n=nfft)
    x_fft = sp_fft.rfft(x, n=nfft)
    r_conj_x = r_fft * np.conj(x_fft)
    cc = sp_fft.irfft(r_conj_x, n=nfft)

    max_lag = min(n // 2, len(cc) - 2)
    search = cc[:max_lag]
    idx = int(np.argmax(np.abs(search)))
    signed_peak = float(search[idx])
    if signed_peak < 0.0:
        raise ValueError("Inverted loopback polarity")

    frac = 0.0
    if 0 < idx < max_lag - 1:
        y0, y1, y2 = float(search[idx - 1]), float(search[idx]), float(search[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-15:
            frac = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))

    lag = float(idx) + frac
    f_norm = sp_fft.rfftfreq(nfft)
    cross = r_conj_x * np.exp(2j * np.pi * f_norm * lag)
    weights = np.full(len(cross), 2.0)
    weights[0] = 1.0
    if nfft % 2 == 0:
        weights[-1] = 1.0
    inner = float(np.sum(np.real(cross) * weights) / nfft)
    corr = inner / max(1e-15, r_norm * x_norm)
    if corr < min_correlation:
        raise ValueError(f"Weak loopback correlation ({corr:.4f} < {min_correlation})")

    return dict(
        measured_lag_samples=lag,
        converter_delay_samples=float(converter_delay_samples),
        total_origin_samples=lag + float(converter_delay_samples),
        correlation=corr,
        loopback_peak_dbfs=float(20.0 * math.log10(max(1e-15, float(np.max(np.abs(ref)))))),
    )


def deconvolve_linear(
    mic: np.ndarray,
    stimulus: np.ndarray,
    *,
    sweep_hz: tuple[float, float],
    origin_samples: float = 0.0,
    lead_s: float = 0.5,
    fs: int = 48000,
    regularization: float = 1e-6,
) -> dict:
    """Zero-padded linear FFT deconvolution with quiet pre-roll/post-roll Welch noise floor."""
    y = np.asarray(mic, dtype=float).reshape(-1)
    x = np.asarray(stimulus, dtype=float).reshape(-1)
    if len(y) != len(x) or not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("Mic and stimulus must be finite and equal length")

    n = len(x)
    nfft = sp_fft.next_fast_len(2 * n, real=True)
    f = sp_fft.rfftfreq(nfft, 1.0 / fs)
    x_fft = sp_fft.rfft(x, n=nfft)
    y_fft = sp_fft.rfft(y, n=nfft)
    p = x_fft.real * x_fft.real + x_fft.imag * x_fft.imag
    p_max = float(np.max(p))
    if p_max <= 1e-24:
        raise ValueError("Zero stimulus energy")

    lo, hi = float(sweep_hz[0]), float(sweep_hz[1])
    taper = (
        np.sin(np.pi / 2.0 * np.clip((f - lo) / (0.05 * lo), 0.0, 1.0)) ** 2
        * np.sin(np.pi / 2.0 * np.clip((hi - f) / (0.05 * hi), 0.0, 1.0)) ** 2
    )
    phase_align = np.exp(2j * np.pi * f * origin_samples / fs)
    h_raw = (y_fft * np.conj(x_fft) / (p + p_max * regularization)) * phase_align
    ir = sp_fft.irfft(h_raw * taper, n=nfft)

    pre_n = max(1024, min(n // 4, round(max(0.1, lead_s - 0.05) * fs)))
    lead = y[:pre_n]
    nperseg = min(8192, pre_n)
    fn, psd = signal.welch(lead, fs=fs, nperseg=nperseg, detrend="constant")
    post_n = min(pre_n, round(0.40 * fs))
    if post_n >= 1024 and n > 2 * post_n and float(np.max(np.abs(x[-post_n:]))) == 0.0:
        _, psd_post = signal.welch(y[-post_n:], fs=fs, nperseg=min(nperseg, post_n), detrend="constant")
        if len(psd_post) == len(psd):
            psd = np.minimum(psd, psd_post)
    noise_psd_f = np.interp(f, fn, psd)
    noise_power_y = np.maximum(1e-30, noise_psd_f * n * fs / 2.0)
    y_power = y_fft.real * y_fft.real + y_fft.imag * y_fft.imag
    snr_db = 10.0 * np.log10(np.maximum(1e-12, y_power / noise_power_y - 1.0))

    p_rel = p / p_max
    usable = (f >= lo) & (f <= hi) & (p_rel >= 1e-4) & (snr_db >= 20.0)
    return dict(
        ir=ir,
        nfft=nfft,
        freq=f,
        H=h_raw,
        taper=taper,
        power_rel=p_rel,
        snr_db=snr_db,
        noise_psd=noise_psd_f,
        usable=usable,
        origin_samples=float(origin_samples),
        fs=int(fs),
    )


def find_direct_arrival_index(
    ir: np.ndarray,
    *,
    search_start: int = 0,
    search_ms: float = 50.0,
    fs: int = 48000,
) -> int:
    """Locate the direct acoustic impulse peak inside a causal search window."""
    nfft = len(ir)
    s0 = max(0, int(search_start))
    s1 = min(nfft // 2, s0 + max(32, round(search_ms * fs / 1000.0)))
    if s1 <= s0:
        return s0
    return int(s0 + np.argmax(np.abs(ir[s0:s1])))


def subsample_arrival_index(
    ir: np.ndarray,
    *,
    search_start: int = 0,
    search_ms: float = 50.0,
    fs: int = 48000,
) -> float:
    """Sub-sample direct arrival index (samples) via 3-point parabolic peak interpolation."""
    idx = find_direct_arrival_index(ir, search_start=search_start, search_ms=search_ms, fs=fs)
    if 0 < idx < len(ir) - 1:
        y0, y1, y2 = abs(float(ir[idx - 1])), abs(float(ir[idx])), abs(float(ir[idx + 1]))
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-15:
            return float(idx) + float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    return float(idx)


def direct_ir_drift_samples(
    ir_ref: np.ndarray,
    ir_other: np.ndarray,
    *,
    search_start: int = 0,
    search_ms: float = 60.0,
    win_ms: float = 25.0,
    fs: int = 48000,
) -> tuple[float, bool]:
    """Sub-sample acoustic arrival shift (samples) and polarity consistency between two IRs."""
    d0 = find_direct_arrival_index(ir_ref, search_start=search_start, search_ms=search_ms, fs=fs)
    di = find_direct_arrival_index(ir_other, search_start=search_start, search_ms=search_ms, fs=fs)
    win_n = max(16, round(win_ms * fs / 1000.0))
    w0 = ir_ref[(d0 + np.arange(-win_n, win_n + 1)) % len(ir_ref)]
    wi = ir_other[(di + np.arange(-win_n, win_n + 1)) % len(ir_other)]
    cc = signal.correlate(wi, w0, mode="full")
    pk = int(np.argmax(np.abs(cc)))
    pol_ok = bool(float(cc[pk]) >= 0.0)
    frac = 0.0
    if 0 < pk < len(cc) - 1:
        y0, y1, y2 = float(cc[pk - 1]), float(cc[pk]), float(cc[pk + 1])
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-15:
            frac = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    drift = float((di - d0) + (pk - (len(w0) - 1)) + frac)
    return drift, pol_ok


def gate_impulse_response(
    ir: np.ndarray,
    hz_grid: np.ndarray,
    *,
    direct_idx: int,
    pre_ms: float = 1.5,
    post_ms: float = 14.0,
    fs: int = 48000,
) -> np.ndarray:
    """Apply an asymmetric causal reflection gate and evaluate exact complex H(hz_grid).

    Demodulates `direct_idx` before FFT interpolation so inter-driver arrival phase is
    preserved accurately with zero chord-interpolation attenuation.
    """
    nfft = len(ir)
    pre_n = max(8, min(nfft // 8, round(pre_ms * fs / 1000.0)))
    post_n = max(32, min(nfft // 3, round(post_ms * fs / 1000.0)))
    fade_out = max(12, round(0.25 * post_n))
    flat_n = max(1, post_n - fade_out)

    win = np.zeros(pre_n + post_n + 1, dtype=float)
    win[:pre_n] = 0.5 * (1.0 - np.cos(np.pi * np.arange(pre_n) / pre_n))
    win[pre_n : pre_n + flat_n + 1] = 1.0
    if fade_out > 0:
        win[pre_n + flat_n + 1 :] = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, fade_out + 1) / fade_out))

    idx = (int(direct_idx) + np.arange(-pre_n, post_n + 1)) % nfft
    gated_demod = np.zeros(nfft, dtype=float)
    demod_idx = np.arange(-pre_n, post_n + 1) % nfft
    gated_demod[demod_idx] = ir[idx] * win

    f_fft = sp_fft.rfftfreq(nfft, 1.0 / fs)
    h0 = sp_fft.rfft(gated_demod, n=nfft)
    q = np.asarray(hz_grid, dtype=float)
    h0_q = np.interp(q, f_fft, h0.real) + 1j * np.interp(q, f_fft, h0.imag)
    return h0_q * np.exp(-2j * np.pi * q * (float(direct_idx) / float(fs)))


def fdw_transfer_from_ir(
    ir: np.ndarray,
    hz_grid: np.ndarray,
    *,
    direct_idx: int,
    pre_ms: float = 1.5,
    pre_ms_wide: float | None = None,
    wide_post_ms: float = 14.0,
    tight_post_ms: float | None = None,
    blend_hz: tuple[float, float] | None = None,
    sub_pre_ms: float | None = None,
    sub_post_ms: float | None = None,
    sub_blend_hz: tuple[float, float] | None = None,
    fs: int = 48000,
) -> np.ndarray:
    """Multi-zone causal Frequency-Dependent Window (FDW) transfer evaluation on `hz_grid`."""
    f = np.asarray(hz_grid, dtype=float)
    pw = float(pre_ms if pre_ms_wide is None else pre_ms_wide)
    h_wide = gate_impulse_response(ir, f, direct_idx=direct_idx, pre_ms=pw, post_ms=wide_post_ms, fs=fs)

    if sub_post_ms is not None and sub_post_ms > wide_post_ms + 0.5 and sub_blend_hz is not None:
        sp = float(pw if sub_pre_ms is None else sub_pre_ms)
        h_sub = gate_impulse_response(ir, f, direct_idx=direct_idx, pre_ms=sp, post_ms=sub_post_ms, fs=fs)
        s0, s1 = float(sub_blend_hz[0]), float(sub_blend_hz[1])
        u_sub = np.clip(np.log(np.maximum(f, 1e-6) / s0) / math.log(s1 / s0), 0.0, 1.0)
        w_wide = np.sin(0.5 * np.pi * u_sub) ** 2
        h_base = (1.0 - w_wide) * h_sub + w_wide * h_wide
    else:
        h_base = h_wide

    if tight_post_ms is None or tight_post_ms >= wide_post_ms - 0.1:
        return h_base
    h_tight = gate_impulse_response(ir, f, direct_idx=direct_idx, pre_ms=pre_ms, post_ms=tight_post_ms, fs=fs)
    if blend_hz is None:
        b0 = max(320.0, 0.90 / max(float(tight_post_ms) * 1e-3, 1e-4))
        b1 = b0 * 1.65
    else:
        b0, b1 = float(blend_hz[0]), float(blend_hz[1])
    u = np.clip(np.log(np.maximum(f, 1e-6) / b0) / math.log(b1 / b0), 0.0, 1.0)
    w_t = np.sin(0.5 * np.pi * u) ** 2
    return (1.0 - w_t) * h_base + w_t * h_tight


def gated_bass_quality(
    cfg: SpeakerConfig,
    way_id: str,
    decs: list[dict],
    hz: np.ndarray,
    *,
    repeat_drift_samples: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-take impulse-gated bass SNR proxy using delayed noise gates + repeat complex residual."""
    way = cfg.way(way_id)
    qc = way.qc
    fs = cfg.sample_rate
    if qc is None or qc.gp_bass_hz is None or qc.sub_window is None or len(decs) < 2:
        return np.zeros(len(hz), dtype=bool), np.zeros((len(decs), 0), dtype=float)
    low, high = qc.gp_bass_hz
    band = (hz >= low) & (hz <= high)
    f = hz[band]
    if not np.any(band):
        return band, np.zeros((len(decs), 0), dtype=float)

    pre, post, blend = qc.sub_window
    responses, noise, support = [], [], []
    for d in decs[:2]:
        ir = d["ir"]
        direct = find_direct_arrival_index(ir, search_start=0, search_ms=60.0, fs=fs)

        def _gated(delay_s: float) -> np.ndarray:
            return fdw_transfer_from_ir(
                ir,
                f,
                direct_idx=direct + round(delay_s * fs),
                pre_ms_wide=qc.wide_pre_ms,
                wide_post_ms=25.0,
                sub_pre_ms=pre,
                sub_post_ms=post,
                sub_blend_hz=blend,
                fs=fs,
            )

        responses.append(_gated(0.0))
        noise.append(np.mean([np.abs(_gated(t)) ** 2 for t in (0.8, 1.55, 2.3, 3.05)], axis=0))
        raw = d["power_rel"] >= 1e-4
        support.append(np.interp(f, d["freq"], raw.astype(float)) >= 0.5)

    r0, r1 = responses[0], responses[1]
    if abs(repeat_drift_samples) > 1e-9:
        r1 = r1 * np.exp(+2j * np.pi * f * (repeat_drift_samples / float(fs)))
    residual = np.abs(r0 - r1) ** 2 / 2.0
    floor = np.maximum(np.maximum(noise, residual), 1e-30)
    ratio = np.abs(responses) ** 2 / floor - 1.0
    snr = 10.0 * np.log10(np.maximum(ratio, 1e-12))
    return band, np.where(np.asarray(support) & np.isfinite(snr), snr, -120.0)
