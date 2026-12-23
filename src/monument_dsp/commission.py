"""Config-driven hardware commissioning helpers and fixed linear-phase protection FIR builder.

Offline by default: never opens an audio device at import or during dry-run/build-fixed.
Live playback requires explicit `--live` and operator channel confirmation token (`CH<n>`).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy import fft as sp_fft, signal
from scipy.io import wavfile

from . import capture
from .config import SpeakerConfig
from .physics import dbu_to_vrms, effective_sensitivity_db_2v83

FIXED_DEFAULT_TAPS = 4097
SPL_ANCHOR_BAND_HZ = (800.0, 1250.0)


def expected_voltmeter_vrms(
    cfg: SpeakerConfig,
    way_id: str,
    *,
    main_db: float = -31.0,
    tone_dbfs: float = -20.0,
    full_scale_dbu: float | None = None,
) -> dict:
    """Expected AC RMS voltage across amplifier output terminals for a pure sine tone."""
    fs_dbu = cfg.default_reference_level.full_scale_dbu if full_scale_dbu is None else float(full_scale_dbu)
    amp_gain_db = cfg.amp_gain_db_for(way_id)
    line_vrms = dbu_to_vrms(fs_dbu + float(main_db) + float(tone_dbfs))
    amp_vrms = line_vrms * (10.0 ** (amp_gain_db / 20.0))
    return dict(
        way=way_id,
        main_db=float(main_db),
        tone_dbfs=float(tone_dbfs),
        full_scale_dbu=float(fs_dbu),
        assumed_amp_gain_db=float(amp_gain_db),
        expected_line_vrms=float(line_vrms),
        expected_terminal_vrms=float(amp_vrms),
    )


def infer_amp_gain_db(
    cfg: SpeakerConfig,
    way_id: str,
    measured_vrms: float,
    *,
    main_db: float = -31.0,
    tone_dbfs: float = -20.0,
    full_scale_dbu: float | None = None,
) -> dict:
    """Back-solve installed amplifier voltage gain (dB) from an AC RMS multimeter reading."""
    if not (measured_vrms > 0.0 and math.isfinite(measured_vrms)):
        raise ValueError("Measured AC RMS voltage must be positive and finite")
    fs_dbu = cfg.default_reference_level.full_scale_dbu if full_scale_dbu is None else float(full_scale_dbu)
    expected_gain = cfg.amp_gain_db_for(way_id)
    line_vrms = dbu_to_vrms(fs_dbu + float(main_db) + float(tone_dbfs))
    gain_db = 20.0 * math.log10(float(measured_vrms) / line_vrms)
    delta = gain_db - expected_gain
    return dict(
        way=way_id,
        measured_vrms=float(measured_vrms),
        calculated_line_vrms=float(line_vrms),
        inferred_amp_gain_db=round(float(gain_db), 3),
        configured_amp_gain_db=float(expected_gain),
        delta_vs_configured_db=round(float(delta), 3),
        matches_configured=bool(abs(delta) <= 0.8),
    )


def voltmeter_tone(
    *,
    fs: int = 48000,
    seconds: float = 8.0,
    freq_hz: float = 100.0,
    peak_dbfs: float = -20.0,
) -> np.ndarray:
    """Pure faded sine wave for safe handheld AC RMS multimeter verification."""
    if not (50.0 <= freq_hz <= 400.0 and -60.0 <= peak_dbfs <= -10.0 and 1.0 <= seconds <= 20.0):
        raise ValueError("Voltmeter tone settings out of safe bounds")
    n = round(seconds * fs)
    t = np.arange(n, dtype=float) / fs
    fade = min(n // 4, round(0.25 * fs))
    env = np.ones(n, dtype=float)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
    env[:fade] = ramp
    env[-fade:] = ramp[::-1]
    amp = 10.0 ** (peak_dbfs / 20.0)
    return (amp * env * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def cable_pilot_wave(
    cfg: SpeakerConfig,
    way_id: str,
    *,
    peak_dbfs: float = -33.0,
    seconds: float = 1.0,
) -> np.ndarray:
    """Whisper-quiet, strictly band-limited 1 s chirp for confirming physical cable routing."""
    way = cfg.way(way_id)
    assert way.qc is not None
    if not (-60.0 <= peak_dbfs <= -24.0):
        raise ValueError("Pilot peak must remain in [-60, -24] dBFS")
    fs = cfg.sample_rate
    lo, hi = way.qc.pilot_band_hz
    n = round(seconds * fs)
    t = np.arange(n, dtype=float) / fs
    raw = signal.chirp(t, lo, seconds, hi, method="logarithmic") * signal.windows.tukey(n, 0.15)
    x = np.pad(raw, (fs // 4, fs // 4))
    hp = signal.butter(6, max(10.0, lo * 0.9), "highpass", fs=fs, output="sos")
    lp = signal.butter(6, min(hi * 1.1, 0.45 * fs), "lowpass", fs=fs, output="sos")
    x = signal.sosfilt(lp, signal.sosfilt(hp, x))
    x *= (10.0 ** (peak_dbfs / 20.0)) / max(float(np.max(np.abs(x))), 1e-12)
    return x.astype(np.float32)


def _design_protection_fir(cfg: SpeakerConfig, way_id: str, taps: int) -> np.ndarray:
    """Linear-phase high-attenuation Kaiser FIR protection filter for one way."""
    way = cfg.way(way_id)
    assert way.protection_fir is not None
    fs = cfg.sample_rate
    hp = way.protection_fir.hp_hz
    lp = way.protection_fir.lp_hz
    if lp is None or lp >= 0.48 * fs:
        h = signal.firwin(taps, hp, pass_zero="highpass", window=("kaiser", 9.0), fs=fs)
    else:
        h = signal.firwin(taps, [hp, lp], pass_zero="bandpass", window=("kaiser", 9.0), fs=fs)
    return h.astype(np.float64)


def _banks_hash(root: Path, way_ids: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    for side in ("left", "right"):
        for wid in way_ids:
            h.update(hashlib.sha256((root / side / f"{wid}.wav").read_bytes()).digest())
    return h.hexdigest()


def validate_fixed_stage(
    cfg: SpeakerConfig,
    folder: Path,
    source_mode: str,
) -> tuple[dict[str, np.ndarray], dict]:
    """Load and SHA-256 verify a fixed protection & gain FIR bank directory."""
    fdir = Path(folder)
    m = json.loads((fdir / "fixed.json").read_text(encoding="utf-8"))
    if (
        m.get("mode") != source_mode
        or m.get("rate") != cfg.sample_rate
        or m.get("contents") != "fixed-protection-and-gains"
        or tuple(m.get("ways", ())) != cfg.way_ids
        or not str(m.get("source", "")).strip()
        or type(m.get("origin")) is not int
    ):
        raise ValueError("Wrong origin, mode, ways, or missing fixed-stage provenance")
    if _banks_hash(fdir, cfg.way_ids) != m.get("sha256"):
        raise ValueError("Fixed-stage WAV checksum mismatch")
    banks = {}
    for side in ("left", "right"):
        rows = []
        for wid in cfg.way_ids:
            sr, data = wavfile.read(fdir / side / f"{wid}.wav")
            if sr != cfg.sample_rate or data.ndim != 1:
                raise ValueError(f"Invalid fixed-stage WAV {side}/{wid}.wav")
            rows.append(np.asarray(data, dtype=np.float64))
        banks[side] = np.stack(rows, axis=0)
        if not (0 <= m["origin"] < banks[side].shape[1]):
            raise ValueError("Invalid common origin")
    return banks, m


def build_fixed_stage(
    cfg: SpeakerConfig,
    out_dir: Path,
    *,
    mode: str = "live",
    source: str | None = None,
    right_trim_db: dict[str, float] | None = None,
    left_trim_db: dict[str, float] | None = None,
    taps: int = FIXED_DEFAULT_TAPS,
) -> dict:
    """Build and SHA-256 verify an N-way fixed protection & gain FIR bank."""
    if mode not in ("live", "simulation"):
        raise ValueError("mode must be 'live' or 'simulation'")
    if taps % 2 == 0 or taps > 32769:
        raise ValueError("taps must be odd and <= 32769")

    fs = cfg.sample_rate
    way_ids = cfg.way_ids
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)

    trims = {"right": {w: 0.0 for w in way_ids}, "left": {w: 0.0 for w in way_ids}}
    for side, custom in (("right", right_trim_db), ("left", left_trim_db)):
        if custom:
            for w, val in custom.items():
                if w not in way_ids or not (-12.0 <= float(val) <= 0.0):
                    raise ValueError(f"Trim for {side}.{w} must be cut-only in [-12, 0] dB")
                trims[side][w] = float(val)

    nfft = 65536
    f = sp_fft.rfftfreq(nfft, 1.0 / fs)
    base_kernels = {w: _design_protection_fir(cfg, w, taps=taps) for w in way_ids}
    l1_max = max(float(np.sum(np.abs(h))) for h in base_kernels.values())
    common_scale = min(1.0, 0.99 / max(l1_max, 1e-12))

    checks = {}
    for side in ("left", "right"):
        (out / side).mkdir()
        for wid in way_ids:
            scale = common_scale * (10.0 ** (trims[side][wid] / 20.0))
            h = (base_kernels[wid] * scale).astype(np.float64)
            wavfile.write(out / side / f"{wid}.wav", fs, h)
            if side == "right":
                h_mag = np.abs(sp_fft.rfft(h, n=nfft))
                h_db = 20.0 * np.log10(np.maximum(h_mag, 1e-12))
                pf = cfg.way(wid).protection_fir
                assert pf is not None
                p_lo = pf.hp_hz * 1.4
                p_hi = min(0.45 * fs, (pf.lp_hz * 0.72) if pf.lp_hz else 0.42 * fs)
                p_mask = (f >= p_lo) & (f <= max(p_hi, p_lo * 1.15))
                pass_ripple = float(np.ptp(h_db[p_mask])) if np.any(p_mask) else 0.0
                stop_lo = float(np.max(h_db[f <= pf.hp_hz * 0.5])) if pf.hp_hz * 0.5 > f[1] else None
                stop_hi = (
                    float(np.max(h_db[f >= pf.lp_hz * 1.6]))
                    if (pf.lp_hz is not None and pf.lp_hz * 1.6 < 0.48 * fs)
                    else None
                )
                checks[wid] = dict(
                    hp_hz=pf.hp_hz,
                    lp_hz=pf.lp_hz,
                    l1_norm=round(float(np.sum(np.abs(h))), 5),
                    passband_ripple_db=round(pass_ripple, 4),
                    stopband_low_max_db=None if stop_lo is None else round(stop_lo, 2),
                    stopband_high_max_db=None if stop_hi is None else round(stop_hi, 2),
                )

    digest = _banks_hash(out, way_ids)
    meta = dict(
        mode=mode,
        rate=fs,
        ways=list(way_ids),
        contents="fixed-protection-and-gains",
        source=source or f"{cfg.project.name} ({cfg.hardware.amplifier.model})",
        origin=taps // 2,
        taps=taps,
        common_trim_db=round(float(20.0 * math.log10(common_scale)), 4),
        per_way_trim_db=trims,
        protection_checks=checks,
        playback_authorized=False,
        sha256=digest,
    )
    (out / "fixed.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    validate_fixed_stage(cfg, out, mode)
    return meta


def spl_anchor_noise(
    *,
    fs: int = 48000,
    seconds: float = 8.0,
    rms_dbfs: float = -14.0,
    band_hz: tuple[float, float] = SPL_ANCHOR_BAND_HZ,
    seed: int = 2026,
) -> np.ndarray:
    """800-1250 Hz band-limited noise (1 kHz center where A/C/Z weighting = 0 dB) for SPL anchoring."""
    if not (2.0 <= seconds <= 20.0 and -40.0 <= rms_dbfs <= -10.0):
        raise ValueError("SPL anchor settings out of safe bounds")
    rng = np.random.default_rng(seed)
    n_active = round(seconds * fs)
    raw = rng.standard_normal(n_active + fs)
    sos = signal.butter(8, list(band_hz), btype="bandpass", fs=fs, output="sos")
    filt = signal.sosfiltfilt(sos, raw)[fs // 2 : fs // 2 + n_active]
    cur_rms = float(np.sqrt(np.mean(filt ** 2)))
    target_rms = 10.0 ** (rms_dbfs / 20.0)
    filt = filt * (target_rms / max(cur_rms, 1e-12))
    fade = round(0.25 * fs)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
    filt[:fade] *= ramp
    filt[-fade:] *= ramp[::-1]
    peak = float(np.max(np.abs(filt)))
    if peak >= 0.85:
        raise ValueError(f"Band-limited noise peak {peak:.3f} exceeds 0.85 FS safety ceiling")
    return np.concatenate([np.zeros(fs), filt, np.zeros(fs // 2)]).astype(np.float32)


def compute_spl_calibration(
    cfg: SpeakerConfig,
    mic_inband_rms_dbfs: float,
    phone_spl_db: float,
) -> dict:
    """Compute exact 0 dBFS (sample RMS=1.0) -> dB SPL conversion constant."""
    if not (40.0 <= phone_spl_db <= 115.0 and -120.0 <= mic_inband_rms_dbfs <= -1.0):
        raise ValueError("SPL reading or mic dBFS out of plausible measurement range")
    fs_spl = float(phone_spl_db - mic_inband_rms_dbfs)
    mic = cfg.hardware.microphone
    nominal_spl = None
    delta = None
    implied_mv_pa = None
    if mic.input_full_scale_dbu is not None:
        sample_rms1_v = dbu_to_vrms(mic.input_full_scale_dbu) * math.sqrt(2.0)
        implied_mv_pa = round(float(sample_rms1_v / (10.0 ** ((fs_spl - 94.0) / 20.0)) * 1000.0), 2)
        if mic.nominal_sensitivity_mv_pa is not None:
            nominal_spl = round(float(94.0 + 20.0 * math.log10(sample_rms1_v / (mic.nominal_sensitivity_mv_pa / 1000.0))), 2)
            delta = round(fs_spl - nominal_spl, 2)
    return dict(
        phone_spl_db=round(float(phone_spl_db), 2),
        mic_inband_rms_dbfs=round(float(mic_inband_rms_dbfs), 3),
        calibrated_0dbfs_spl_db=round(fs_spl, 2),
        nominal_0dbfs_spl_db=nominal_spl,
        delta_vs_nominal_db=delta,
        implied_mic_sensitivity_mv_pa=implied_mv_pa,
        within_3db_of_nominal=None if delta is None else bool(abs(delta) <= 3.0),
    )


def analyze_spl_anchor_recording(
    mic: np.ndarray,
    *,
    band_hz: tuple[float, float] = SPL_ANCHOR_BAND_HZ,
    fs: int = 48000,
    clip_limit: float = 0.50,
) -> dict:
    """Measure pre-roll ambient vs steady middle-window in-band & broadband mic RMS (dBFS)."""
    y = np.asarray(mic, dtype=float).reshape(-1)
    if len(y) < 3 * fs or not np.isfinite(y).all():
        raise ValueError("Invalid mic recording for SPL anchor")
    sos = signal.butter(6, list(band_hz), btype="bandpass", fs=fs, output="sos")
    y_band = signal.sosfiltfilt(sos, y)
    pre_s = slice(round(0.1 * fs), round(0.85 * fs))
    act_s = slice(round(1.5 * fs), len(y) - round(1.0 * fs))
    pre_rms = float(np.sqrt(np.mean(y_band[pre_s] ** 2)))
    act_band_rms = float(np.sqrt(np.mean(y_band[act_s] ** 2)))
    act_broad_rms = float(np.sqrt(np.mean(y[act_s] ** 2)))
    peak = float(np.max(np.abs(y)))
    def to_db(v: float) -> float:
        return round(float(20.0 * math.log10(max(v, 1e-12))), 3)
    snr = to_db(act_band_rms) - to_db(pre_rms)
    return dict(
        band_hz=list(band_hz),
        pre_ambient_inband_dbfs=to_db(pre_rms),
        active_inband_rms_dbfs=to_db(act_band_rms),
        active_broadband_rms_dbfs=to_db(act_broad_rms),
        peak_dbfs=to_db(peak),
        inband_snr_db=round(float(snr), 2),
        clipped=bool(peak >= clip_limit),
        clean_margin=bool(snr >= 20.0 and peak < clip_limit),
    )


def _pick_spl_anchor_way(cfg: SpeakerConfig, way_id: str | None) -> str:
    if way_id is not None:
        return cfg.way(way_id).id
    for w in cfg.ways:
        if w.sweep.start_hz <= 600.0 and w.sweep.end_hz >= 1600.0:
            return w.id
    return cfg.ways[0].id


def run_spl_anchor(
    cfg: SpeakerConfig,
    *,
    side: str = "right",
    way_id: str | None = None,
    main_db: float = -31.0,
    rms_dbfs: float = -14.0,
    seconds: float = 8.0,
    live: bool = False,
    phone_spl_db: float | None = None,
    out: Path | None = None,
) -> dict:
    """Play 800-1250 Hz band-limited noise on a midrange/woofer way and capture mic input."""
    wid = _pick_spl_anchor_way(cfg, way_id)
    way = cfg.way(wid)
    ch = cfg.outputs_for_side(side)[wid]
    fs = cfg.sample_rate
    wave = spl_anchor_noise(fs=fs, seconds=seconds, rms_dbfs=rms_dbfs)

    fs_dbu = cfg.default_reference_level.full_scale_dbu
    amp_gain = cfg.amp_gain_db_for(wid)
    line_vrms = dbu_to_vrms(fs_dbu + main_db + rms_dbfs) * math.sqrt(2.0)
    amp_vrms = line_vrms * (10.0 ** (amp_gain / 20.0))
    eff_sens = effective_sensitivity_db_2v83(way.driver)
    est_spl = float(eff_sens + 20.0 * math.log10(max(amp_vrms, 1e-12) / 2.83))

    if live:
        with capture.open_audio_loopback(cfg) as (eng, guard, _):
            guard()
            take = eng.take(wave, ch, ref_wave=wave, compute_timing=False)
            guard()
            mic = take["mic"]
    else:
        rng = np.random.default_rng(7)
        mic_cfg = cfg.hardware.microphone
        if mic_cfg.input_full_scale_dbu is not None and mic_cfg.nominal_sensitivity_mv_pa is not None:
            nom_spl = 94.0 + 20.0 * math.log10(
                (dbu_to_vrms(mic_cfg.input_full_scale_dbu) * math.sqrt(2.0)) / (mic_cfg.nominal_sensitivity_mv_pa / 1000.0)
            )
        else:
            nom_spl = 136.0
        target_mic_rms = 10.0 ** ((est_spl - nom_spl) / 20.0)
        wave_rms = float(np.sqrt(np.mean(wave[fs : -fs // 2].astype(float) ** 2)))
        mic = (wave * (target_mic_rms / max(wave_rms, 1e-12)) + rng.normal(0.0, 1e-5, len(wave))).astype(np.float32)

    stats = analyze_spl_anchor_recording(mic, fs=fs, clip_limit=cfg.hardware.microphone.adc_clip_limit)
    cal = compute_spl_calibration(cfg, stats["active_inband_rms_dbfs"], phone_spl_db) if phone_spl_db is not None else None
    report = dict(
        mode="live" if live else "simulation",
        side=side,
        way=wid,
        output_channel_1based=ch,
        mic_input_1based=cfg.hardware.microphone.input_channel,
        main_db=float(main_db),
        stimulus_rms_dbfs=float(rms_dbfs),
        estimated_amp_vrms=round(float(amp_vrms), 4),
        estimated_1m_spl_db=round(est_spl, 2),
        recording=stats,
        calibration=cal,
    )
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        wavfile.write(out / "mic-spl-anchor.wav", fs, mic)
        (out / "spl-anchor.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def loopback_probe_wave(*, fs: int = 48000, seconds: float = 1.0) -> np.ndarray:
    """Clean 200-12000 Hz log sweep with 0.5 s silent lead/tail guards for loopback checks."""
    n = round(seconds * fs)
    t = np.arange(n, dtype=float) / fs
    raw = signal.chirp(t, 200.0, seconds, min(12000.0, 0.42 * fs), method="logarithmic") * signal.windows.tukey(n, 0.1)
    pad = round(0.5 * fs)
    x = np.pad(raw, (pad, pad))
    x /= max(float(np.max(np.abs(x))), 1e-12)
    return x.astype(np.float32)


def run_loopback_check(
    cfg: SpeakerConfig,
    *,
    repeats: int = 2,
    simulate: bool = True,
    out: Path | None = None,
) -> dict:
    """Verify silent loopback timing lock & jitter with ALL speaker outputs strictly zero."""
    if repeats < 2:
        raise ValueError("Use at least 2 repeats to verify sample-accurate lag stability")
    fs = cfg.sample_rate
    lb = cfg.hardware.loopback
    probe = loopback_probe_wave(fs=fs)
    zeros = np.zeros_like(probe)

    takes = []
    if simulate:
        eng = capture.SimulationLoopbackEngine(cfg, loopback_lag_samples=1024.0)
        observed = dict(mode="simulation", loopback_input=lb.input_channel, loopback_output=lb.output_channel)
        for _ in range(repeats):
            takes.append(eng.take(zeros, (), ref_wave=probe))
    else:
        with capture.open_audio_loopback(cfg) as (eng, guard, observed):
            for _ in range(repeats):
                guard()
                t = eng.take(zeros, (), ref_wave=probe)
                guard()
                takes.append(t)

    per_take, lags, corrs, peaks = [], [], [], []
    for i, t in enumerate(takes, 1):
        tm = t["timing"]
        lb_sig = t["loopback"]
        mic_sig = t["mic"]
        lb_pk = float(np.max(np.abs(lb_sig)))
        mic_rms = float(np.sqrt(np.mean(mic_sig.astype(np.float64) ** 2)))
        mic_pk = float(np.max(np.abs(mic_sig)))
        lag = float(tm["measured_lag_samples"])
        origin = float(tm["total_origin_samples"])
        lags.append(lag)
        corrs.append(float(tm["correlation"]))
        peaks.append(lb_pk)
        per_take.append(
            dict(
                take=i,
                loopback_lag_samples=round(lag, 4),
                loopback_lag_ms=round(lag / fs * 1000.0, 4),
                acoustic_origin_samples=round(origin, 4),
                correlation=round(float(tm["correlation"]), 6),
                loopback_peak_fs=round(lb_pk, 5),
                loopback_peak_dbfs=round(20.0 * math.log10(max(lb_pk, 1e-12)), 2),
                mic_ambient_rms_dbfs=round(20.0 * math.log10(max(mic_rms, 1e-12)), 2),
                mic_ambient_peak_dbfs=round(20.0 * math.log10(max(mic_pk, 1e-12)), 2),
            )
        )

    lag_span = float(max(lags) - min(lags))
    min_corr = float(min(corrs))
    min_pk = float(min(peaks))
    max_pk = float(max(peaks))
    passed = bool(min_corr >= 0.995 and lag_span <= 0.10 and 0.05 <= min_pk and max_pk <= 0.60)
    report = dict(
        mode="simulation" if simulate else "live",
        loopback_mode=lb.mode,
        loopback_output_1based=lb.output_channel,
        loopback_input_1based=lb.input_channel,
        mic_input_1based=cfg.hardware.microphone.input_channel,
        speaker_outputs_driven=[],
        observed=observed,
        takes=per_take,
        lag_span_samples=round(lag_span, 5),
        min_correlation=round(min_corr, 6),
        passed=passed,
        note=(
            "PASS: clean, sample-stable loopback locked."
            if passed
            else "FAIL: verify loopback cable/routing and unity gain on the configured loopback channel."
        ),
    )
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "loopback-check.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def play_single_channel_live(
    cfg: SpeakerConfig,
    wave: np.ndarray,
    output_1based: int,
    *,
    confirmed: bool = False,
) -> None:
    """Explicit live playback of one mono channel with all other interface outputs silent."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Live playback requires optional dependency: pip install 'monument-dsp[live]'") from exc

    if not confirmed and not sys.stdin.isatty():
        raise ValueError("Live audio playback requires an interactive terminal or explicit --confirm token")
    idx, dev_info = capture.find_audio_device(sd, cfg)
    iface = cfg.hardware.interface
    if iface.forbid_system_default_output and sd.default.device[1] == idx:
        raise RuntimeError("OS default output must NOT be set to the speaker DAC interface")
    buf = np.zeros((len(wave), iface.output_channels), dtype=np.float32)
    buf[:, output_1based - 1] = wave
    extra = None
    if sd.query_hostapis(dev_info["hostapi"])["name"] == "Core Audio" and hasattr(sd, "CoreAudioSettings"):
        extra = sd.CoreAudioSettings(change_device_parameters=False, fail_if_conversion_required=True)
    sd.play(buf, samplerate=cfg.sample_rate, device=idx, extra_settings=extra, blocking=True, dither_off=True)
    st = sd.get_status()
    if st:
        raise RuntimeError(f"Audio stream reported status during single-channel playback: {st}")
