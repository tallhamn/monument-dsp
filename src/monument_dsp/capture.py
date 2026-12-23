"""Real-time-safe [Mic, Loopback] capture engine, PortAudio device guards, and offline simulator.

Never opens an audio device at import time. Supports arbitrary N-channel audio interfaces and
both macOS Core Audio (via hardware channel maps) and generic PortAudio backends (ALSA, WASAPI,
JACK, ASIO).
"""
from __future__ import annotations

from contextlib import contextmanager
from threading import Event
import numpy as np

from .config import SpeakerConfig
from .sweeps import measure_loopback_offset

MAX_BLOCKS = 4096


def find_audio_device(sd, cfg: SpeakerConfig) -> tuple[int, dict]:
    """Locate the unique configured PortAudio device and verify channel count & sample rate."""
    iface = cfg.hardware.interface
    fs = cfg.sample_rate
    all_devs = sd.query_devices()

    def _matches_hostapi(dev: dict) -> bool:
        if iface.hostapi is None:
            return True
        ha_name = sd.query_hostapis(dev["hostapi"])["name"]
        return ha_name.lower() == iface.hostapi.lower()

    exact = [d for d in all_devs if d["name"] == iface.name and _matches_hostapi(d)]
    candidates = exact or [
        d for d in all_devs if iface.name.lower() in d["name"].lower() and _matches_hostapi(d)
    ]
    if len(candidates) != 1:
        names = [d["name"] for d in candidates]
        raise ValueError(
            f"Expected exactly one matching audio device for {iface.name!r} "
            f"(hostapi={iface.hostapi!r}); found {len(candidates)}: {names}"
        )
    dev = candidates[0]
    if (
        int(round(dev["default_samplerate"])) != fs
        or dev["max_input_channels"] < iface.input_channels
        or dev["max_output_channels"] < iface.output_channels
    ):
        raise ValueError(
            f"Device {dev['name']!r} configuration mismatch: expected {fs} Hz and "
            f">= {iface.input_channels} in / {iface.output_channels} out, "
            f"got {dev['default_samplerate']} Hz, {dev['max_input_channels']} in / "
            f"{dev['max_output_channels']} out"
        )
    return int(dev["index"]), dev


class LoopbackEngine:
    """Real-time-safe synchronized [Microphone, Loopback] audio callback engine."""

    def __init__(
        self,
        cfg: SpeakerConfig,
        *,
        mic_clip: float | None = None,
        mapped_two_channel_input: bool = True,
    ):
        self.cfg = cfg
        self.fs = cfg.sample_rate
        self.mic_clip = float(cfg.hardware.microphone.adc_clip_limit if mic_clip is None else mic_clip)
        self.lb_clip = float(cfg.hardware.loopback.clip_limit)
        self.lb_gain = float(cfg.hardware.loopback.drive_gain)
        self.lb_out_0 = cfg.hardware.loopback.output_channel - 1
        self.mic_in_idx = 0 if mapped_two_channel_input else (cfg.hardware.microphone.input_channel - 1)
        self.lb_in_idx = 1 if mapped_two_channel_input else (cfg.hardware.loopback.input_channel - 1)
        self.allowed_outputs = cfg.all_speaker_outputs
        self._job = None
        self._offset = 0
        self._stamp_idx = 0
        self.error: str | None = None
        self.done = Event()
        self.done.set()
        self.frames = 0

    def process(self, inp, out, n, tm, status) -> None:
        out.fill(0)
        job = self._job
        self.frames += n
        if status and job is not None:
            self.error = f"stream status {status} at {self.frames}"
        if self.error or job is None:
            if self.error:
                self._job = None
                self.done.set()
            return

        wave, speaker_outputs, ref_wave, mic_buf, ref_buf, stamps = job
        pos = self._offset
        k = min(n, len(mic_buf) - pos)
        if not (0 < n <= self.fs // 2) or k <= 0:
            self.error = f"invalid audio block n={n}, k={k} at {pos}"
            self._job = None
            self.done.set()
            return

        mic_chunk = inp[:k, self.mic_in_idx]
        ref_chunk = inp[:k, self.lb_in_idx]
        mic_lo, mic_hi = float(mic_chunk.min()), float(mic_chunk.max())
        ref_lo, ref_hi = float(ref_chunk.min()), float(ref_chunk.max())
        if not (np.isfinite(mic_lo) and np.isfinite(mic_hi) and np.isfinite(ref_lo) and np.isfinite(ref_hi)):
            self.error = f"non-finite audio at {pos}"
        elif mic_hi >= self.mic_clip or mic_lo <= -self.mic_clip:
            self.error = f"mic ADC clip guard ({self.mic_clip:.2f}) exceeded at {pos}"
        elif ref_hi >= self.lb_clip or ref_lo <= -self.lb_clip:
            self.error = f"loopback clip guard ({self.lb_clip:.2f}) exceeded at {pos}"

        if self.error:
            self._job = None
            self.done.set()
            return

        mic_buf[pos : pos + k] = mic_chunk
        ref_buf[pos : pos + k] = ref_chunk

        si = self._stamp_idx
        if si < len(stamps):
            stamps[si, 0] = pos
            stamps[si, 1] = tm.inputBufferAdcTime
            stamps[si, 2] = tm.outputBufferDacTime
            self._stamp_idx = si + 1

        if speaker_outputs:
            if wave.ndim == 1:
                out[:k, speaker_outputs[0] - 1] = wave[pos : pos + k]
            else:
                for idx_w, ch in enumerate(speaker_outputs):
                    out[:k, ch - 1] = wave[idx_w, pos : pos + k]
        out[:k, self.lb_out_0] = ref_wave[pos : pos + k]

        self._offset += k
        if self._offset == len(mic_buf):
            self._job = None
            self.done.set()

    def take(
        self,
        wave: np.ndarray,
        speaker_outputs,
        *,
        ref_wave: np.ndarray | None = None,
        timeout_s: float = 25.0,
        compute_timing: bool = True,
    ) -> dict:
        """Capture one synchronized [Mic, Loopback] take.

        Pass `speaker_outputs=()` for a strictly silent loopback-only verification.
        """
        if self.error or not self.done.is_set():
            raise ValueError(self.error or "Engine busy")
        outs = (speaker_outputs,) if isinstance(speaker_outputs, int) else tuple(speaker_outputs)
        if any(ch not in self.allowed_outputs for ch in outs):
            raise ValueError(f"Speaker outputs {outs} not in configured outputs {sorted(self.allowed_outputs)}")
        if outs and wave.ndim == 1 and len(outs) != 1:
            raise ValueError("1D wave requires a single speaker output channel")
        if outs and wave.ndim == 2 and wave.shape[0] != len(outs):
            raise ValueError("2D multi-way wave must match len(speaker_outputs)")
        if not np.isfinite(wave).all():
            raise ValueError("Speaker output waveform contains NaN/Inf")
        if outs and float(np.max(np.abs(wave))) > 0.99:
            raise ValueError("Speaker output waveform exceeds 0.99 FS ceiling")

        n_frames = wave.shape[-1]
        base_ref = wave if ref_wave is None else ref_wave
        if base_ref.ndim != 1 or len(base_ref) != n_frames or not np.isfinite(base_ref).all():
            raise ValueError("ref_wave must be finite 1D with matching length")
        peak = float(np.max(np.abs(base_ref)))
        if peak <= 1e-12:
            raise ValueError("Zero reference signal")
        lb_drive = (base_ref.astype(np.float32) * (self.lb_gain / peak)).astype(np.float32)

        mic_buf = np.zeros(n_frames, dtype=np.float32)
        ref_buf = np.zeros(n_frames, dtype=np.float32)
        stamps = np.zeros((MAX_BLOCKS, 3), dtype=np.float64)

        self.done.clear()
        self._offset = 0
        self._stamp_idx = 0
        self._job = (wave.astype(np.float32, copy=False), outs, lb_drive, mic_buf, ref_buf, stamps)

        if not self.done.wait(timeout_s) or self.error:
            msg = self.error or "Capture stream timeout"
            self.error = msg
            self._job = None
            self.done.set()
            raise RuntimeError(msg)

        timing = (
            measure_loopback_offset(
                ref_buf,
                lb_drive,
                converter_delay_samples=self.cfg.hardware.loopback.converter_delay_samples,
                clip_limit=self.lb_clip,
            )
            if compute_timing
            else None
        )
        return dict(
            mic=mic_buf,
            loopback=ref_buf,
            loopback_drive=lb_drive,
            timing=timing,
            adc_dac=stamps[: self._stamp_idx].tolist(),
            outputs=list(outs),
            loopback_mode=self.cfg.hardware.loopback.mode,
        )


@contextmanager
def open_audio_loopback(cfg: SpeakerConfig, *, blocksize: int | None = None):
    """Open live duplex audio stream for configured interface. Only invoked from `--live` CLIs."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Live audio capture requires optional dependency: pip install 'monument-dsp[live]'") from exc

    idx, dev_info = find_audio_device(sd, cfg)
    iface = cfg.hardware.interface
    fs = cfg.sample_rate
    blk = iface.blocksize if blocksize is None else int(blocksize)
    ha_name = sd.query_hostapis(dev_info["hostapi"])["name"]
    is_coreaudio = ha_name == "Core Audio" and hasattr(sd, "CoreAudioSettings")

    engine = LoopbackEngine(cfg, mapped_two_channel_input=is_coreaudio)
    stream_ref: list = []

    def guard() -> None:
        active_ok = True if not stream_ref else bool(stream_ref[0].active and not stream_ref[0].stopped)
        cur_idx, _ = find_audio_device(sd, cfg)
        if (
            cur_idx != idx
            or (iface.forbid_system_default_output and sd.default.device[1] == idx)
            or not active_ok
            or engine.error
        ):
            raise RuntimeError(
                engine.error or "Audio device, stream state, sample rate, or OS default output safety guard tripped"
            )

    guard()
    if is_coreaudio:
        opts = dict(change_device_parameters=False, fail_if_conversion_required=True)
        in_map = [cfg.hardware.microphone.input_channel - 1, cfg.hardware.loopback.input_channel - 1]
        stream_kwargs = dict(
            channels=(2, iface.output_channels),
            extra_settings=(
                sd.CoreAudioSettings(channel_map=in_map, **opts),
                sd.CoreAudioSettings(**opts),
            ),
        )
    else:
        stream_kwargs = dict(channels=(iface.input_channels, iface.output_channels))

    with sd.Stream(
        device=(idx, idx),
        samplerate=fs,
        blocksize=blk,
        dtype="float32",
        callback=engine.process,
        dither_off=True,
        **stream_kwargs,
    ) as stream:
        stream_ref.append(stream)
        observed = dict(
            name=dev_info["name"],
            hostapi=ha_name,
            index=idx,
            sample_rate=stream.samplerate,
            blocksize=blk,
            input_map_1based=[cfg.hardware.microphone.input_channel, cfg.hardware.loopback.input_channel],
            loopback_output_1based=cfg.hardware.loopback.output_channel,
            loopback_mode=cfg.hardware.loopback.mode,
            latency_s=list(stream.latency),
        )
        try:
            yield engine, guard, observed
        except BaseException:
            try:
                stream.abort()
            except Exception:
                pass
            raise


class SimulationLoopbackEngine:
    """Offline drop-in replacement for `LoopbackEngine` with arbitrary loopback lag & acoustic plant."""

    def __init__(
        self,
        cfg: SpeakerConfig,
        *,
        loopback_lag_samples: float = 2137.25,
        acoustic_flight_samples: float = 210.0,
        plant_fn=None,
        channel_irs: dict[int, np.ndarray] | None = None,
        noise_rms: float = 1e-6,
        noise_std: float | None = None,
        seed: int = 42,
    ):
        self.cfg = cfg
        self.fs = cfg.sample_rate
        self.loopback_lag = float(loopback_lag_samples)
        self.flight = float(acoustic_flight_samples)
        self.plant_fn = plant_fn
        self.channel_irs = channel_irs
        self.noise_rms = float(noise_rms if noise_std is None else noise_std)
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def fractional_shift(x: np.ndarray, delay_samples: float) -> np.ndarray:
        n = len(x)
        nfft = 1 << int(np.ceil(np.log2(max(2 * n, 16))))
        f = np.fft.rfftfreq(nfft)
        shifted = np.fft.irfft(
            np.fft.rfft(x.astype(float), n=nfft) * np.exp(-2j * np.pi * f * delay_samples),
            n=nfft,
        )
        return shifted[:n]

    def take(
        self,
        wave: np.ndarray,
        speaker_outputs,
        *,
        ref_wave: np.ndarray | None = None,
        timeout_s: float = 25.0,
        compute_timing: bool = True,
    ) -> dict:
        outs = (speaker_outputs,) if isinstance(speaker_outputs, int) else tuple(speaker_outputs)
        if any(ch not in self.cfg.all_speaker_outputs for ch in outs):
            raise ValueError(f"Speaker outputs {outs} not in configured speaker outputs")
        if not np.isfinite(wave).all():
            raise ValueError("Speaker output waveform contains NaN/Inf")
        if outs and float(np.max(np.abs(wave))) > 0.99:
            raise ValueError("Speaker output waveform exceeds 0.99 FS ceiling")

        n_frames = wave.shape[-1]
        base_ref = wave if ref_wave is None else ref_wave
        peak = float(np.max(np.abs(base_ref)))
        lb_cfg = self.cfg.hardware.loopback
        lb_drive = (base_ref.astype(np.float32) * (lb_cfg.drive_gain / peak)).astype(np.float32)

        ref_buf = (
            self.fractional_shift(lb_drive, self.loopback_lag)
            + self.rng.normal(0.0, 1e-7, n_frames)
        ).astype(np.float32)

        total_acoustic_delay = self.loopback_lag + lb_cfg.converter_delay_samples + self.flight
        if not outs:
            acoustic = np.zeros(n_frames, dtype=float)
        elif self.plant_fn is not None:
            acoustic = self.plant_fn(wave, outs, total_acoustic_delay)
        elif self.channel_irs is not None:
            from scipy import signal as sp_sig
            origin_delay = self.loopback_lag + lb_cfg.converter_delay_samples
            acc = np.zeros(n_frames, dtype=float)
            waves_2d = wave[None, :] if wave.ndim == 1 else wave
            for ch_i, ch_1b in enumerate(outs):
                ir_ch = self.channel_irs.get(ch_1b)
                if ir_ch is None:
                    continue
                conv = sp_sig.fftconvolve(waves_2d[ch_i].astype(float), np.asarray(ir_ch, dtype=float), mode="full")[:n_frames]
                acc += self.fractional_shift(conv, origin_delay)
            acoustic = acc
        else:
            src = wave if wave.ndim == 1 else np.sum(wave, axis=0)
            acoustic = 0.05 * self.fractional_shift(src, total_acoustic_delay)
        mic_buf = (acoustic + self.rng.normal(0.0, self.noise_rms, n_frames)).astype(np.float32)

        timing = (
            measure_loopback_offset(
                ref_buf,
                lb_drive,
                converter_delay_samples=lb_cfg.converter_delay_samples,
                clip_limit=lb_cfg.clip_limit,
            )
            if compute_timing
            else None
        )
        return dict(
            mic=mic_buf,
            loopback=ref_buf,
            loopback_drive=lb_drive,
            timing=timing,
            adc_dac=[[0.0, 0.0, self.loopback_lag / self.fs]],
            outputs=list(outs),
            loopback_mode=lb_cfg.mode,
        )
