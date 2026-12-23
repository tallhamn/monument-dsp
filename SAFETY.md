# Active-Speaker Electrical & Acoustic Safety Guide

> [!CAUTION]
> **Direct-coupled active loudspeakers have no passive crossover between power amplifiers and drivers.**
> Low-frequency energy, DC transients, OS alert chimes, or accidental gain jumps routed directly to a dome tweeter or midrange can destroy the driver in milliseconds.

This document summarizes the hardware, software, and operational safeguards built into `monument-dsp` and the physical preflight steps you must follow before emitting live audio.

---

## 1. Physical & Routing Preflight Checklist

Before powering amplifiers or running any `--live` command:

1. **Isolate the OS Default Output:**
   - Set your computer's system default audio output to built-in speakers or a virtual device — **never** the multi-channel DAC wired to your power amplifiers.
   - `monument-dsp` enforces `hardware.interface.forbid_system_default_output: true` during live capture and refuses to open a stream if the speaker interface is the OS default output.
2. **Mute Outputs Before State Changes:**
   - Keep all amplifier channels off or DAC outputs muted whenever loading mixer/interface snapshots, plugging/unplugging cables, changing master attenuation, or starting/stopping CamillaDSP.
3. **Tweeter Hardware Protection During Bring-Up (Strongly Recommended):**
   - Place a high-quality non-polarized polypropylene film capacitor (`22–47 µF`, rated $\ge 100\text{ V}$) temporarily in series with each tweeter while confirming cable wiring, polarity, and initial crossover verification. Remove only after full end-to-end verification (or leave installed if sized well below the acoustic crossover and compensated in measurement).
4. **Verify Amplifier Gain Before Sweeping:**
   - Use `monument-dsp commission voltmeter` with an AC RMS multimeter across a low-frequency driver terminal (with all other channels muted) to confirm your amplifier voltage gain matches `hardware.amplifier.gain_db` in `speaker.yaml`.
5. **Confirm Silent Timing Loopback First:**
   - Run `monument-dsp commission loopback-check -c speaker.yaml --live` with all speaker DAC outputs muted/zeroed. Require `min_correlation >= 0.995` and `lag_span_samples <= 0.10`.
6. **Confirm Physical Channel Wiring One Way at a Time:**
   - Run `monument-dsp commission cable-check -c speaker.yaml --side right --way <id> --live` at heavy master attenuation (`-30 dB` or lower) with only that single channel unmuted, verifying by ear that the expected driver emits the quiet band-limited chirp.

---

## 2. Built-In Software Guardrails

`monument-dsp` enforces multiple independent layers of defense in software:

- **Offline by Default:** Importing any module or running analysis/design/commissioning dry-runs never opens an audio device.
- **`playback_authorized: false` Everywhere:** All generated protection stages, crossover bundles, room solutions, live CamillaDSP manifests, and standalone release bundles explicitly set `playback_authorized: false`.
- **Silent-Start Switcher:** `monument-dsp listen` and the standalone zero-venv `listen` script always start **SILENT** (`[0]`) and kill the `camilladsp` child process cleanly on `[0]`, `[q]`, `SIGINT`, or `SIGTERM`.
- **Electromechanical Sweep Protection (`physics.py`):** Every generated sweep and multitone stimulus computes exact linear free-air cone displacement via $X(s)/V(s) = Bl / [(R_e + sL_e)(M_{ms}s^2 + R_{ms}s + 1/C_{ms}) + (Bl)^2 s]$ and refuses to synthesize any signal exceeding digital headroom (`-1 dBFS`), $V_{\text{peak}}$ cap, `max_xmax_fraction`, or `25%` long-term RMS thermal rating.
- **Cryptographic & Spectral FIR Verification (`crossover.py`, `camilla.py`):** Before convolving test sweeps or exporting live CamillaDSP configs, every exported FIR WAV is SHA-256 authenticated against `design.json` **and** independently inspected in the frequency domain (`validate_crossover_bank_filters`) to confirm each way has a live passband and strong stopband attenuation — rejecting swapped woofer/tweeter filters even if filenames were modified.
- **End-to-End Sine & Bounded-$L_1$ Headroom Audit (`optimize.py`, `camilla.py`):** Every exported crossover and preset is audited for both worst-case steady `0 dBFS` sine excitation and worst-case bounded time-domain input ($|u[n]| \le 1.0$) via the $L_1$ norm of the cascaded `[FIR * X/V]` impulse response, plus $4\times$ oversampled intersample true-peak checks (`auto_headroom` guarantees $\le -0.5\text{ dBFS}$).
- **Real-Time ADC Clip Guard (`capture.py`):** The audio callback aborts immediately if microphone input reaches `adc_clip_limit` (default `0.50` / `-6 dBFS`) or non-finite values occur.
- **Atomic Staging Commits:** Live CamillaDSP bundle exports stage and verify all files in a temporary sibling directory before replacing the target folder, ensuring a failed export never corrupts a working deployment.

---

## 3. Limitations of Linear Modeling

Software safety limits rely on published Thiele–Small parameters and user-entered DAC/amplifier gains:
- Linear T/S modeling ignores enclosure air-spring compliance (conservative for sealed boxes, realistic for dipoles/free-air) and voice-coil heating / $Bl(x)$ compression at extreme levels.
- Always treat `speaker.yaml` gain values as estimates until verified with a voltmeter, and never drive continuous `0 dBFS` sub-bass sine tones near maximum DAC volume.
