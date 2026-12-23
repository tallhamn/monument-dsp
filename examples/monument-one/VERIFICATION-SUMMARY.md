# Monument One — Real-World Verification Summary

This document summarizes sanitized verification results measured on a physical 4-way active open-baffle dipole reference build (SEAS L26RO4Y / W26FX002 / M15CH002 / T29CF002, Hypex NC1200, RME Fireface UFX, Earthworks M30, CamillaDSP 4.1.3) using this pipeline's methodology.

## 1. Outdoor Spinorama & Crossover Optimization

- **Outdoor Campaign:** 33/33 stops complete, 704 WAV recordings, 100% SHA-256 verified.
- **Ground-Plane Physics Calibration:** Hard-slab effective gain `0.501` (`-6.003 dB`), effective path delta `-1.14 cm`, splice coherence `0.9918` (`5"`) and `0.9991` (`10"`).
- **Foam Windscreen Calibration (stationary 1 m ON vs OFF):**
  - Tripod stationarity shift: `0.34 mm` (`0.048 samples`)
  - Within-stage repeat spread: `0.013 dB` RMS
  - Measured transfer correction: `+0.40 dB @ 4 kHz`, `+0.58 dB @ 8 kHz`, `+0.75 dB @ 12 kHz`, `-0.33 dB @ 20 kHz`
- **Measured Distortion-Gated Lower Crossover Floors:**
  - `10"` midwoofer: `55.4 Hz`
  - `5"` midrange: `189.3 Hz`
  - `T` tweeter: `1408.4 Hz`
- **Detected W-Frame Cavity Resonance Notch:** `218.1 Hz`, `Q = 4.11`, `-13.06 dB`
- **Optimized 4-Way Crossover (`110.0 / 543.2 / 2050.0 Hz`, `LR4 / LR6 / LR4`, `28 Hz BW2` subsonic, `65,537` taps):**
  - **Olive Preference Score:** `5.85` (`LFX = 27.5 Hz`, `NBD_ON = 0.30 dB`, `NBD_PIR = 0.29 dB`)
  - **Listening Window RMS:** `0.62 dB` | **On-Axis RMS:** `0.77 dB`
  - **Directivity Smoothness:** `ERDI smooth RMS = 0.52 dB`, `SPDI smooth RMS = 1.02 dB`, crossover cancellation RMS = `0.13 dB`
  - **98 dB @ 1 m Playback Excursion:** worst way `W = 24.2% Xmax` (`10": 11.5%`, `5": 3.5%`, `T: 12.3%`)

## 2. Indoor Assembled Verification (`verify-center`)

Direct comparison of predicted in-room sum (per-way center sweeps convolved with exported FIRs) vs physically measured simultaneous 4-way sweep at the primary listening seat:

| Metric | Left Cabinet | Right Cabinet | Pass Threshold |
|---|---:|---:|---:|
| Broadband RMS error (`35–8000 Hz`) | `0.84 dB` | `0.41 dB` | `<= 1.50 dB` |
| Phase RMS error (`60–8000 Hz`) | `21.95°` | `4.21°` | `<= 25.0°` |
| Arrival timing error | `+0.008 ms` | `+0.001 ms` | `<= ±0.15 ms` |
| Complex polarity correlation | `0.9802` | `0.9993` | `>= 0.70` |
| Inter-channel L/R timing skew | `-0.007 ms` | — | `<= ±0.15 ms` |

## 3. Loudness-Matched Live Presets & CamillaDSP 4.1.3 Render Parity

Four production presets (`reference`, `full-room`, `vocal-ref`, `vocal-room`) were built from the outdoor + 7-seat indoor captures, loudness-matched via primary-seat in-room IEC 61672 A-weighted pink-noise RMS, and verified bit-for-bit against SciPy using CamillaDSP 4.1.3 file rendering:

| Preset | A-Pink Δ vs Reference | Primary Seat `IACC (3.5 ms)` | Direct R−L Balance | L1 Bounded Xmax (`-10 dBV`, `+6 dB` trim) | CamillaDSP 4.1.3 Max Abs Error |
|---|---:|---:|---:|---:|---:|
| `reference` | `0.000 dB` | `81.5%` | `0.00 dB` | `<= 80% Xmax` | `4.4e-16 FS` |
| `full-room` | `+0.051 dB` | `51.6%` (0 ms delay) | `-0.09 dB` | `<= 80% Xmax` | `2.8e-17 FS` |
| `vocal-ref` | `+0.003 dB` | `82.6%` | `0.00 dB` | `<= 80% Xmax` | `1.8e-15 FS` |
| `vocal-room` | `+0.003 dB` | `53.2%` (0 ms delay) | `-0.10 dB` | `<= 80% Xmax` | `8.9e-16 FS` |
