# `monument-dsp` Architecture

`monument-dsp` separates loudspeaker calibration into **three independently traceable DSP layers** driven by a single validated `speaker.yaml`:

1. **Driver Pre-Linearization & Resonance Damping** (`crossover.py`)
2. **N-Way Spinorama Crossovers & Geometric Time Alignment** (`spinorama.py`, `crossover.py`, `optimize.py`)
3. **Multi-Seat Room Correction & Loudness-Matched Voicing** (`room_mimo.py`, `indoor.py`, `voicing.py`, `presets.py`)

---

## 1. Measurement & Loopback Timing Engine

- **Zero fixed-latency assumptions:** OS audio stacks exhibit variable round-trip buffer latency across sample rates, block sizes, and driver updates. `capture.py` records `[Microphone, Loopback]` simultaneously on the same sample clock.
- **Sub-sample lag lock:** `sweeps.py:measure_loopback_offset()` performs zero-padded linear cross-correlation with 3-point parabolic interpolation, polarity validation, and exact phase-shifted correlation verification (`>= 0.99`).
  - Analog cable loopback (`converter_delay_samples: 0.0`) captures exact DAC+ADC+buffer delay directly.
  - Internal mixer digital loopback adds the known nominal DAC+ADC converter group delay (`converter_delay_samples`).
- **Pre-emphasized wide sweeps & zero-padded deconvolution:** One custom pre-emphasized log sweep per way maximizes low-frequency SNR while keeping Farina negative-time harmonic impulses strictly separated in a zero-padded ($\ge 2N$) linear FFT deconvolution.
- **3-zone causal FDW & gated bass QC:** Separates sub-bass (wide gate down to 20 Hz), mid-bass (house/wall reflection-gated), and mid/HF (tight ground-bounce gate) in a single smooth frequency-dependent window, preventing ungated ambient rumble from corrupting SNR estimates.

---

## 2. Ground-Plane Splicing, Parallax & CTA-2034 Spinorama

- **Ground-plane LF splicing (`spinorama.py`):**
  - Flush ground-plane measurements merge direct and reflected floor rays into a coherent `+6 dB` half-space response down to 20 Hz.
  - When two distinct-height drivers are captured on both ground-plane (`R-GP`) and elevated on-axis (`R-H000`) stops, `calibrate_ground_plane_physics()` solves the exact concrete slab reflection factor ($\alpha_{\text{slab}}$) and radial placement offset ($\Delta r_{\text{gp}}$) from reflection-free tight-gated bands, removing lawn ground-bounce bias automatically.
  - On 2-way or single-GP setups, `splice_ground_plane()` performs strict empirical complex gain + sub-microsecond delay alignment across the shared overlap band.
- **Geometric parallax projection (`project_parallax()`):** Removes near-distance slant-path arrival and spreading differences between vertically spaced drivers (e.g., `1.75 m` outdoor arc projected to `3.5 m` listening seat) before fitting inter-driver crossover delays.
- **ANSI/CTA-2034-A Spinorama & Olive Preference Score:** Computes On-Axis (`ON`), Listening Window (`LW`), Early Reflections (`ER` + 5 boundary components), solid-angle-weighted Sound Power (`SP`), Directivity Indices (`ERDI`, `SPDI`), Predicted In-Room (`PIR`), and the Sean Olive (AES 2004) Preference Score directly inside the crossover objective.

---

## 3. Exact N-Way All-Pass-Matched Mixed-Phase Crossover Tree

For any speaker with $N \ge 1$ ordered ways and $N - 1$ transitions $(f_{c,k}, \text{order}_k, \text{mode}_k)$:

- Each **minimum-phase** transition uses bilinear-mapped discrete-time 4th-order Linkwitz–Riley splits $(L_k, H_k)$ where $A_k = L_k + H_k$ is an exact 2nd-order all-pass ($|A_k(f)| \equiv 1$, zero pre-ringing before transient onset).
- Each **linear-phase** transition uses zero-phase amplitude-complementary Linkwitz–Riley weighting $(W_k, 1 - W_k)$ with order $4, 6,$ or $8$ ($A_k = 1$, symmetric vertical lobing, inaudible $< 2\text{ ms}$ HF pre-ringing).
- Lower branches are cascaded with upper $A_k$ all-pass sections so all $N$ ways sum to $\prod_k A_k(f)$ — **exact unity magnitude (`0.00 dB` ripple) and $0^\circ$ inter-driver relative phase across every crossover**, for any $N$ and any mix of minimum-phase bass splits and linear-phase mid/HF splits.
- Optional minimum-phase subsonic protection HPF is applied globally to all $N$ ways so the lowest crossover maintains exact $0^\circ$ relative phase.
- Top-down alignment (`way[N-1] <- ... <- way[0]`) minimizes branch-weighted acoustic cancellation across $[0.50 f_c, 2.20 f_c]$ with excess-delay wrap and polarity-flip penalties.

---

## 4. Multi-Seat Room EQ, FDW Voicing & Loudness Matching

- **MIMO bass phase + cuts (`room_mimo.py`):** Optimizes unity-magnitude 2nd-order bass all-pass sections (`35–130 Hz`) plus coupled cut-only peaking filters (`25–250 Hz`) across 7 L/R correlation scenarios (`left`, `right`, `independent`, `half_correlated`, `coherent`, `earlier`, `later`) while keeping differential stereo phase $\le 15^\circ$ above `300 Hz` and validating on independent holdout seats.
- **Consensus boundary cuts (`indoor.py`):** Uses fractional-octave power smoothing to detect multi-seat shared near-wall peaks (`250–600 Hz`, e.g., Allison dipole mirror humps) without chasing single-seat comb nulls, protecting the primary listening seat and stereo imaging.
- **FDW room & excess-phase voicing (`voicing.py`, `presets.py`):**
  - `fdw_reference` mode blends primary-seat bass, Acourate-style FDW magnitude EQ, bounded smooth FDW excess-phase correction (`65–4500 Hz`), automatic sub-sample stereo arrival alignment, and direct-sound (`0–3.5 ms`) L/R energy balance.
  - `multi_seat` mode builds a `0 ms` L/R delay spatial power-averaged preset for balanced full-room listening.
  - Optional minimum-phase `voicing_eq` sections create companion tonal variants (e.g., vocal presence lift) strictly loudness-matched to the anchor preset via **IEC 61672 in-room A-weighted pink-noise loudness** (`±0.05 dB`).

---

## 5. Verified CamillaDSP Deployment & Zero-Venv Release

- `camilla.py` generates both `live-playback.yml` (targeting any configured CamillaDSP backend and arbitrary channel map) and a bit-exact `file-verify.yml` mirror verified to `< 2e-6 FS` against an independent SciPy reference.
- `switcher.py` provides a silent-start 1-key live A/B terminal launcher.
- `bundler.py` packages a self-contained zero-venv release folder containing `bin/camilladsp`, SHA-256-verified deduplicated FIR WAVs, multi-source YAMLs, `release-manifest.json`, and a pure-stdlib Python 3.9+ `listen` script that can be symlinked anywhere on `PATH`.
