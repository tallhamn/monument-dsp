# Acoustics Literature & Engineering Rationale

This document summarizes the peer-reviewed acoustics literature and quantitative engineering principles behind the `monument-dsp` measurement, crossover optimization, and room-DSP pipeline, illustrated with the 4-way open-baffle dipole/monopole hybrid reference build (`Monument One`).

## 1. ANSI/CTA-2034 (Spinorama) & Directivity Continuity

- **Key Literature:**
  - Floyd E. Toole, *Sound Reproduction: The Acoustics and Psychoacoustics of Loudspeakers and Rooms* (3rd ed., Focal Press).
  - Sean E. Olive (2004, AES 117th Conv., Paper 6113), *A Multiple Regression Model for Predicting Loudspeaker Preference Using Objective Measurements*.
  - Earl R. Geddes, *Audio Transducers* — directivity continuity and higher-order mode control.
  - ANSI/CTA-2034-A, *Standard Method of Measurement for In-Home Loudspeakers*.
- **Engineering Principle:**
  - Listener preference correlates strongly with (1) flat, smooth On-Axis (`ON`) and Listening Window (`LW`), (2) smooth Early Reflections (`ER`) and Sound Power (`SP`), and (3) monotonic Directivity Index (`ERDI`, `SPDI`) without abrupt steps across crossover transitions.
  - On a hybrid dipole-to-monopole loudspeaker, an open-baffle 10" dipole (`DI ≈ 4.8 dB`) transitions into a compact sealed 5" midrange (`DI ≈ 0–2 dB` at 350 Hz rising to `6–7 dB` near 2.1 kHz), which then transitions to a 29 mm dome (`DI ≈ 2–3 dB`). Crossing purely on-axis ignores directivity flares; optimizing full CTA-2034 Spinorama metrics directly finds crossover points and slopes that smooth both `ERDI` and `SPDI`.

## 2. Psychoacoustic Group Delay, Temporal Masking & Mixed-Phase Crossovers

- **Key Literature:**
  - Jens Blauert & Peter Laws (1978, *J. Acoust. Soc. Am.* 63(5), 1478–1483), *Group Delay Distortions in Electroacoustical Systems*.
  - Hugo Fastl & Eberhard Zwicker, *Psychoacoustics: Facts and Models* (asymmetric temporal masking).
  - Juho Liski, Aki Mäkivirta & Vesa Välimäki (2018, *J. Audio Eng. Soc.* 66(7/8)), *Modeling and Delay-Equalizing Loudspeaker Responses*.
  - Peter G. Craven (2004, AES), *Controlled Pre-Echo and Mixed-Phase Equalization*.
- **Quantitative Thresholds:**
  - Group-delay audibility thresholds on critical transient stimuli: `~3.2 ms` at `500 Hz`, `~2.0 ms` at `1 kHz`, `~1.0 ms` at `2 kHz` (peak sensitivity), `~1.5 ms` at `4 kHz`, rising rapidly above `8–15+ ms` below `300 Hz` where room modal decay dominates.
  - Temporal masking is strongly asymmetric: post-masking lasts `50–200 ms`, whereas pre-masking lasts only `~5–20 ms`.
  - Full-band linear-phase FIR crossovers below `150 Hz` place pre-ringing energy `10–30+ ms` *ahead* of bass transients (outside pre-masking) and incur `340–680 ms` latency.
- **Implementation (`crossover.py`):**
  - Generalized N-way all-pass-matched cascade supporting `mixed`, `linear`, and `minimum` phase modes per transition.
  - In `mixed` mode, sub/woofer transitions use bilinear discrete-time minimum-phase LR4 (`|L + H| = 1`, exact `0°` relative phase, effectively zero pre-ringing), while upper transitions use linear-phase LR4/LR6/LR8 (`0°` phase alignment, symmetric vertical lobing, `< 2 ms` HF pre-ringing inside pre-masking).

## 3. Nonlinear Distortion, Multitone IMD & Excursion-Bounded Crossovers

- **Key Literature:**
  - Wolfgang Klippel (2006, *J. Audio Eng. Soc.* 54(10), 907–939), *Tutorial: Loudspeaker Nonlinearities — Causes, Parameters, Symptoms*.
  - Angelo Farina (2000, AES 108th Conv.; 2007, AES 122nd Conv.), *Simultaneous Measurement of Impulse Response and Distortion with a Swept-Sine Technique*.
  - IEC 60268-21, *Sound System Equipment — Part 21: Output Based Acoustical Measurements* (sparse prime-bin multitone distortion).
- **Engineering Principle:**
  - On open-baffle dipoles, acoustic dipole cancellation rises `+6 dB/oct` downward, forcing cone excursion to climb `+18 dB/oct` below baffle cutoff. Crossing too low induces large excursion intermodulation (IMD) and Doppler distortion across the upper passband.
  - Conversely, high-slope DSP crossovers (`LR4–LR8`, 24–48 dB/oct) allow sturdy low-`Fs` dome tweeters to cross lower than passive 2nd-order recommendations *when verified* by stepped-SPL Farina THD (`H2–H5`), sparse prime-bin multitone IMD, and Thiele-Small cone excursion bounds (`distortion.py`, `physics.py`, `optimize.py`).

## 4. Vertical Lobing & Acoustic-Center Parallax

- **Key Literature:**
  - Ulrich Horbach & D. B. Keele Jr. (2007, AES 32nd Int. Conf.), *Application of Linear-Phase Digital Crossover Filters to Loudspeaker Systems with Constant Beamwidth*.
  - Stanley P. Lipshitz & John Vanderkooy (1983, *J. Audio Eng. Soc.* 31(1/2)), *A Family of Linear-Phase Crossover Networks of High Slope Derived by Time Delay*.
- **Parallax Calculation:**
  - On a tall multi-way baffle (`z_W = 0.33 m`, `z_5 = 0.88 m`, `z_T = 1.02 m`, `z_10 = 1.27 m`), slant-range differences between drivers change significantly between measurement radius (`1.0–1.75 m`) and listening distance (`3.3–3.5 m`).
  - Measuring at `1.0 m` vs listening at `3.5 m` introduces a `14.75 cm` (`430 µs`) `W`-to-`T` arrival shift and `12.56 cm` (`366 µs`, `15.8°` at `120 Hz`) `W`-to-`10"` shift. Even at `1.75 m` measurement radius, a `~225 µs` `W`-to-`T` shift remains if uncompensated.
  - `spinorama.py:project_parallax()` geometrically projects measured complex driver responses to the target listening distance and ear height before fitting inter-driver alignment delays and scoring vertical lobing.

## 5. Pre-Emphasized Sweeps, Linear Deconvolution & Ground-Plane Splicing

- **Key Literature:**
  - Swen Müller & Paulo Massarani (2001, *J. Audio Eng. Soc.* 49(6), 443–471), *Transfer-Function Measurement with Sweeps*.
  - D. B. Keele Jr. (1974, *J. Audio Eng. Soc.* 22(3), 154–162), *Low-Frequency Loudspeaker Assessment by Nearfield Sound-Pressure Measurement*.
- **Engineering Principle:**
  - Driver-specific pre-emphasized sweeps (e.g., `+6 dB/oct` low-frequency lift on bass dipoles, high-passed sweeps on tweeters) maximize SNR without exceeding voltage, cone excursion, or thermal caps (`physics.py`).
  - Zero-padded linear FFT deconvolution (`nfft >= 2*N`) prevents Farina harmonic impulses from wrapping into quiet pre-roll noise windows (`sweeps.py`).
  - Ground-plane measurements on a hard outdoor surface eliminate the first floor-bounce comb null down to `20 Hz`, allowing complex gain-and-delay splicing into elevated polar captures (`spinorama.py:splice_ground_plane()`).

## 6. Near-Wall Boundary Interference (SBIR) & MIMO Multi-Seat Bass Optimization

- **Key Literature:**
  - Roy F. Allison (1974, *J. Audio Eng. Soc.* 22(5), 314–319), *The Influence of Room Boundaries on Loudspeaker Power Output*.
  - Siegfried Linkwitz (2007, AES 123rd Conv.), *Room Reflections Misunderstood?*.
  - Todd Welti & Allan Devantier (2006, *J. Audio Eng. Soc.* 54(1/2)), *Low-Frequency Optimization Using Multiple Subwoofers*.
  - Lars-Johan Brännmark, Mikael Sternad & Anders Ahlén (IEEE TASLP / AES) — multi-point MIMO room equalization.
- **Engineering Principle:**
  - Near-wall placement (`15–30 cm` rear boundary) creates constructive half-wavelength reinforcement for open-baffle dipoles (`~500–600 Hz`) and asymmetric modal L+R phase cancellations below `200 Hz`.
  - Unity-magnitude 2nd-order bass all-pass filters (`35–130 Hz`) recover coherent L+R phase cancellation dips without boost or headroom loss while returning cleanly to `0° mod 360°` stereo phase coherence above `300 Hz` (`room_mimo.py`), followed by cut-only boundary peaking EQ gated on an independent validation/test seat split (`indoor.py`).
  - Frequency-Dependent Windowing (FDW) plus bounded excess-phase linearization and IEC 61672 A-weighted pink-noise loudness matching (`voicing.py`, `presets.py`) provide seamless single-key switching between a time-aligned primary-seat Reference preset and a zero-delay Multi-Seat preset.
