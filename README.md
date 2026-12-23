# MOM Studios — Speaker Spinorama, Filter Generation & Room EQ Pipeline (`monument-dsp`)

An MIT-licensed, config-driven Python DSP pipeline for measuring, designing, verifying, and deploying **N-way active loudspeakers** with **CamillaDSP**.

Everything about your speaker, drivers, amplifier gains, DAC channel mapping, loopback timing reference, measurement geometry, listening room seats, and CamillaDSP audio backend is defined in a single validated `speaker.yaml` — supporting 2-way monitors, 3-way towers, 4-way open-baffle dipoles, W-frame subwoofers, horns, and arbitrary multi-channel interfaces on macOS, Linux, and Windows.

---

> [!CAUTION]
> **ACTIVE-SPEAKER ELECTRICAL & ACOUSTIC SAFETY DISCLAIMER**
>
> Active multi-way loudspeakers driven directly from a multi-channel DAC/interface to power amplifiers have **NO passive crossover protection** between amplifiers and individual transducers. A misrouted channel, unfiltered OS alert sound, DC thump, wrong sample rate, or excessive master volume can **instantly and permanently destroy tweeters, midranges, and woofers**, and produce hazardous sound pressure levels capable of causing permanent hearing damage.
>
> **Mandatory Safety Rules (Read [SAFETY.md](SAFETY.md) before live audio):**
> 1. **Never** set your multi-channel speaker DAC/interface as the operating system default output device.
> 2. **Mute all amplifier channels** whenever changing audio routing, loading DSP configs, or moving cables.
> 3. **Consider physical series film protection capacitors** (`22–47 µF` non-polarized polypropylene) on tweeters during bench bring-up and outdoor measurement.
> 4. **Verify silent loopback first** (`monument-dsp commission loopback-check`) with all speaker channels muted and zeroed.
> 5. **Start at low master attenuation** (`-30 dB` or lower) and confirm quiet channel routing (`cable-check`) before sweeping or playing music.
> 6. All exported filter manifests default strictly to `playback_authorized: false`, and the 1-key live switcher always starts **SILENT** (`[0]`).
> 7. This software is provided **"AS IS"** under the [MIT License](LICENSE) without warranty of any kind. You are solely responsible for verifying physical wiring, voltage limits, and acoustic output before powering amplifiers.

---

## Core Capabilities

| Stage | Modules | Capabilities |
| :--- | :--- | :--- |
| **Config & Physics Safety** | `config.py`, `physics.py`, `calibration.py` | Validated N-way `speaker.yaml` schema, linear electromechanical Thiele–Small cone excursion & thermal model (`single`/`parallel`/`series` wiring), pre-emphasized sweep synthesis with hard voltage/$X_{\max}$/thermal guards, flat-edge-hold mic & windscreen calibration. |
| **Measurement & Loopback QC** | `sweeps.py`, `capture.py`, `commission.py`, `distortion.py` | Real-time-safe `[Mic, Loopback]` capture engine + offline `SimulationLoopbackEngine`, sub-sample loopback timing & polarity lock, zero-padded linear deconvolution, 3-zone causal FDW & gated bass SNR QC, hardware commissioning CLIs, calibrated Farina H2–H5 THD, and IEC 60268-21 prime-bin multitone IMD. |
| **Spinorama & Crossover Design** | `spinorama.py`, `crossover.py`, `optimize.py`, `outdoor.py` | Calibrated 3D ground-plane physics & complex overlap splicing, listening-distance parallax projection, ANSI/CTA-2034-A Spinorama + Sean Olive Preference Score, exact N-way all-pass-matched mixed/linear/minimum-phase LR4/LR6/LR8 FIR tree, automatic cavity-resonance notch & skirt pre-linearization, distortion/excursion-gated optimization, physical band-routing safety guard, and end-to-end sine + bounded $L_1$ headroom audit. |
| **Room EQ, Voicing & Matching** | `room_mimo.py`, `indoor.py`, `voicing.py`, `presets.py` | Resumable N-seat indoor capture & assembled-sum verification, 3-way train/val/test MIMO bass 2nd-order all-pass + cuts optimizer (`<= 15°` HF stereo imaging guard), multi-seat consensus boundary cuts, Acourate-style FDW room magnitude & bounded excess-phase EQ, automatic sub-sample stereo alignment & direct L/R balance, and IEC 61672 in-room A-weighted pink-noise loudness matching (`±0.05 dB`). |
| **Deployment, Switcher & Reports** | `camilla.py`, `switcher.py`, `bundler.py`, `report.py` | Backend-agnostic CamillaDSP export (`CoreAudio`, `Alsa`, `Wasapi`, `Pulse`, `PipeWire`, `Jack`) with cascaded $L_1$/$4\times$ headroom trim and `< 2e-6 FS` bit-exact file-render parity verification, silent-start 1-key live A/B switcher, zero-venv standalone release packager (pure-stdlib Python 3.9+ `listen` script), and zero-dependency SVG/HTML Spinorama, directivity sonogram & route-card reports. |

---

## Quickstart

### 1. Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"        # offline DSP, optimization, export & tests
pip install -e ".[live,dev]"   # also install sounddevice for live audio capture
```

*(Install [CamillaDSP](https://github.com/HEnquist/camilladsp) separately and place `camilladsp` on `PATH` or point `camilladsp.binary` in `speaker.yaml` to it for live playback and bit-exact file-render verification.)*

### 2. Validate & Simulate an Example Config

Try either the minimal 2-way starter or the real-world 4-way open-baffle dipole reference build:

```bash
# Minimal 2-way active speaker template
monument-dsp validate -c examples/2way-starter/speaker.yaml
monument-dsp outdoor plan -c examples/2way-starter/speaker.yaml
monument-dsp outdoor simulate -c examples/2way-starter/speaker.yaml build/sim-2way

# Real-world 4-way open-baffle dipole reference (Monument One)
monument-dsp validate -c examples/monument-one/speaker.yaml
monument-dsp outdoor plan -c examples/monument-one/speaker.yaml
monument-dsp outdoor simulate -c examples/monument-one/speaker.yaml build/sim-4way
```

### 3. End-to-End Hardware Pipeline

```bash
# 0. Hardware commissioning (amps muted first for silent loopback check)
monument-dsp commission loopback-check -c speaker.yaml --live
monument-dsp commission voltmeter -c speaker.yaml --way WF --measured-vrms 0.25
monument-dsp commission cable-check -c speaker.yaml --side right --way WF --live

# 1. Outdoor quasi-anechoic Spinorama & distortion capture
monument-dsp outdoor live -c speaker.yaml build/outdoor-01
monument-dsp outdoor verify -c speaker.yaml build/outdoor-01

# 2. Design mixed/linear/min-phase crossovers, generate SVG/HTML report, verify live sum
monument-dsp outdoor design -c speaker.yaml build/outdoor-01 build/crossover
monument-dsp outdoor report -c speaker.yaml build/outdoor-01 build/crossover
monument-dsp outdoor live -c speaker.yaml build/outdoor-01 --only R-SUM --banks build/crossover

# 3. Indoor verification & multi-seat room capture
monument-dsp indoor center-ways -c speaker.yaml build/indoor-01/center-ways
monument-dsp indoor live -c speaker.yaml build/indoor-01/session --banks build/crossover
monument-dsp indoor verify-center -c speaker.yaml build/indoor-01/center-ways build/indoor-01/session
monument-dsp indoor room-eq -c speaker.yaml build/indoor-01/session build/room-eq

# 4. Build loudness-matched presets, export CamillaDSP bundles, and package standalone release
monument-dsp presets build -c speaker.yaml \
  --outdoor build/outdoor-01 --indoor build/indoor-01 --crossover build/crossover --out build/presets
monument-dsp presets release -c speaker.yaml \
  --build-root build/presets --out build/listening-release --install-symlink ~/.local/bin/listen

# 5. Launch 1-key A/B switcher (starts SILENT)
monument-dsp listen -c speaker.yaml --build-root build/presets
```

---

## Reference Examples

- **[`examples/2way-starter/`](examples/2way-starter/README.md)** — Minimal, heavily commented 2-way active speaker `speaker.yaml` template for adapting any DIY 2-way monitor or bookshelf speaker in minutes.
- **[`examples/monument-one/`](examples/monument-one/README.md)** — Complete 4-way open-baffle dipole reference build (SEAS `L26RO4Y` / `W26FX002` / `M15CH002` / `T29CF002`, Hypex `NC1200`, RME Fireface UFX, Earthworks `M30`, CamillaDSP), paired with [ACOUSTICS-RESEARCH.md](examples/monument-one/ACOUSTICS-RESEARCH.md) and [VERIFICATION-SUMMARY.md](examples/monument-one/VERIFICATION-SUMMARY.md).

## Documentation

- [SAFETY.md](SAFETY.md) — Electrical, acoustic, and operational preflight procedures
- [docs/architecture.md](docs/architecture.md) — Signal-processing architecture and mathematical foundations
- [docs/speaker-yaml-reference.md](docs/speaker-yaml-reference.md) — Full `speaker.yaml` configuration schema

## License

Released under the [MIT License](LICENSE).
