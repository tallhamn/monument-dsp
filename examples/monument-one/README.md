# Monument One — 4-Way Open-Baffle Dipole Reference Build

> **ACTIVE-SPEAKER SAFETY WARNING:** Monument One drives raw voice coils directly from eight high-power Hypex NC1200 channels without passive protection capacitors. Read [SAFETY.md](../../SAFETY.md) and verify your exact DAC output channel wiring, hardware reference level, and mute state before running any live measurement or playback command.

This example demonstrates a complete, real-world 4-way active open-baffle dipole/monopole hybrid loudspeaker configured cleanly via [`speaker.yaml`](speaker.yaml):

| Way | Driver | Enclosure | Height | Outputs (L / R) | Role |
|---|---|---|---|---|---|
| `W` | 2x SEAS L26RO4Y (parallel) | Folded W-frame dipole | 0.33 m | 1 / 2 | Sub-bass (`28–110 Hz`) |
| `10` | 1x SEAS W26FX002 | Open-baffle dipole | 1.27 m | 3 / 4 | Midwoofer (`110–540 Hz`) |
| `5` | 1x SEAS M15CH002 | Sealed box | 0.88 m | 5 / 6 | Midrange (`540–2050 Hz`) |
| `T` | 1x SEAS T29CF002 Crescendo | Sealed 29 mm dome | 1.02 m | 7 / 8 | Tweeter (`2050–20000 Hz`) |

## Reference Documents

- [`speaker.yaml`](speaker.yaml) — Full validated 4-way configuration (drivers, Thiele-Small specs, sweeps, Spinorama route, 7-seat room split, 4 loudness-matched CamillaDSP presets).
- [`ACOUSTICS-RESEARCH.md`](ACOUSTICS-RESEARCH.md) — Peer-reviewed acoustics literature and engineering calculations motivating mixed-phase crossovers, parallax projection, ground-plane splicing, distortion-gated optimization, and MIMO bass all-pass EQ.
- [`VERIFICATION-SUMMARY.md`](VERIFICATION-SUMMARY.md) — Sanitized physical measurement and verification metrics from the real outdoor Spinorama, indoor 7-seat room, and CamillaDSP 4.1.3 parity campaign.

## Quick Offline Exploration

```bash
# Validate the 4-way configuration
monument-dsp -c examples/monument-one/speaker.yaml validate

# Inspect the zero-rotation outdoor measurement route & generate SVG route card
monument-dsp -c examples/monument-one/speaker.yaml outdoor plan --route-svg build/m1-route.svg

# Run a full offline synthetic outdoor Spinorama + crossover optimization + HTML report
monument-dsp -c examples/monument-one/speaker.yaml outdoor simulate build/m1-sim --taps 8193
monument-dsp -c examples/monument-one/speaker.yaml outdoor report build/m1-sim/session build/m1-sim/design
```
