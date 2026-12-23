# 2-Way Active Monitor Starter Template

> **ACTIVE-SPEAKER SAFETY WARNING:** Active 2-way speakers connect an amplifier channel directly to the tweeter without a passive capacitor. Read [SAFETY.md](../../SAFETY.md) before connecting power amplifiers or running live measurements.

This minimal template demonstrates how to configure a classic 2-way active bookshelf monitor (6.5" sealed midwoofer + 1" waveguide tweeter) on a generic USB DAC + Linux ALSA / CamillaDSP setup using `monument-dsp`.

## Try It Offline Right Now

```bash
# 1. Validate the 2-way configuration
monument-dsp -c examples/2way-starter/speaker.yaml validate

# 2. Preview the outdoor polar measurement route and generate an SVG route card
monument-dsp -c examples/2way-starter/speaker.yaml outdoor plan --route-svg build/2way-route.svg

# 3. Run a full synthetic outdoor Spinorama capture, crossover optimization & HTML report
monument-dsp -c examples/2way-starter/speaker.yaml outdoor simulate build/2way-sim
monument-dsp -c examples/2way-starter/speaker.yaml outdoor report build/2way-sim/session build/2way-sim/design
```

## Adapting to Your Hardware

1. Copy `speaker.yaml` into your own project directory.
2. Set `hardware.interface.name`, `input_channels`, `output_channels`, and `reference_levels` to match your DAC/interface.
3. Enter your drivers' Thiele-Small specs (`re_ohm`, `bl_na`, `mms_g`, `cms_mm_n`, `rms_ns_m`, `xmax_one_way_mm`, `power_long_w`), mounting heights (`height_m`), and DAC output channels (`outputs.left`, `outputs.right`).
4. Set `camilladsp.playback.backend` (`CoreAudio`, `Alsa`, `Wasapi`, `Pulse`, `PipeWire`, or `Jack`) and device string.
5. Run `monument-dsp -c speaker.yaml commission loopback-check`, `voltmeter`, and `cable-check` before live sweeps.
