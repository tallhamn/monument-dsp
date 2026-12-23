# `speaker.yaml` Configuration Reference

Every command in `monument-dsp` reads a single validated YAML configuration file (`speaker.yaml`). Relative file paths inside `speaker.yaml` (such as `cal_file` or `windscreen_cal_file`) are resolved relative to the directory containing `speaker.yaml`.

Run `monument-dsp validate -c speaker.yaml` at any time to verify schema compliance, channel uniqueness, loopback isolation, and simulated sweep voltage/excursion headroom.

---

## Top-Level Sections

| Key | Required | Purpose |
| :--- | :---: | :--- |
| `schema_version` | Yes | Must be `1`. |
| `project` | Yes | Human `name` and filesystem-safe `slug`. |
| `hardware` | Yes | Sample rate, audio interface, DAC reference levels, amplifier gain, mic, and loopback. |
| `ways` | Yes | Ordered list (`N >= 1`) from lowest-frequency way to highest-frequency way. |
| `crossover` | Yes | Phase mode, FIR taps, subsonic HPF, excursion target, and `N - 1` transitions. |
| `measurement` | Yes | Listening geometry and outdoor campaign stops/radii/angles. |
| `room` | Yes | Listening seats (`primary`/`train`/`validation`/`test`), MIMO bass, and boundary EQ limits. |
| `camilladsp` | Yes | CamillaDSP binary, playback backend, named capture sources, and voicing presets. |

---

## Section Details

### `hardware`
- `sample_rate` (`int`): System sample rate in Hz (e.g. `48000`, `96000`).
- `interface`:
  - `name` (`str`): PortAudio device name (exact match preferred; case-insensitive substring fallback).
  - `hostapi` (`str | null`): Optional PortAudio Host API filter (`"Core Audio"`, `"ALSA"`, `"WASAPI"`, `"ASIO"`, `"JACK"`).
  - `input_channels`, `output_channels` (`int`): Interface channel counts (`>= 2`).
  - `blocksize` (`int`, default `512`): Real-time duplex callback block size.
  - `forbid_system_default_output` (`bool`, default `true`): Refuses live capture if the interface is the OS default output.
  - `reference_levels` (`dict[str, object]`): Named analog DAC output reference levels for end-to-end headroom audits. Each entry specifies either `full_scale_dbu` (`float`) or `full_scale_vrms` (`float`), plus optional `max_trim_db` (default `0.0`, e.g. `+6.0` on interfaces whose master fader goes to `+6 dB`).
- `amplifier`:
  - `model` (`str`), `gain_db` (`float`, `0..50`): Default voltage gain in dB. Any individual way may override `amp_gain_db`.
- `microphone`:
  - `model` (`str`), `input_channel` (`int`, 1-based), `adc_clip_limit` (`float`, default `0.50`).
  - Optional `input_full_scale_dbu`, `nominal_sensitivity_mv_pa` (used by `commission spl-anchor`).
  - Optional `cal_file`, `windscreen_cal_file` (2-column frequency/dB text files).
- `loopback`:
  - `mode`: `"digital"` or `"analog"`.
  - `input_channel`, `output_channel` (`int`, 1-based): `input_channel` must differ from `microphone.input_channel`; `output_channel` must not collide with any speaker `way.outputs`.
  - `converter_delay_samples` (`float`, `>= 0`): `0.0` for analog cable loopback; nominal DAC+ADC group delay for digital loopback.
  - `drive_gain` (`float`, `0.01..0.5`, default `0.25`), `clip_limit` (`float`, default `0.95`).

### `ways[]` (Length `N >= 1`, Low to High)
Each way defines:
- `id` (`str`, unique slug e.g. `"WF"`, `"TW"`, `"W"`, `"10"`, `"5"`, `"T"`).
- `name` (`str`), `role` (`"sub" | "woofer" | "midwoofer" | "midrange" | "tweeter" | "fullrange"`).
- `enclosure` (`"sealed" | "vented" | "dipole" | "w_frame" | "horn" | "waveguide"`).
- `height_m` (`float`, `> 0`): Acoustic center height above the floor/support plane (meters).
- `outputs`: `{ left: <int>, right: <int> }` (1-based DAC channels; all `2*N` channels must be distinct and within `1..output_channels`).
- `amp_gain_db` (`float | null`): Optional per-way amplifier gain override.
- `driver`: Thiele–Small & electrical/mechanical parameters (`model`, `count`, `wiring: single|parallel|series`, `sensitivity_db_2v83`, `re_ohm`, `le_mh`, `bl_na`, `mms_g`, `cms_mm_n`, `rms_ns_m`, `fs_hz`, `xmax_one_way_mm`, `power_long_w`, optional `dipole_cutoff_hz` & `max_dipole_boost_linear`).
- `sweep`: Pre-emphasized sweep parameters (`start_hz`, `end_hz`, `seconds`, `hp_hz`, `lp_hz`, `slope_db_oct`, `anchor_hz`, `clamp_hz`, `target_spl_db`, `max_v_peak`, `max_xmax_fraction`, `lead_s`, `tail_s`, `filter_order`).
- Optional `cavity_notch`: `{ enabled: bool, search_band_hz: [lo, hi], min_prominence_db: float, max_cut_db: float }`.
- Optional `prelinearization`: `{ ref_percentile: float, max_boost_scale: float, max_cut_db: float, hold_upper_cut: bool }`.
- Optional `protection_fir`: `{ hp_hz: float, lp_hz: float | null }`.
- Optional `pilot_band_hz`: `[lo, hi]` for `commission cable-check`.
- Optional `qc`: Overrides for `sub_window_ms`, `wide_pre_ms`, `max_drift_samples`, `max_thd_pct`, `distortion_search_hz`, `multitone_band_hz`, `multitone_max_v_peak`.

### `crossover`
- `phase_mode`: `"mixed"` | `"linear"` | `"minimum"`.
- `taps`: Odd integer in `[4097, 65537]`.
- `headroom_db`: Export FIR L1 headroom ceiling (default `-3.0`).
- `subsonic`: `{ enabled: bool, hz: float, order: 2 | 4 }` (applied globally across all ways to preserve exact `0°` inter-way phase).
- `target_playback_spl_db` (default `98.0`), `max_xmax_fraction` (default `0.90`).
- `transitions[]` (length `N - 1`):
  - `between`: `[ways[k].id, ways[k+1].id]`
  - `phase`: `"minimum"` | `"linear"` (used in `phase_mode: "mixed"`)
  - `grid_hz`: Candidate frequencies for grid search
  - `orders`: Candidate Linkwitz–Riley orders (`4`, `6`, `8`; minimum-phase splits use `4`)
  - `max_delay_ms`: Alignment delay search bound
  - `min_ratio_to_prev`: Minimum frequency ratio relative to previous transition (default `1.4`)
  - `refine_bounds_hz`: Optional `[min_hz, max_hz]` continuous refinement limits

### `measurement`, `room`, and `camilladsp`
See [examples/2way-starter/speaker.yaml](../examples/2way-starter/speaker.yaml) and [examples/monument-one/speaker.yaml](../examples/monument-one/speaker.yaml) for complete working examples covering both minimal 2-way and full 4-way dipole systems.
