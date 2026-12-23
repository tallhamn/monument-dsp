"""Typed configuration schema and strict validator for `speaker.yaml`."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = 1

VALID_ROLES = ("sub", "woofer", "midwoofer", "midrange", "tweeter", "fullrange")
VALID_ENCLOSURES = ("sealed", "vented", "dipole", "w_frame", "horn", "waveguide")
VALID_WIRING = ("single", "parallel", "series")
VALID_LOOPBACK_MODES = ("digital", "analog")
VALID_PHASE_MODES = ("mixed", "linear", "minimum")
VALID_TRANSITION_PHASES = ("minimum", "linear")
VALID_CAMILLA_BACKENDS = ("CoreAudio", "Alsa", "Wasapi", "Pulse", "PipeWire", "Jack")
VALID_PRESET_MODES = ("fdw_reference", "multi_seat", "crossover_only")
VALID_TARGET_TYPES = ("knee_shelf", "harman_tilt", "flat")
VALID_LOUDNESS_METHODS = ("inroom_a_pink", "reference_way_1khz")


class ConfigError(ValueError):
    """Raised when `speaker.yaml` fails structural, physical, or safety validation."""


def _req(mapping: dict[str, Any], key: str, ctx: str) -> Any:
    if not isinstance(mapping, dict) or key not in mapping:
        raise ConfigError(f"{ctx}: missing required key {key!r}")
    return mapping[key]


def _pos_float(val: Any, ctx: str, *, allow_zero: bool = False) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{ctx}: expected number, got {val!r}") from exc
    if not math.isfinite(x) or (x < 0.0 if allow_zero else x <= 0.0):
        op = ">= 0" if allow_zero else "> 0"
        raise ConfigError(f"{ctx}: must be finite and {op}, got {val!r}")
    return x


def _finite_float(val: Any, ctx: str) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{ctx}: expected number, got {val!r}") from exc
    if not math.isfinite(x):
        raise ConfigError(f"{ctx}: must be finite, got {val!r}")
    return x


def _pos_int(val: Any, ctx: str, *, minimum: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
        raise ConfigError(f"{ctx}: expected integer >= {minimum}, got {val!r}")
    return val


def _vrms_to_dbu(vrms: float) -> float:
    return 20.0 * math.log10(vrms / math.sqrt(0.6))


@dataclass(frozen=True)
class ProjectInfo:
    name: str
    slug: str


@dataclass(frozen=True)
class ReferenceLevel:
    name: str
    full_scale_dbu: float
    max_trim_db: float = 0.0
    default: bool = False


@dataclass(frozen=True)
class InterfaceConfig:
    name: str
    input_channels: int
    output_channels: int
    hostapi: str | None = None
    blocksize: int = 512
    forbid_system_default_output: bool = True
    reference_levels: dict[str, ReferenceLevel] = field(default_factory=dict)


@dataclass(frozen=True)
class AmplifierConfig:
    model: str
    gain_db: float


@dataclass(frozen=True)
class MicrophoneConfig:
    model: str
    input_channel: int
    adc_clip_limit: float = 0.50
    input_full_scale_dbu: float | None = None
    nominal_sensitivity_mv_pa: float | None = None
    cal_file: str | None = None
    windscreen_cal_file: str | None = None


@dataclass(frozen=True)
class LoopbackSpec:
    mode: str
    input_channel: int
    output_channel: int
    converter_delay_samples: float
    drive_gain: float = 0.25
    clip_limit: float = 0.95


@dataclass(frozen=True)
class HardwareConfig:
    sample_rate: int
    interface: InterfaceConfig
    amplifier: AmplifierConfig
    microphone: MicrophoneConfig
    loopback: LoopbackSpec


@dataclass(frozen=True)
class DriverSpec:
    model: str
    sensitivity_db_2v83: float
    re_ohm: float
    le_mh: float
    bl_na: float
    mms_g: float
    cms_mm_n: float
    rms_ns_m: float
    fs_hz: float
    xmax_one_way_mm: float
    power_long_w: float
    count: int = 1
    wiring: str = "single"
    dipole_cutoff_hz: float = 0.0
    max_dipole_boost_linear: float = 1.0


@dataclass(frozen=True)
class SweepProfile:
    way: str
    start_hz: float
    end_hz: float
    seconds: float
    hp_hz: float
    lp_hz: float
    slope_db_oct: float
    anchor_hz: float
    clamp_hz: float
    target_spl_db: float
    max_v_peak: float
    max_xmax_fraction: float
    lead_s: float = 0.5
    tail_s: float = 1.5
    filter_order: int = 4
    tukey_alpha: float = 0.03
    guard_margin_oct: float = 0.45


@dataclass(frozen=True)
class CavityNotchSpec:
    enabled: bool = False
    search_band_hz: tuple[float, float] = (120.0, 320.0)
    min_prominence_db: float = 2.0
    max_cut_db: float = 18.0


@dataclass(frozen=True)
class PrelinearizationSpec:
    ref_percentile: float = 50.0
    max_boost_scale: float = 1.0
    max_cut_db: float = 9.0
    hold_upper_cut: bool = False


@dataclass(frozen=True)
class ProtectionFirSpec:
    hp_hz: float
    lp_hz: float | None = None


@dataclass(frozen=True)
class WayQcSpec:
    sub_window: tuple[float, float, tuple[float, float]] | None
    wide_pre_ms: float
    max_drift_samples: float
    max_thd_pct: float
    distortion_search_hz: tuple[float, float] | None
    multitone_band_hz: tuple[float, float]
    multitone_max_v_peak: float
    gp_bass_hz: tuple[float, float] | None
    pilot_band_hz: tuple[float, float]
    subbands_gp: tuple[tuple[float, float], ...]
    subbands_elevated: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class WayConfig:
    id: str
    name: str
    role: str
    enclosure: str
    height_m: float
    output_left: int
    output_right: int
    driver: DriverSpec
    sweep: SweepProfile
    amp_gain_db: float | None = None
    cavity_notch: CavityNotchSpec = field(default_factory=CavityNotchSpec)
    prelinearization: PrelinearizationSpec = field(default_factory=PrelinearizationSpec)
    protection_fir: ProtectionFirSpec | None = None
    qc: WayQcSpec | None = None


@dataclass(frozen=True)
class SubsonicSpec:
    enabled: bool = True
    hz: float = 25.0
    order: int = 4


@dataclass(frozen=True)
class TransitionSpec:
    low_way: str
    high_way: str
    phase: str
    grid_hz: tuple[float, ...]
    orders: tuple[int, ...] = (4,)
    max_delay_ms: float = 2.0
    min_ratio_to_prev: float = 1.4
    refine_bounds_hz: tuple[float, float] | None = None


@dataclass(frozen=True)
class CrossoverSpec:
    phase_mode: str
    taps: int
    headroom_db: float
    subsonic: SubsonicSpec
    target_playback_spl_db: float
    max_xmax_fraction: float
    transitions: tuple[TransitionSpec, ...]
    reference_way: str | None = None


@dataclass(frozen=True)
class ListeningGeometry:
    distance_m: float
    height_m: float
    temperature_c: float = 20.0


@dataclass(frozen=True)
class GroundPlaneConfig:
    enabled: bool = True
    radius_cm: float = 200.0
    ways: tuple[str, ...] = ()
    calibration_ways: tuple[str, ...] = ()


@dataclass(frozen=True)
class VertStopConfig:
    elevation_deg: float
    radius_cm: float


@dataclass(frozen=True)
class StandingStopConfig:
    label: str
    azimuth_deg: float
    elevation_deg: float
    radius_cm: float
    target_height_m: float


@dataclass(frozen=True)
class DistortionCampaignConfig:
    enabled: bool = True
    radius_cm: float = 100.0
    spl_steps_db: tuple[float, ...] = (-8.0, -3.0, 2.0, 6.0)


@dataclass(frozen=True)
class OutdoorMeasurementConfig:
    spin_radius_cm: float
    ref_height_cm: float
    repeats: int
    default_main_db: float
    ground_plane: GroundPlaneConfig
    nearfield_ways: tuple[str, ...]
    horiz_angles_deg: tuple[float, ...]
    flank_angles_deg: tuple[float, ...]
    vert_stops: tuple[VertStopConfig, ...]
    standing_stops: tuple[StandingStopConfig, ...]
    distortion: DistortionCampaignConfig
    left_verify_angles_deg: tuple[float, ...]
    left_ground_plane: bool = True


@dataclass(frozen=True)
class MeasurementConfig:
    listening: ListeningGeometry
    outdoor: OutdoorMeasurementConfig


@dataclass(frozen=True)
class RoomSeatsConfig:
    primary: str
    train: tuple[str, ...]
    validation: tuple[str, ...] = ()
    test: tuple[str, ...] = ()
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def holdout(self) -> tuple[str, ...]:
        return self.validation + self.test

    @property
    def all_seats(self) -> tuple[str, ...]:
        seen: list[str] = []
        for s in (*self.train, *self.validation, *self.test):
            if s not in seen:
                seen.append(s)
        return tuple(seen)


@dataclass(frozen=True)
class MimoBassConfig:
    enabled: bool = True
    band_hz: tuple[float, float] = (25.0, 250.0)
    allpass_band_hz: tuple[float, float] = (35.0, 130.0)
    max_allpass: int = 2
    max_cuts: int = 4
    max_cut_db: float = 6.0
    max_group_delay_ms: float = 28.0
    hf_image_hz: float = 300.0
    hf_phase_limit_deg: float = 15.0


@dataclass(frozen=True)
class BoundaryEqConfig:
    enabled: bool = True
    band_hz: tuple[float, float] = (250.0, 600.0)
    max_cuts_per_side: int = 2
    max_cut_db: float = 5.0
    max_lr_phase_deg: float = 15.0
    max_lr_mag_diff_db: float = 2.5


@dataclass(frozen=True)
class RoomConfig:
    rear_wall_cm: float
    side_wall_cm: float
    seats: RoomSeatsConfig
    mimo_bass: MimoBassConfig
    boundary_eq: BoundaryEqConfig


@dataclass(frozen=True)
class PlaybackBackendConfig:
    backend: str
    device: str
    channels: int
    format: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceConfig:
    name: str
    backend: str
    device: str
    channels: int
    lr_channels: tuple[int, int]
    async_resampler: bool = False
    format: str | None = None
    capture_samplerate: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TargetCurveConfig:
    type: str = "knee_shelf"
    knee_hz: float = 3000.0
    drop_20k_db: float = -3.0
    bass_shelf_db: float = 3.5
    shelf_hi_hz: float = 240.0
    tilt_db_per_decade: float = -3.0


@dataclass(frozen=True)
class StereoAlignConfig:
    enabled: bool = False
    left_delay_ms: float | None = None  # None -> auto-measure from primary seat
    direct_balance_ms: float = 3.5


@dataclass(frozen=True)
class ExcessPhaseConfig:
    enabled: bool = False
    band_hz: tuple[float, float] = (65.0, 4500.0)
    max_deg: float = 75.0


@dataclass(frozen=True)
class VoicingEqSection:
    type: str
    freq_hz: float
    gain_db: float
    q: float


@dataclass(frozen=True)
class PresetItemConfig:
    key: str
    tag: str
    description: str
    mode: str
    target: TargetCurveConfig = field(default_factory=TargetCurveConfig)
    stereo_align: StereoAlignConfig = field(default_factory=StereoAlignConfig)
    excess_phase: ExcessPhaseConfig = field(default_factory=ExcessPhaseConfig)
    seats: tuple[str, ...] = ()
    voicing_eq: tuple[VoicingEqSection, ...] = ()
    linearize_anechoic_phase: bool = False


@dataclass(frozen=True)
class LoudnessMatchConfig:
    method: str = "inroom_a_pink"
    anchor: str = "reference"
    max_delta_db: float = 0.05


@dataclass(frozen=True)
class PresetsConfig:
    loudness_match: LoudnessMatchConfig
    safety_reference: str
    max_l1_xmax_pct: float
    items: tuple[PresetItemConfig, ...]


@dataclass(frozen=True)
class CamillaConfig:
    binary: str
    chunksize: int
    playback: PlaybackBackendConfig
    sources: dict[str, SourceConfig]
    presets: PresetsConfig


@dataclass(frozen=True)
class SpeakerConfig:
    """Validated top-level configuration parsed from `speaker.yaml`."""

    project: ProjectInfo
    hardware: HardwareConfig
    ways: tuple[WayConfig, ...]
    crossover: CrossoverSpec
    measurement: MeasurementConfig
    room: RoomConfig
    camilladsp: CamillaConfig
    source_path: Path | None = None

    @property
    def sample_rate(self) -> int:
        return self.hardware.sample_rate

    @property
    def n_ways(self) -> int:
        return len(self.ways)

    @property
    def way_ids(self) -> tuple[str, ...]:
        return tuple(w.id for w in self.ways)

    @property
    def way_map(self) -> dict[str, WayConfig]:
        return {w.id: w for w in self.ways}

    def way(self, way_id: str) -> WayConfig:
        wm = self.way_map
        if way_id not in wm:
            raise KeyError(f"Unknown way {way_id!r}; available: {self.way_ids}")
        return wm[way_id]

    def way_index(self, way_id: str) -> int:
        for i, w in enumerate(self.ways):
            if w.id == way_id:
                return i
        raise KeyError(f"Unknown way {way_id!r}; available: {self.way_ids}")

    def amp_gain_db_for(self, way_id: str) -> float:
        w = self.way(way_id)
        return self.hardware.amplifier.gain_db if w.amp_gain_db is None else float(w.amp_gain_db)

    def outputs_for_side(self, side: str) -> dict[str, int]:
        if side == "left":
            return {w.id: w.output_left for w in self.ways}
        if side == "right":
            return {w.id: w.output_right for w in self.ways}
        raise ValueError(f"Expected side 'left' or 'right', got {side!r}")

    @property
    def all_speaker_outputs(self) -> set[int]:
        outs: set[int] = set()
        for w in self.ways:
            outs.add(w.output_left)
            outs.add(w.output_right)
        return outs

    @property
    def reference_way_index(self) -> int:
        if self.crossover.reference_way is not None:
            return self.way_index(self.crossover.reference_way)
        return len(self.ways) - 1

    @property
    def default_reference_level(self) -> ReferenceLevel:
        refs = self.hardware.interface.reference_levels
        for rl in refs.values():
            if rl.default:
                return rl
        return next(iter(refs.values()))

    def resolve_path(self, rel: str | None) -> Path | None:
        if not rel:
            return None
        p = Path(rel).expanduser()
        if p.is_absolute() or self.source_path is None:
            return p
        return (self.source_path.parent / p).resolve()

    def cal_file_path(self) -> Path | None:
        return self.resolve_path(self.hardware.microphone.cal_file)

    def windscreen_cal_path(self) -> Path | None:
        return self.resolve_path(self.hardware.microphone.windscreen_cal_file)


def _derive_default_subbands(sw: SweepProfile, *, ground_plane: bool) -> tuple[tuple[float, float], ...]:
    lo = max(sw.start_hz * 1.1, 19.5)
    hi = min(sw.end_hz * 0.88, 18000.0)
    if not ground_plane and lo < 100.0 and hi > 500.0:
        # On elevated stops, ground-bounce nulls sit around 110-180 Hz for wide midwoofers.
        lo = max(lo, 100.0)
    if hi <= lo * 1.3:
        return ((round(lo, 1), round(hi, 1)),)
    n_bands = max(2, min(4, int(round(math.log2(hi / lo) / 1.5))))
    edges = [lo * ((hi / lo) ** (k / n_bands)) for k in range(n_bands + 1)]
    return tuple((round(edges[k], 1), round(edges[k + 1], 1)) for k in range(n_bands))


def _derive_way_qc(
    raw_qc: dict[str, Any] | None,
    way_id: str,
    role: str,
    sw: SweepProfile,
    low_tr: TransitionSpec | None,
    fs: int,
    pilot_override: Any,
) -> WayQcSpec:
    rq = raw_qc or {}
    if "sub_window_ms" in rq:
        sv = rq["sub_window_ms"]
        sub_win = None if sv is None else (float(sv[0]), float(sv[1]), (float(sv[2][0]), float(sv[2][1])))
    elif sw.start_hz <= 25.0:
        sub_win = (320.0, 350.0, (45.0, 90.0))
    elif sw.start_hz <= 50.0:
        sub_win = (120.0, 150.0, (70.0, 120.0))
    elif sw.start_hz <= 120.0:
        sub_win = (65.0, 80.0, (120.0, 200.0))
    else:
        sub_win = None

    wide_pre = float(
        rq.get(
            "wide_pre_ms",
            20.0 if sw.start_hz <= 25.0 else (15.0 if sw.start_hz <= 50.0 else 10.0),
        )
    )
    max_drift = float(rq.get("max_drift_samples", 1.0 if role in ("midrange", "tweeter") else 1.5))
    max_thd = float(
        rq.get(
            "max_thd_pct",
            1.5 if role == "tweeter" else (3.0 if role == "midrange" else 5.0),
        )
    )

    if "distortion_search_hz" in rq:
        ds = rq["distortion_search_hz"]
        dist_search = None if ds is None else (float(ds[0]), float(ds[1]))
    elif low_tr is not None:
        d_lo = max(sw.start_hz * 1.15, min(low_tr.grid_hz) * 0.72)
        d_hi = min(sw.end_hz * 0.85, max(low_tr.grid_hz) * 1.80)
        dist_search = (round(d_lo, 1), round(d_hi, 1)) if d_hi > d_lo * 1.25 else None
    else:
        dist_search = None

    if "multitone_band_hz" in rq:
        mb = rq["multitone_band_hz"]
        mt_band = (float(mb[0]), float(mb[1]))
    else:
        mt_lo = max(20.0, sw.start_hz * 1.25)
        mt_hi = min(0.42 * fs, sw.end_hz * 0.80)
        if mt_hi <= mt_lo * 1.5:
            mt_lo, mt_hi = max(15.0, sw.start_hz * 1.05), min(0.44 * fs, sw.end_hz * 0.92)
        mt_band = (round(mt_lo, 1), round(mt_hi, 1))
    mt_v_peak = float(rq.get("multitone_max_v_peak", max(sw.max_v_peak, 5.5 if role == "tweeter" else sw.max_v_peak)))

    if "gp_bass_hz" in rq:
        gb = rq["gp_bass_hz"]
        gp_bass = None if gb is None else (float(gb[0]), float(gb[1]))
    elif sub_win is not None:
        gp_bass = (round(max(19.5, sw.start_hz * 1.08), 1), round(min(400.0, sw.end_hz * 0.85), 1))
    else:
        gp_bass = None

    if pilot_override is not None:
        pilot_band = (float(pilot_override[0]), float(pilot_override[1]))
    else:
        p_lo = max(sw.start_hz * 1.6, 50.0 if role in ("sub", "woofer") else sw.start_hz * 2.0)
        p_hi = min(sw.end_hz * 0.65, p_lo * 2.2)
        if p_hi <= p_lo * 1.15:
            p_lo, p_hi = sw.start_hz * 1.2, sw.end_hz * 0.8
        pilot_band = (round(p_lo, 1), round(p_hi, 1))

    if "subbands_gp" in rq:
        sb_gp = tuple((float(a), float(b)) for a, b in rq["subbands_gp"])
    else:
        sb_gp = _derive_default_subbands(sw, ground_plane=True)

    if "subbands_elevated" in rq:
        sb_el = tuple((float(a), float(b)) for a, b in rq["subbands_elevated"])
    else:
        sb_el = _derive_default_subbands(sw, ground_plane=False)

    return WayQcSpec(
        sub_window=sub_win,
        wide_pre_ms=wide_pre,
        max_drift_samples=max_drift,
        max_thd_pct=max_thd,
        distortion_search_hz=dist_search,
        multitone_band_hz=mt_band,
        multitone_max_v_peak=mt_v_peak,
        gp_bass_hz=gp_bass,
        pilot_band_hz=pilot_band,
        subbands_gp=sb_gp,
        subbands_elevated=sb_el,
    )


def parse_config(raw: dict[str, Any], *, source_path: Path | None = None) -> SpeakerConfig:
    """Validate a raw parsed YAML dict into an immutable `SpeakerConfig`."""
    if not isinstance(raw, dict):
        raise ConfigError("Top-level speaker.yaml must be a YAML mapping")
    sv = raw.get("schema_version")
    if sv != SCHEMA_VERSION:
        raise ConfigError(f"schema_version must be {SCHEMA_VERSION}, got {sv!r}")

    # --- Project ---
    proj_raw = _req(raw, "project", "root")
    project = ProjectInfo(
        name=str(_req(proj_raw, "name", "project")).strip(),
        slug=str(_req(proj_raw, "slug", "project")).strip(),
    )
    if not project.name or not project.slug:
        raise ConfigError("project.name and project.slug must be non-empty")

    # --- Hardware ---
    hw_raw = _req(raw, "hardware", "root")
    fs = _pos_int(_req(hw_raw, "sample_rate", "hardware"), "hardware.sample_rate", minimum=8000)

    iface_raw = _req(hw_raw, "interface", "hardware")
    in_ch = _pos_int(_req(iface_raw, "input_channels", "hardware.interface"), "hardware.interface.input_channels", minimum=2)
    out_ch = _pos_int(_req(iface_raw, "output_channels", "hardware.interface"), "hardware.interface.output_channels", minimum=2)
    blocksize = _pos_int(iface_raw.get("blocksize", 512), "hardware.interface.blocksize", minimum=32)

    refs_raw = _req(iface_raw, "reference_levels", "hardware.interface")
    if not isinstance(refs_raw, dict) or not refs_raw:
        raise ConfigError("hardware.interface.reference_levels must be a non-empty mapping")
    ref_levels: dict[str, ReferenceLevel] = {}
    for rname, rbody in refs_raw.items():
        if not isinstance(rbody, dict):
            raise ConfigError(f"hardware.interface.reference_levels.{rname} must be a mapping")
        if "full_scale_dbu" in rbody:
            fs_dbu = _finite_float(rbody["full_scale_dbu"], f"reference_levels.{rname}.full_scale_dbu")
        elif "full_scale_vrms" in rbody:
            vrms = _pos_float(rbody["full_scale_vrms"], f"reference_levels.{rname}.full_scale_vrms")
            fs_dbu = _vrms_to_dbu(vrms)
        else:
            raise ConfigError(f"reference_levels.{rname}: specify either full_scale_dbu or full_scale_vrms")
        max_trim = _finite_float(rbody.get("max_trim_db", 0.0), f"reference_levels.{rname}.max_trim_db")
        ref_levels[str(rname)] = ReferenceLevel(
            name=str(rname),
            full_scale_dbu=fs_dbu,
            max_trim_db=max_trim,
            default=bool(rbody.get("default", False)),
        )

    interface = InterfaceConfig(
        name=str(_req(iface_raw, "name", "hardware.interface")).strip(),
        hostapi=None if iface_raw.get("hostapi") in (None, "") else str(iface_raw["hostapi"]),
        input_channels=in_ch,
        output_channels=out_ch,
        blocksize=blocksize,
        forbid_system_default_output=bool(iface_raw.get("forbid_system_default_output", True)),
        reference_levels=ref_levels,
    )

    amp_raw = _req(hw_raw, "amplifier", "hardware")
    amp_gain = _finite_float(_req(amp_raw, "gain_db", "hardware.amplifier"), "hardware.amplifier.gain_db")
    if not (0.0 <= amp_gain <= 50.0):
        raise ConfigError(f"hardware.amplifier.gain_db must be in [0, 50], got {amp_gain}")
    amplifier = AmplifierConfig(model=str(amp_raw.get("model", "Power Amplifier")), gain_db=amp_gain)

    mic_raw = _req(hw_raw, "microphone", "hardware")
    mic_in = _pos_int(_req(mic_raw, "input_channel", "hardware.microphone"), "hardware.microphone.input_channel")
    if mic_in > in_ch:
        raise ConfigError(f"hardware.microphone.input_channel ({mic_in}) exceeds input_channels ({in_ch})")
    adc_clip = _pos_float(mic_raw.get("adc_clip_limit", 0.50), "hardware.microphone.adc_clip_limit")
    if adc_clip > 0.99:
        raise ConfigError(f"hardware.microphone.adc_clip_limit ({adc_clip}) must be <= 0.99")
    microphone = MicrophoneConfig(
        model=str(mic_raw.get("model", "Measurement Microphone")),
        input_channel=mic_in,
        adc_clip_limit=adc_clip,
        input_full_scale_dbu=(
            None if mic_raw.get("input_full_scale_dbu") is None
            else _finite_float(mic_raw["input_full_scale_dbu"], "hardware.microphone.input_full_scale_dbu")
        ),
        nominal_sensitivity_mv_pa=(
            None if mic_raw.get("nominal_sensitivity_mv_pa") is None
            else _pos_float(mic_raw["nominal_sensitivity_mv_pa"], "hardware.microphone.nominal_sensitivity_mv_pa")
        ),
        cal_file=None if mic_raw.get("cal_file") in (None, "") else str(mic_raw["cal_file"]),
        windscreen_cal_file=None if mic_raw.get("windscreen_cal_file") in (None, "") else str(mic_raw["windscreen_cal_file"]),
    )

    lb_raw = _req(hw_raw, "loopback", "hardware")
    lb_mode = str(_req(lb_raw, "mode", "hardware.loopback"))
    if lb_mode not in VALID_LOOPBACK_MODES:
        raise ConfigError(f"hardware.loopback.mode must be one of {VALID_LOOPBACK_MODES}, got {lb_mode!r}")
    lb_in = _pos_int(_req(lb_raw, "input_channel", "hardware.loopback"), "hardware.loopback.input_channel")
    lb_out = _pos_int(_req(lb_raw, "output_channel", "hardware.loopback"), "hardware.loopback.output_channel")
    if lb_in > in_ch:
        raise ConfigError(f"hardware.loopback.input_channel ({lb_in}) exceeds input_channels ({in_ch})")
    if lb_out > out_ch:
        raise ConfigError(f"hardware.loopback.output_channel ({lb_out}) exceeds output_channels ({out_ch})")
    if lb_in == mic_in:
        raise ConfigError("hardware.loopback.input_channel must differ from hardware.microphone.input_channel")
    lb_conv = _pos_float(lb_raw.get("converter_delay_samples", 0.0), "hardware.loopback.converter_delay_samples", allow_zero=True)
    lb_gain = _pos_float(lb_raw.get("drive_gain", 0.25), "hardware.loopback.drive_gain")
    if not (0.01 <= lb_gain <= 0.50):
        raise ConfigError(f"hardware.loopback.drive_gain must be in [0.01, 0.50], got {lb_gain}")
    lb_clip = _pos_float(lb_raw.get("clip_limit", 0.95), "hardware.loopback.clip_limit")
    if lb_clip > 0.999:
        raise ConfigError(f"hardware.loopback.clip_limit must be <= 0.999, got {lb_clip}")
    loopback = LoopbackSpec(
        mode=lb_mode,
        input_channel=lb_in,
        output_channel=lb_out,
        converter_delay_samples=lb_conv,
        drive_gain=lb_gain,
        clip_limit=lb_clip,
    )

    hardware = HardwareConfig(
        sample_rate=fs,
        interface=interface,
        amplifier=amplifier,
        microphone=microphone,
        loopback=loopback,
    )

    # --- Ways (first pass before crossover transitions, then attach QC) ---
    ways_raw = _req(raw, "ways", "root")
    if not isinstance(ways_raw, list) or len(ways_raw) < 1:
        raise ConfigError("ways must be a non-empty list (ordered low to high)")

    seen_ids: set[str] = set()
    used_outputs: dict[int, str] = {}
    partial_ways: list[tuple[dict[str, Any], WayConfig]] = []
    n_ways = len(ways_raw)
    nyq = 0.5 * fs

    for idx, wraw in enumerate(ways_raw):
        wctx = f"ways[{idx}]"
        wid = str(_req(wraw, "id", wctx)).strip()
        if not wid or any(c.isspace() or c in "/\\" for c in wid):
            raise ConfigError(f"{wctx}.id must be a non-empty slug without spaces or slashes, got {wid!r}")
        if wid in seen_ids:
            raise ConfigError(f"Duplicate way id {wid!r}")
        seen_ids.add(wid)

        role = str(_req(wraw, "role", wctx))
        if role not in VALID_ROLES:
            raise ConfigError(f"{wctx}.role must be one of {VALID_ROLES}, got {role!r}")
        enclosure = str(_req(wraw, "enclosure", wctx))
        if enclosure not in VALID_ENCLOSURES:
            raise ConfigError(f"{wctx}.enclosure must be one of {VALID_ENCLOSURES}, got {enclosure!r}")
        height_m = _pos_float(_req(wraw, "height_m", wctx), f"{wctx}.height_m")

        outs_raw = _req(wraw, "outputs", wctx)
        out_l = _pos_int(_req(outs_raw, "left", f"{wctx}.outputs"), f"{wctx}.outputs.left")
        out_r = _pos_int(_req(outs_raw, "right", f"{wctx}.outputs"), f"{wctx}.outputs.right")
        for side_lbl, ch in (("left", out_l), ("right", out_r)):
            if ch > out_ch:
                raise ConfigError(f"{wctx}.outputs.{side_lbl} ({ch}) exceeds interface.output_channels ({out_ch})")
            if ch in used_outputs:
                raise ConfigError(f"Output channel {ch} assigned twice ({used_outputs[ch]} and {wid}.{side_lbl})")
            if ch == lb_out:
                raise ConfigError(f"{wctx}.outputs.{side_lbl} ({ch}) collides with hardware.loopback.output_channel")
            used_outputs[ch] = f"{wid}.{side_lbl}"

        w_amp = wraw.get("amp_gain_db")
        if w_amp is not None:
            w_amp = _finite_float(w_amp, f"{wctx}.amp_gain_db")
            if not (0.0 <= w_amp <= 50.0):
                raise ConfigError(f"{wctx}.amp_gain_db must be in [0, 50], got {w_amp}")

        drv_raw = _req(wraw, "driver", wctx)
        dctx = f"{wctx}.driver"
        count = _pos_int(drv_raw.get("count", 1), f"{dctx}.count")
        wiring = str(drv_raw.get("wiring", "single" if count == 1 else "parallel"))
        if wiring not in VALID_WIRING:
            raise ConfigError(f"{dctx}.wiring must be one of {VALID_WIRING}, got {wiring!r}")
        if wiring == "single" and count != 1:
            raise ConfigError(f"{dctx}: wiring='single' requires count=1 (got {count})")

        # Dipole baffle-loss excursion guard defaults cleanly from enclosure topology
        default_dip_fc = 45.0 if enclosure == "w_frame" else (200.0 if enclosure == "dipole" else 0.0)
        default_dip_max = 2.0 if enclosure == "w_frame" else (2.5 if enclosure == "dipole" else 1.0)
        driver = DriverSpec(
            model=str(_req(drv_raw, "model", dctx)),
            sensitivity_db_2v83=_pos_float(_req(drv_raw, "sensitivity_db_2v83", dctx), f"{dctx}.sensitivity_db_2v83"),
            re_ohm=_pos_float(_req(drv_raw, "re_ohm", dctx), f"{dctx}.re_ohm"),
            le_mh=_pos_float(_req(drv_raw, "le_mh", dctx), f"{dctx}.le_mh", allow_zero=True),
            bl_na=_pos_float(_req(drv_raw, "bl_na", dctx), f"{dctx}.bl_na"),
            mms_g=_pos_float(_req(drv_raw, "mms_g", dctx), f"{dctx}.mms_g"),
            cms_mm_n=_pos_float(_req(drv_raw, "cms_mm_n", dctx), f"{dctx}.cms_mm_n"),
            rms_ns_m=_pos_float(_req(drv_raw, "rms_ns_m", dctx), f"{dctx}.rms_ns_m"),
            fs_hz=_pos_float(_req(drv_raw, "fs_hz", dctx), f"{dctx}.fs_hz"),
            xmax_one_way_mm=_pos_float(_req(drv_raw, "xmax_one_way_mm", dctx), f"{dctx}.xmax_one_way_mm"),
            power_long_w=_pos_float(_req(drv_raw, "power_long_w", dctx), f"{dctx}.power_long_w"),
            count=count,
            wiring=wiring,
            dipole_cutoff_hz=_pos_float(drv_raw.get("dipole_cutoff_hz", default_dip_fc), f"{dctx}.dipole_cutoff_hz", allow_zero=True),
            max_dipole_boost_linear=_pos_float(drv_raw.get("max_dipole_boost_linear", default_dip_max), f"{dctx}.max_dipole_boost_linear"),
        )

        sw_raw = _req(wraw, "sweep", wctx)
        sctx = f"{wctx}.sweep"
        start_hz = _pos_float(_req(sw_raw, "start_hz", sctx), f"{sctx}.start_hz")
        end_hz = _pos_float(_req(sw_raw, "end_hz", sctx), f"{sctx}.end_hz")
        if not (start_hz < end_hz < nyq):
            raise ConfigError(f"{sctx}: require 0 < start_hz ({start_hz}) < end_hz ({end_hz}) < Nyquist ({nyq})")
        hp_hz = _pos_float(sw_raw.get("hp_hz", start_hz), f"{sctx}.hp_hz")
        lp_hz = _pos_float(sw_raw.get("lp_hz", min(end_hz * 1.05, 0.49 * fs)), f"{sctx}.lp_hz")
        sweep = SweepProfile(
            way=wid,
            start_hz=start_hz,
            end_hz=end_hz,
            seconds=_pos_float(sw_raw.get("seconds", 6.0), f"{sctx}.seconds"),
            hp_hz=hp_hz,
            lp_hz=lp_hz,
            slope_db_oct=_pos_float(sw_raw.get("slope_db_oct", 0.0), f"{sctx}.slope_db_oct", allow_zero=True),
            anchor_hz=_pos_float(sw_raw.get("anchor_hz", math.sqrt(start_hz * end_hz)), f"{sctx}.anchor_hz"),
            clamp_hz=_pos_float(sw_raw.get("clamp_hz", start_hz), f"{sctx}.clamp_hz"),
            target_spl_db=_pos_float(sw_raw.get("target_spl_db", 82.0), f"{sctx}.target_spl_db"),
            max_v_peak=_pos_float(sw_raw.get("max_v_peak", 8.0), f"{sctx}.max_v_peak"),
            max_xmax_fraction=_pos_float(sw_raw.get("max_xmax_fraction", 0.35), f"{sctx}.max_xmax_fraction"),
            lead_s=_pos_float(sw_raw.get("lead_s", 0.5), f"{sctx}.lead_s"),
            tail_s=_pos_float(sw_raw.get("tail_s", 1.5), f"{sctx}.tail_s"),
            filter_order=_pos_int(sw_raw.get("filter_order", 4), f"{sctx}.filter_order", minimum=2),
            tukey_alpha=_pos_float(sw_raw.get("tukey_alpha", 0.03), f"{sctx}.tukey_alpha", allow_zero=True),
            guard_margin_oct=_pos_float(sw_raw.get("guard_margin_oct", 0.45), f"{sctx}.guard_margin_oct"),
        )
        if sweep.max_xmax_fraction > 0.90:
            raise ConfigError(f"{sctx}.max_xmax_fraction must be <= 0.90, got {sweep.max_xmax_fraction}")

        cn_raw = wraw.get("cavity_notch") or {}
        sb_cn = cn_raw.get("search_band_hz", [120.0, 320.0])
        cavity_notch = CavityNotchSpec(
            enabled=bool(cn_raw.get("enabled", enclosure == "w_frame")),
            search_band_hz=(float(sb_cn[0]), float(sb_cn[1])),
            min_prominence_db=_pos_float(cn_raw.get("min_prominence_db", 2.0), f"{wctx}.cavity_notch.min_prominence_db"),
            max_cut_db=_pos_float(cn_raw.get("max_cut_db", 18.0), f"{wctx}.cavity_notch.max_cut_db"),
        )

        pl_raw = wraw.get("prelinearization") or {}
        is_dipole = enclosure in ("dipole", "w_frame")
        prelin = PrelinearizationSpec(
            ref_percentile=_pos_float(pl_raw.get("ref_percentile", 35.0 if is_dipole else 50.0), f"{wctx}.prelinearization.ref_percentile"),
            max_boost_scale=_pos_float(pl_raw.get("max_boost_scale", 1.0), f"{wctx}.prelinearization.max_boost_scale", allow_zero=True),
            max_cut_db=_pos_float(pl_raw.get("max_cut_db", 14.0 if is_dipole else 9.0), f"{wctx}.prelinearization.max_cut_db"),
            hold_upper_cut=bool(pl_raw.get("hold_upper_cut", idx < n_ways - 1)),
        )

        pf_raw = wraw.get("protection_fir")
        if pf_raw is not None:
            prot_fir = ProtectionFirSpec(
                hp_hz=_pos_float(_req(pf_raw, "hp_hz", f"{wctx}.protection_fir"), f"{wctx}.protection_fir.hp_hz"),
                lp_hz=None if pf_raw.get("lp_hz") is None else _pos_float(pf_raw["lp_hz"], f"{wctx}.protection_fir.lp_hz"),
            )
        else:
            prot_fir = ProtectionFirSpec(
                hp_hz=sweep.hp_hz,
                lp_hz=None if idx == n_ways - 1 else min(sweep.lp_hz, 0.48 * fs),
            )

        partial_ways.append((
            wraw,
            WayConfig(
                id=wid,
                name=str(wraw.get("name", wid)),
                role=role,
                enclosure=enclosure,
                height_m=height_m,
                output_left=out_l,
                output_right=out_r,
                driver=driver,
                sweep=sweep,
                amp_gain_db=w_amp,
                cavity_notch=cavity_notch,
                prelinearization=prelin,
                protection_fir=prot_fir,
                qc=None,
            ),
        ))

    ordered_ids = [w.id for _, w in partial_ways]

    # --- Crossover ---
    xo_raw = _req(raw, "crossover", "root")
    phase_mode = str(xo_raw.get("phase_mode", "mixed"))
    if phase_mode not in VALID_PHASE_MODES:
        raise ConfigError(f"crossover.phase_mode must be one of {VALID_PHASE_MODES}, got {phase_mode!r}")
    taps = _pos_int(xo_raw.get("taps", 16385), "crossover.taps", minimum=4097)
    if taps % 2 == 0 or taps > 65537:
        raise ConfigError(f"crossover.taps must be odd in [4097, 65537], got {taps}")
    headroom_db = _finite_float(xo_raw.get("headroom_db", -3.0), "crossover.headroom_db")
    if headroom_db > 0.0:
        raise ConfigError(f"crossover.headroom_db must be <= 0.0, got {headroom_db}")

    sub_raw = xo_raw.get("subsonic") or {}
    sub_order = _pos_int(sub_raw.get("order", 4), "crossover.subsonic.order", minimum=2)
    subsonic = SubsonicSpec(
        enabled=bool(sub_raw.get("enabled", True)),
        hz=_pos_float(sub_raw.get("hz", 25.0), "crossover.subsonic.hz", allow_zero=True),
        order=sub_order,
    )

    tr_raw = xo_raw.get("transitions", [])
    if not isinstance(tr_raw, list) or len(tr_raw) != n_ways - 1:
        raise ConfigError(f"crossover.transitions must have length len(ways)-1 ({n_ways - 1}), got {len(tr_raw) if isinstance(tr_raw, list) else type(tr_raw)}")
    transitions: list[TransitionSpec] = []
    for k, tr in enumerate(tr_raw):
        tctx = f"crossover.transitions[{k}]"
        btw = _req(tr, "between", tctx)
        if not isinstance(btw, list) or len(btw) != 2 or tuple(btw) != (ordered_ids[k], ordered_ids[k + 1]):
            raise ConfigError(f"{tctx}.between must be [{ordered_ids[k]!r}, {ordered_ids[k + 1]!r}], got {btw!r}")
        t_phase = str(tr.get("phase", "minimum" if (k == 0 and n_ways >= 3) else "linear"))
        if t_phase not in VALID_TRANSITION_PHASES:
            raise ConfigError(f"{tctx}.phase must be one of {VALID_TRANSITION_PHASES}, got {t_phase!r}")
        grid = tuple(_pos_float(x, f"{tctx}.grid_hz") for x in _req(tr, "grid_hz", tctx))
        if not grid or any(x >= nyq * 0.9 for x in grid):
            raise ConfigError(f"{tctx}.grid_hz must be non-empty and < 0.9*Nyquist")
        orders = tuple(_pos_int(o, f"{tctx}.orders", minimum=4) for o in tr.get("orders", [4]))
        if any(o not in (4, 6, 8) for o in orders):
            raise ConfigError(f"{tctx}.orders values must be in (4, 6, 8), got {orders}")
        if t_phase == "minimum" and phase_mode in ("mixed", "minimum"):
            # Minimum-phase bilinear LR splits are exact 4th-order LR4
            orders = (4,)
        rb = tr.get("refine_bounds_hz")
        refine_bounds = None if rb is None else (_pos_float(rb[0], f"{tctx}.refine_bounds_hz[0]"), _pos_float(rb[1], f"{tctx}.refine_bounds_hz[1]"))
        if refine_bounds is not None and refine_bounds[0] >= refine_bounds[1]:
            raise ConfigError(f"{tctx}.refine_bounds_hz[0] must be < [1]")
        transitions.append(
            TransitionSpec(
                low_way=ordered_ids[k],
                high_way=ordered_ids[k + 1],
                phase=t_phase,
                grid_hz=tuple(sorted(grid)),
                orders=orders,
                max_delay_ms=_pos_float(tr.get("max_delay_ms", 2.0), f"{tctx}.max_delay_ms"),
                min_ratio_to_prev=_pos_float(tr.get("min_ratio_to_prev", 1.4), f"{tctx}.min_ratio_to_prev"),
                refine_bounds_hz=refine_bounds,
            )
        )

    ref_way = xo_raw.get("reference_way")
    if ref_way is not None and ref_way not in seen_ids:
        raise ConfigError(f"crossover.reference_way {ref_way!r} not in ways {ordered_ids}")

    crossover = CrossoverSpec(
        phase_mode=phase_mode,
        taps=taps,
        headroom_db=headroom_db,
        subsonic=subsonic,
        target_playback_spl_db=_pos_float(xo_raw.get("target_playback_spl_db", 98.0), "crossover.target_playback_spl_db"),
        max_xmax_fraction=_pos_float(xo_raw.get("max_xmax_fraction", 0.90), "crossover.max_xmax_fraction"),
        transitions=tuple(transitions),
        reference_way=None if ref_way is None else str(ref_way),
    )

    # Finalize WayConfig list with derived/overridden WayQcSpec
    ways_final: list[WayConfig] = []
    for idx, (wraw, wbase) in enumerate(partial_ways):
        low_tr = transitions[idx - 1] if idx > 0 else None
        qc = _derive_way_qc(
            wraw.get("qc"),
            wbase.id,
            wbase.role,
            wbase.sweep,
            low_tr,
            fs,
            wraw.get("pilot_band_hz"),
        )
        ways_final.append(
            WayConfig(
                id=wbase.id,
                name=wbase.name,
                role=wbase.role,
                enclosure=wbase.enclosure,
                height_m=wbase.height_m,
                output_left=wbase.output_left,
                output_right=wbase.output_right,
                driver=wbase.driver,
                sweep=wbase.sweep,
                amp_gain_db=wbase.amp_gain_db,
                cavity_notch=wbase.cavity_notch,
                prelinearization=wbase.prelinearization,
                protection_fir=wbase.protection_fir,
                qc=qc,
            )
        )

    # --- Measurement ---
    meas_raw = _req(raw, "measurement", "root")
    list_raw = _req(meas_raw, "listening", "measurement")
    default_h = ways_final[-1].height_m
    listening = ListeningGeometry(
        distance_m=_pos_float(_req(list_raw, "distance_m", "measurement.listening"), "measurement.listening.distance_m"),
        height_m=_pos_float(list_raw.get("height_m", default_h), "measurement.listening.height_m"),
        temperature_c=_finite_float(list_raw.get("temperature_c", 20.0), "measurement.listening.temperature_c"),
    )

    out_raw = _req(meas_raw, "outdoor", "measurement")
    spin_r = _pos_float(out_raw.get("spin_radius_cm", 175.0), "measurement.outdoor.spin_radius_cm")
    ref_h_cm = _pos_float(out_raw.get("ref_height_cm", default_h * 100.0), "measurement.outdoor.ref_height_cm")

    gp_raw = out_raw.get("ground_plane") or {}
    gp_ways = tuple(str(w) for w in gp_raw.get("ways", ordered_ids[: max(1, n_ways - 1)]))
    gp_cal_ways = tuple(str(w) for w in gp_raw.get("calibration_ways", ()))
    for w in gp_ways + gp_cal_ways:
        if w not in seen_ids:
            raise ConfigError(f"measurement.outdoor.ground_plane references unknown way {w!r}")
    if gp_cal_ways and len(gp_cal_ways) != 2:
        raise ConfigError("measurement.outdoor.ground_plane.calibration_ways must be empty or have exactly 2 ways")
    gp_cfg = GroundPlaneConfig(
        enabled=bool(gp_raw.get("enabled", True)),
        radius_cm=_pos_float(gp_raw.get("radius_cm", 200.0), "measurement.outdoor.ground_plane.radius_cm"),
        ways=gp_ways,
        calibration_ways=gp_cal_ways,
    )

    nf_ways = tuple(str(w) for w in out_raw.get("nearfield_ways", ()))
    for w in nf_ways:
        if w not in seen_ids:
            raise ConfigError(f"measurement.outdoor.nearfield_ways references unknown way {w!r}")

    horiz = tuple(_finite_float(a, "measurement.outdoor.horiz_angles_deg") for a in out_raw.get("horiz_angles_deg", [0, 15, 30, 45, 60, 75, 90, 120, 150, 180]))
    if not any(abs(a) < 1e-6 for a in horiz):
        raise ConfigError("measurement.outdoor.horiz_angles_deg must include 0 deg on-axis")
    flanks = tuple(_finite_float(a, "measurement.outdoor.flank_angles_deg") for a in out_raw.get("flank_angles_deg", [-30, -60]))
    v_stops = tuple(
        VertStopConfig(
            elevation_deg=_finite_float(v["elevation_deg"], "measurement.outdoor.vert_stops.elevation_deg"),
            radius_cm=_pos_float(v.get("radius_cm", spin_r), "measurement.outdoor.vert_stops.radius_cm"),
        )
        for v in out_raw.get("vert_stops", [{"elevation_deg": -15, "radius_cm": spin_r}, {"elevation_deg": 15, "radius_cm": spin_r}])
    )
    st_stops = tuple(
        StandingStopConfig(
            label=str(_req(s, "label", "measurement.outdoor.standing_stops")),
            azimuth_deg=_finite_float(_req(s, "azimuth_deg", "measurement.outdoor.standing_stops"), "standing_stops.azimuth_deg"),
            elevation_deg=_finite_float(_req(s, "elevation_deg", "measurement.outdoor.standing_stops"), "standing_stops.elevation_deg"),
            radius_cm=_pos_float(s.get("radius_cm", spin_r), "standing_stops.radius_cm"),
            target_height_m=_pos_float(s.get("target_height_m", listening.height_m), "standing_stops.target_height_m"),
        )
        for s in out_raw.get("standing_stops", [])
    )
    dist_raw = out_raw.get("distortion") or {}
    dist_cfg = DistortionCampaignConfig(
        enabled=bool(dist_raw.get("enabled", True)),
        radius_cm=_pos_float(dist_raw.get("radius_cm", 100.0), "measurement.outdoor.distortion.radius_cm"),
        spl_steps_db=tuple(_finite_float(x, "measurement.outdoor.distortion.spl_steps_db") for x in dist_raw.get("spl_steps_db", [-8.0, -3.0, 2.0, 6.0])),
    )
    left_az = tuple(_finite_float(a, "measurement.outdoor.left_verify_angles_deg") for a in out_raw.get("left_verify_angles_deg", [0, 30]))

    outdoor_meas = OutdoorMeasurementConfig(
        spin_radius_cm=spin_r,
        ref_height_cm=ref_h_cm,
        repeats=_pos_int(out_raw.get("repeats", 2), "measurement.outdoor.repeats"),
        default_main_db=_finite_float(out_raw.get("default_main_db", -20.0), "measurement.outdoor.default_main_db"),
        ground_plane=gp_cfg,
        nearfield_ways=nf_ways,
        horiz_angles_deg=horiz,
        flank_angles_deg=flanks,
        vert_stops=v_stops,
        standing_stops=st_stops,
        distortion=dist_cfg,
        left_verify_angles_deg=left_az,
        left_ground_plane=bool(out_raw.get("left_ground_plane", gp_cfg.enabled)),
    )
    measurement = MeasurementConfig(listening=listening, outdoor=outdoor_meas)

    # --- Room ---
    room_raw = _req(raw, "room", "root")
    seats_raw = _req(room_raw, "seats", "room")
    train_s = tuple(str(s) for s in _req(seats_raw, "train", "room.seats"))
    val_s = tuple(str(s) for s in seats_raw.get("validation", []))
    test_s = tuple(str(s) for s in seats_raw.get("test", []))
    primary_s = str(seats_raw.get("primary", train_s[0] if train_s else ""))
    if not train_s or primary_s not in train_s:
        raise ConfigError(f"room.seats.primary ({primary_s!r}) must be present in room.seats.train ({train_s})")
    seats_cfg = RoomSeatsConfig(
        primary=primary_s,
        train=train_s,
        validation=val_s,
        test=test_s,
        notes={str(k): str(v) for k, v in (seats_raw.get("notes") or {}).items()},
    )

    mb_raw = room_raw.get("mimo_bass") or {}
    m_band = mb_raw.get("band_hz", [25.0, 250.0])
    m_ap = mb_raw.get("allpass_band_hz", [35.0, 130.0])
    mimo_cfg = MimoBassConfig(
        enabled=bool(mb_raw.get("enabled", True)),
        band_hz=(_pos_float(m_band[0], "room.mimo_bass.band_hz[0]"), _pos_float(m_band[1], "room.mimo_bass.band_hz[1]")),
        allpass_band_hz=(_pos_float(m_ap[0], "room.mimo_bass.allpass_band_hz[0]"), _pos_float(m_ap[1], "room.mimo_bass.allpass_band_hz[1]")),
        max_allpass=_pos_int(mb_raw.get("max_allpass", 2), "room.mimo_bass.max_allpass", minimum=0),
        max_cuts=_pos_int(mb_raw.get("max_cuts", 4), "room.mimo_bass.max_cuts", minimum=0),
        max_cut_db=_pos_float(mb_raw.get("max_cut_db", 6.0), "room.mimo_bass.max_cut_db"),
        max_group_delay_ms=_pos_float(mb_raw.get("max_group_delay_ms", 28.0), "room.mimo_bass.max_group_delay_ms"),
        hf_image_hz=_pos_float(mb_raw.get("hf_image_hz", 300.0), "room.mimo_bass.hf_image_hz"),
        hf_phase_limit_deg=_pos_float(mb_raw.get("hf_phase_limit_deg", 15.0), "room.mimo_bass.hf_phase_limit_deg"),
    )

    be_raw = room_raw.get("boundary_eq") or {}
    b_band = be_raw.get("band_hz", [250.0, 600.0])
    bnd_cfg = BoundaryEqConfig(
        enabled=bool(be_raw.get("enabled", True)),
        band_hz=(_pos_float(b_band[0], "room.boundary_eq.band_hz[0]"), _pos_float(b_band[1], "room.boundary_eq.band_hz[1]")),
        max_cuts_per_side=_pos_int(be_raw.get("max_cuts_per_side", 2), "room.boundary_eq.max_cuts_per_side", minimum=0),
        max_cut_db=_pos_float(be_raw.get("max_cut_db", 5.0), "room.boundary_eq.max_cut_db"),
        max_lr_phase_deg=_pos_float(be_raw.get("max_lr_phase_deg", 15.0), "room.boundary_eq.max_lr_phase_deg"),
        max_lr_mag_diff_db=_pos_float(be_raw.get("max_lr_mag_diff_db", 2.5), "room.boundary_eq.max_lr_mag_diff_db"),
    )

    room = RoomConfig(
        rear_wall_cm=_pos_float(room_raw.get("rear_wall_cm", 30.0), "room.rear_wall_cm", allow_zero=True),
        side_wall_cm=_pos_float(room_raw.get("side_wall_cm", 50.0), "room.side_wall_cm", allow_zero=True),
        seats=seats_cfg,
        mimo_bass=mimo_cfg,
        boundary_eq=bnd_cfg,
    )

    # --- CamillaDSP ---
    cam_raw = _req(raw, "camilladsp", "root")
    pb_raw = _req(cam_raw, "playback", "camilladsp")
    pb_backend = str(_req(pb_raw, "backend", "camilladsp.playback"))
    if pb_backend not in VALID_CAMILLA_BACKENDS:
        raise ConfigError(f"camilladsp.playback.backend must be one of {VALID_CAMILLA_BACKENDS}, got {pb_backend!r}")
    pb_ch = _pos_int(_req(pb_raw, "channels", "camilladsp.playback"), "camilladsp.playback.channels", minimum=2)
    max_used_out = max(used_outputs)
    if max_used_out > pb_ch:
        raise ConfigError(f"Speaker output channel {max_used_out} exceeds camilladsp.playback.channels ({pb_ch})")
    playback_cfg = PlaybackBackendConfig(
        backend=pb_backend,
        device=str(_req(pb_raw, "device", "camilladsp.playback")),
        channels=pb_ch,
        format=None if pb_raw.get("format") in (None, "") else str(pb_raw["format"]),
        extra=dict(pb_raw.get("extra") or {}),
    )

    srcs_raw = _req(cam_raw, "sources", "camilladsp")
    if not isinstance(srcs_raw, dict) or not srcs_raw:
        raise ConfigError("camilladsp.sources must be a non-empty mapping")
    sources: dict[str, SourceConfig] = {}
    for sname, sbody in srcs_raw.items():
        sctx = f"camilladsp.sources.{sname}"
        sbk = str(_req(sbody, "backend", sctx))
        if sbk not in VALID_CAMILLA_BACKENDS:
            raise ConfigError(f"{sctx}.backend must be one of {VALID_CAMILLA_BACKENDS}, got {sbk!r}")
        sch = _pos_int(_req(sbody, "channels", sctx), f"{sctx}.channels", minimum=2)
        lr = _req(sbody, "lr_channels", sctx)
        if not isinstance(lr, list) or len(lr) != 2:
            raise ConfigError(f"{sctx}.lr_channels must be a 2-element list [L, R] (1-based)")
        lr_l = _pos_int(lr[0], f"{sctx}.lr_channels[0]")
        lr_r = _pos_int(lr[1], f"{sctx}.lr_channels[1]")
        if lr_l > sch or lr_r > sch or lr_l == lr_r:
            raise ConfigError(f"{sctx}.lr_channels ({lr}) must be distinct channels in 1..{sch}")
        sources[str(sname)] = SourceConfig(
            name=str(sname),
            backend=sbk,
            device=str(_req(sbody, "device", sctx)),
            channels=sch,
            lr_channels=(lr_l, lr_r),
            async_resampler=bool(sbody.get("async_resampler", False)),
            format=None if sbody.get("format") in (None, "") else str(sbody["format"]),
            capture_samplerate=(
                None if sbody.get("capture_samplerate") is None
                else _pos_int(sbody["capture_samplerate"], f"{sctx}.capture_samplerate", minimum=8000)
            ),
            extra=dict(sbody.get("extra") or {}),
        )

    pr_raw = cam_raw.get("presets") or {}
    lm_raw = pr_raw.get("loudness_match") or {}
    lm_method = str(lm_raw.get("method", "inroom_a_pink"))
    if lm_method not in VALID_LOUDNESS_METHODS:
        raise ConfigError(f"camilladsp.presets.loudness_match.method must be one of {VALID_LOUDNESS_METHODS}")
    safety_ref = str(pr_raw.get("safety_reference", next(iter(ref_levels))))
    if safety_ref not in ref_levels:
        raise ConfigError(f"camilladsp.presets.safety_reference {safety_ref!r} not in hardware.interface.reference_levels {list(ref_levels)}")
    max_l1_pct = _pos_float(pr_raw.get("max_l1_xmax_pct", 80.0), "camilladsp.presets.max_l1_xmax_pct")

    items_raw = pr_raw.get("items") or [
        {
            "key": "1",
            "tag": "reference",
            "description": "Primary seat reference preset",
            "mode": "fdw_reference",
        }
    ]
    preset_items: list[PresetItemConfig] = []
    seen_keys: set[str] = set()
    seen_tags: set[str] = set()
    for p_idx, pit in enumerate(items_raw):
        pctx = f"camilladsp.presets.items[{p_idx}]"
        pkey = str(_req(pit, "key", pctx)).strip().lower()
        ptag = str(_req(pit, "tag", pctx)).strip()
        if not pkey or len(pkey) != 1 or pkey in ("0", "q", "m", " "):
            raise ConfigError(f"{pctx}.key must be a single non-reserved character, got {pkey!r}")
        if pkey in seen_keys or ptag in seen_tags:
            raise ConfigError(f"{pctx}: duplicate preset key {pkey!r} or tag {ptag!r}")
        seen_keys.add(pkey)
        seen_tags.add(ptag)

        pmode = str(_req(pit, "mode", pctx))
        if pmode not in VALID_PRESET_MODES:
            raise ConfigError(f"{pctx}.mode must be one of {VALID_PRESET_MODES}, got {pmode!r}")

        t_raw = pit.get("target") or {}
        t_type = str(t_raw.get("type", "knee_shelf"))
        if t_type not in VALID_TARGET_TYPES:
            raise ConfigError(f"{pctx}.target.type must be one of {VALID_TARGET_TYPES}, got {t_type!r}")
        target_cfg = TargetCurveConfig(
            type=t_type,
            knee_hz=_pos_float(t_raw.get("knee_hz", 3000.0), f"{pctx}.target.knee_hz"),
            drop_20k_db=_finite_float(t_raw.get("drop_20k_db", -3.0), f"{pctx}.target.drop_20k_db"),
            bass_shelf_db=_finite_float(t_raw.get("bass_shelf_db", 3.5), f"{pctx}.target.bass_shelf_db"),
            shelf_hi_hz=_pos_float(t_raw.get("shelf_hi_hz", 240.0), f"{pctx}.target.shelf_hi_hz"),
            tilt_db_per_decade=_finite_float(t_raw.get("tilt_db_per_decade", -3.0), f"{pctx}.target.tilt_db_per_decade"),
        )

        sa_raw = pit.get("stereo_align") or {}
        ld_val = sa_raw.get("left_delay_ms", None)
        left_delay_ms = None if ld_val in (None, "auto") else _finite_float(ld_val, f"{pctx}.stereo_align.left_delay_ms")
        sa_cfg = StereoAlignConfig(
            enabled=bool(sa_raw.get("enabled", pmode == "fdw_reference")),
            left_delay_ms=left_delay_ms,
            direct_balance_ms=_pos_float(sa_raw.get("direct_balance_ms", 3.5), f"{pctx}.stereo_align.direct_balance_ms"),
        )

        ep_raw = pit.get("excess_phase") or {}
        ep_band = ep_raw.get("band_hz", [65.0, 4500.0])
        ep_cfg = ExcessPhaseConfig(
            enabled=bool(ep_raw.get("enabled", pmode == "fdw_reference")),
            band_hz=(_pos_float(ep_band[0], f"{pctx}.excess_phase.band_hz[0]"), _pos_float(ep_band[1], f"{pctx}.excess_phase.band_hz[1]")),
            max_deg=_pos_float(ep_raw.get("max_deg", 75.0), f"{pctx}.excess_phase.max_deg"),
        )

        p_seats = tuple(str(s) for s in pit.get("seats", seats_cfg.all_seats))
        veq = tuple(
            VoicingEqSection(
                type=str(v.get("type", "peaking")),
                freq_hz=_pos_float(_req(v, "freq_hz", f"{pctx}.voicing_eq"), f"{pctx}.voicing_eq.freq_hz"),
                gain_db=_finite_float(_req(v, "gain_db", f"{pctx}.voicing_eq"), f"{pctx}.voicing_eq.gain_db"),
                q=_pos_float(_req(v, "q", f"{pctx}.voicing_eq"), f"{pctx}.voicing_eq.q"),
            )
            for v in pit.get("voicing_eq", [])
        )

        preset_items.append(
            PresetItemConfig(
                key=pkey,
                tag=ptag,
                description=str(pit.get("description", ptag)),
                mode=pmode,
                target=target_cfg,
                stereo_align=sa_cfg,
                excess_phase=ep_cfg,
                seats=p_seats,
                voicing_eq=veq,
                linearize_anechoic_phase=bool(pit.get("linearize_anechoic_phase", False)),
            )
        )

    anchor = str(lm_raw.get("anchor", preset_items[0].tag))
    if anchor not in seen_tags:
        raise ConfigError(f"camilladsp.presets.loudness_match.anchor {anchor!r} not found in preset tags {sorted(seen_tags)}")
    lm_cfg = LoudnessMatchConfig(
        method=lm_method,
        anchor=anchor,
        max_delta_db=_pos_float(lm_raw.get("max_delta_db", 0.05), "camilladsp.presets.loudness_match.max_delta_db"),
    )
    presets_cfg = PresetsConfig(
        loudness_match=lm_cfg,
        safety_reference=safety_ref,
        max_l1_xmax_pct=max_l1_pct,
        items=tuple(preset_items),
    )

    camilladsp = CamillaConfig(
        binary=str(cam_raw.get("binary", "camilladsp")),
        chunksize=_pos_int(cam_raw.get("chunksize", 1024), "camilladsp.chunksize", minimum=64),
        playback=playback_cfg,
        sources=sources,
        presets=presets_cfg,
    )

    return SpeakerConfig(
        project=project,
        hardware=hardware,
        ways=tuple(ways_final),
        crossover=crossover,
        measurement=measurement,
        room=room,
        camilladsp=camilladsp,
        source_path=source_path.resolve() if source_path is not None else None,
    )


def load_config(path: str | Path) -> SpeakerConfig:
    """Read and strictly validate a `speaker.yaml` file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Speaker configuration not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    return parse_config(raw, source_path=p)
