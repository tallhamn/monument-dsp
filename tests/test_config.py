"""Unit tests for speaker.yaml schema validation, physics, and safety invariants."""
from __future__ import annotations

import copy
from pathlib import Path
import pytest
import yaml

from monument_dsp import ConfigError, load_config, physics
from monument_dsp.config import parse_config

REPO_ROOT = Path(__file__).resolve().parents[1]
M1_YAML = REPO_ROOT / "examples" / "monument-one" / "speaker.yaml"
TWO_WAY_YAML = REPO_ROOT / "examples" / "2way-starter" / "speaker.yaml"


def test_load_example_configs():
    cfg4 = load_config(M1_YAML)
    assert cfg4.n_ways == 4
    assert cfg4.way_ids == ("W", "10", "5", "T")
    assert cfg4.sample_rate == 48000
    assert cfg4.reference_way_index == 2
    assert cfg4.outputs_for_side("left") == {"W": 1, "10": 3, "5": 5, "T": 7}
    assert cfg4.outputs_for_side("right") == {"W": 2, "10": 4, "5": 6, "T": 8}

    cfg2 = load_config(TWO_WAY_YAML)
    assert cfg2.n_ways == 2
    assert cfg2.way_ids == ("WF", "TW")
    assert cfg2.hardware.loopback.mode == "analog"
    assert cfg2.camilladsp.playback.backend == "Alsa"
    assert cfg2.reference_way_index == 0


def test_parse_1way_and_3way_configs():
    raw2 = yaml.safe_load(TWO_WAY_YAML.read_text(encoding="utf-8"))

    # 1-way fullrange
    raw1 = copy.deepcopy(raw2)
    raw1["ways"] = [raw1["ways"][0]]
    raw1["ways"][0]["role"] = "fullrange"
    raw1["crossover"]["transitions"] = []
    raw1["measurement"]["outdoor"]["ground_plane"]["ways"] = ["WF"]
    cfg1 = parse_config(raw1)
    assert cfg1.n_ways == 1
    assert cfg1.crossover.transitions == ()

    # 3-way with per-way amp gain override and series wiring
    raw3 = copy.deepcopy(raw2)
    mid = copy.deepcopy(raw2["ways"][0])
    mid["id"] = "MID"
    mid["role"] = "midrange"
    mid["height_m"] = 0.94
    mid["outputs"] = {"left": 3, "right": 4}
    mid["amp_gain_db"] = 20.0
    mid["sweep"]["start_hz"] = 180.0
    mid["sweep"]["end_hz"] = 6000.0
    raw3["ways"][1]["outputs"] = {"left": 5, "right": 6}
    raw3["hardware"]["interface"]["output_channels"] = 8
    raw3["hardware"]["loopback"]["output_channel"] = 7
    raw3["camilladsp"]["playback"]["channels"] = 8
    raw3["ways"] = [raw3["ways"][0], mid, raw3["ways"][1]]
    raw3["ways"][0]["driver"]["count"] = 2
    raw3["ways"][0]["driver"]["wiring"] = "series"
    raw3["crossover"]["transitions"] = [
        {"between": ["WF", "MID"], "phase": "minimum", "grid_hz": [220.0, 280.0], "orders": [4]},
        {"between": ["MID", "TW"], "phase": "linear", "grid_hz": [2200.0, 2600.0], "orders": [4, 6]},
    ]
    cfg3 = parse_config(raw3)
    assert cfg3.n_ways == 3
    assert cfg3.amp_gain_db_for("MID") == pytest.approx(20.0)
    assert cfg3.amp_gain_db_for("TW") == pytest.approx(26.0)


def test_validation_rejects_channel_collisions_and_invalid_schema():
    raw = yaml.safe_load(TWO_WAY_YAML.read_text(encoding="utf-8"))

    # Duplicate output channel
    bad_dup = copy.deepcopy(raw)
    bad_dup["ways"][1]["outputs"]["left"] = 1
    with pytest.raises(ConfigError, match="assigned twice"):
        parse_config(bad_dup)

    # Loopback output collides with speaker output
    bad_lb = copy.deepcopy(raw)
    bad_lb["hardware"]["loopback"]["output_channel"] = 2
    with pytest.raises(ConfigError, match="collides"):
        parse_config(bad_lb)

    # Mic input collides with loopback input
    bad_mic = copy.deepcopy(raw)
    bad_mic["hardware"]["loopback"]["input_channel"] = 1
    with pytest.raises(ConfigError, match="differ from hardware.microphone"):
        parse_config(bad_mic)

    # Wrong transitions length
    bad_tr = copy.deepcopy(raw)
    bad_tr["crossover"]["transitions"] = []
    with pytest.raises(ConfigError, match="len\\(ways\\)-1"):
        parse_config(bad_tr)

    # Reserved preset key '0' or 'q'
    bad_key = copy.deepcopy(raw)
    bad_key["camilladsp"]["presets"]["items"][0]["key"] = "0"
    with pytest.raises(ConfigError, match="non-reserved"):
        parse_config(bad_key)

    # Primary seat not in train seats
    bad_seat = copy.deepcopy(raw)
    bad_seat["room"]["seats"]["primary"] = "sofa-edge"
    with pytest.raises(ConfigError, match="room.seats.primary"):
        parse_config(bad_seat)


def test_physics_wiring_sensitivity_and_safe_sweep_caps():
    cfg4 = load_config(M1_YAML)
    w_drv = cfg4.way("W").driver
    t_drv = cfg4.way("T").driver

    # Parallel 2x drivers gain +6.02 dB at 2.83 Vrms
    assert physics.effective_sensitivity_db_2v83(w_drv) == pytest.approx(w_drv.sensitivity_db_2v83 + 6.0206, abs=0.01)
    assert physics.cone_voltage_scale(w_drv) == 1.0

    # Sweep synthesis strictly obeys digital, voltage, excursion, and thermal caps
    for wid in cfg4.way_ids:
        sw, meta = physics.synthesize_sweep(cfg4, wid, main_db=-20.0)
        assert sw.dtype.name == "float32"
        assert float(abs(sw).max()) <= 0.90
        assert meta["estimated_v_peak"] <= cfg4.way(wid).sweep.max_v_peak + 1e-2
        assert meta["modeled_excursion_mm"] <= cfg4.way(wid).sweep.max_xmax_fraction * cfg4.way(wid).driver.xmax_one_way_mm + 1e-2
        assert meta["modeled_excursion_mm"] > 0.0

    # Tweeter high-pass sweep suppresses low-frequency content strongly
    sw_t, _ = physics.synthesize_sweep(cfg4, "T", main_db=-10.0)
    assert t_drv.xmax_one_way_mm == 0.5
    assert float(abs(sw_t).max()) < 0.895
