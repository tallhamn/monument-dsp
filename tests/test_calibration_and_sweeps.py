"""Unit tests for calibration curves, loopback timing, linear deconvolution, and commissioning."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from monument_dsp import calibration, commission, load_config, physics, sweeps

REPO_ROOT = Path(__file__).resolve().parents[1]
TWO_WAY_YAML = REPO_ROOT / "examples" / "2way-starter" / "speaker.yaml"


def test_calibration_file_roundtrip_and_combine(tmp_path: Path):
    cal_a = tmp_path / "mic.txt"
    cal_a.write_text("# comment\n20.0 -1.0\n1000.0 0.0\n20000.0 +2.0\n", encoding="utf-8")
    cal_b = tmp_path / "wind.txt"
    cal_b.write_text("20.0 0.0\n1000.0 0.0\n10000.0 -1.5\n", encoding="utf-8")

    fa, dba = calibration.load_calibration_curve(cal_a)
    fb, dbb = calibration.load_calibration_curve(cal_b)
    fc, dbc = calibration.combine_cal_curves((fa, dba), (fb, dbb))
    assert float(np.interp(1000.0, fc, dbc)) == pytest.approx(0.0, abs=1e-6)

    hz = np.array([10.0, 20.0, 1000.0, 20000.0, 25000.0])
    h = np.ones_like(hz, dtype=complex)
    corr = calibration.apply_cal_curve(hz, h, fa, dba)
    # Flat edge hold: 10 Hz gets 20 Hz (-1 dB -> +1 dB compensation); 25 kHz gets 20 kHz (+2 dB -> -2 dB)
    assert 20.0 * np.log10(abs(corr[0])) == pytest.approx(+1.0, abs=1e-4)
    assert 20.0 * np.log10(abs(corr[2])) == pytest.approx(0.0, abs=1e-4)
    assert 20.0 * np.log10(abs(corr[4])) == pytest.approx(-2.0, abs=1e-4)


def test_loopback_offset_and_deconvolution_flat_channel():
    cfg = load_config(TWO_WAY_YAML)
    fs = cfg.sample_rate
    sw, meta = physics.synthesize_sweep(cfg, "WF", main_db=-20.0)

    true_lag = 147
    acoustic_delay = 220
    lb = np.roll(sw * 0.25, true_lag)
    lb[:true_lag] = 0.0
    mic = np.roll(sw * 0.12, true_lag + acoustic_delay)
    mic[: true_lag + acoustic_delay] = 0.0

    tm = sweeps.measure_loopback_offset(lb, sw * 0.25, converter_delay_samples=0.0)
    assert tm["correlation"] > 0.999
    assert tm["measured_lag_samples"] == pytest.approx(float(true_lag), abs=0.05)

    dec = sweeps.deconvolve_linear(
        mic,
        sw,
        sweep_hz=tuple(meta["sweep_hz"]),
        origin_samples=tm["total_origin_samples"],
        lead_s=meta["lead_s"],
        fs=fs,
    )
    arr = sweeps.find_direct_arrival_index(dec["ir"], search_start=0, search_ms=40.0, fs=fs)
    assert abs(arr - acoustic_delay) <= 1

    hz = np.geomspace(180.0, 4000.0, 60)
    h_gate = sweeps.gate_impulse_response(dec["ir"], hz, direct_idx=arr, pre_ms=5.0, post_ms=15.0, fs=fs)
    mag_db = 20.0 * np.log10(np.abs(h_gate))
    assert float(np.std(mag_db)) < 0.08


def test_commission_helpers_and_fixed_stage(tmp_path: Path):
    cfg = load_config(TWO_WAY_YAML)
    v_exp = commission.expected_voltmeter_vrms(cfg, "WF", main_db=-20.0, tone_dbfs=-20.0)
    inf = commission.infer_amp_gain_db(cfg, "WF", v_exp["expected_terminal_vrms"], main_db=-20.0, tone_dbfs=-20.0)
    assert inf["inferred_amp_gain_db"] == pytest.approx(cfg.hardware.amplifier.gain_db, abs=0.01)

    pilot = commission.cable_pilot_wave(cfg, "TW", peak_dbfs=-30.0, seconds=1.0)
    assert float(np.max(np.abs(pilot))) <= 0.1

    stage_rep = commission.build_fixed_stage(cfg, tmp_path / "fixed", mode="simulation", taps=4097)
    assert stage_rep["playback_authorized"] is False
    banks, meta = commission.validate_fixed_stage(cfg, tmp_path / "fixed", "simulation")
    assert set(banks.keys()) == {"left", "right"}
    assert meta["taps"] == 4097

    lb_rep = commission.run_loopback_check(cfg, repeats=3, simulate=True)
    assert lb_rep["passed"] is True
    assert lb_rep["lag_span_samples"] < 0.05
