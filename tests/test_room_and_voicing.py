"""Unit tests for MIMO bass all-pass + cuts, boundary EQ, voicing targets & A-pink loudness."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from scipy import fft as sp_fft

from monument_dsp import indoor, room_mimo, voicing
from monument_dsp.config import MimoBassConfig, TargetCurveConfig, VoicingEqSection

REPO_ROOT = Path(__file__).resolve().parents[1]
M1_YAML = REPO_ROOT / "examples" / "monument-one" / "speaker.yaml"


def test_mimo_allpass_recovers_coherent_bass_dip_without_hf_phase_violation():
    fs = 48000
    hz = np.arange(24.0, 260.0, 0.5)
    # Synthesize 3 training seats + 2 holdout seats with a coherent L-R phase cancellation around 70 Hz
    ap_true = room_mimo.AllPass(72.0, 1.8, sample_rate=fs)
    rng = np.random.default_rng(42)

    def _make_seats(n_seats: int) -> np.ndarray:
        arr = np.ones((n_seats, 2, len(hz)), dtype=complex)
        for s in range(n_seats):
            delay_l = 0.0004 * rng.normal()
            delay_r = 0.0004 * rng.normal()
            arr[s, 0] = np.exp(-2j * np.pi * hz * delay_l)
            # Right speaker suffers opposite phase swing near 72 Hz -> deep coherent cancellation!
            arr[s, 1] = np.conj(ap_true.response(hz, fs=fs)) * np.exp(-2j * np.pi * hz * delay_r)
        return arr

    h_train = _make_seats(3)
    h_test = _make_seats(2)
    mimo_cfg = MimoBassConfig(band_hz=(25.0, 250.0), allpass_band_hz=(35.0, 130.0))

    sol, summary = room_mimo.mimo_fit(hz, h_train, mimo_cfg=mimo_cfg, sample_rate=fs)
    val = room_mimo.validate_mimo(sol, mimo_cfg=mimo_cfg, sample_rate=fs)
    assert val["valid"] is True
    assert val["max_gain_db"] <= 1e-4
    assert val["hf_stereo_phase_diff_deg"] <= mimo_cfg.hf_phase_limit_deg
    assert summary["final_coh_cancellation_rms_db"] < summary["baseline_coh_cancellation_rms_db"]

    ev = room_mimo.evaluate_mimo(sol, hz, h_test, mimo_cfg=mimo_cfg, sample_rate=fs)
    assert ev["final_coh_cancellation_rms_db"] < ev["baseline_coh_cancellation_rms_db"]
    biquads = room_mimo.export_camilla_biquads(sol, sample_rate=fs)
    assert isinstance(biquads, dict)


def test_boundary_cuts_tame_near_wall_peak_and_protect_primary():
    fs = 48000
    hz = np.arange(120.0, 1250.0, 1.0)
    from monument_dsp.crossover import peaking_biquad_sos
    from scipy import signal

    sos_bump = peaking_biquad_sos(420.0, +4.5, 2.2, fs=fs)
    _, h_bump = signal.sosfreqz(sos_bump, worN=hz, fs=fs)

    h_train = np.tile(h_bump[None, None, :], (3, 2, 1))
    h_hold = np.tile(h_bump[None, None, :], (2, 2, 1))
    res = indoor.fit_boundary_cuts(hz, h_train, h_hold, sample_rate=fs, center_train_index=0)
    assert len(res["cuts"]["left"]) >= 1
    assert len(res["cuts"]["right"]) >= 1
    assert res["report"]["left"]["peak_after_db"] < res["report"]["left"]["peak_before_db"]
    assert res["report"]["hf_stereo_phase_diff_deg"] <= 15.0


def test_voicing_targets_sections_and_a_weighting():
    hz = np.geomspace(20.0, 20000.0, 400)
    t_knee = voicing.target_curve_db(hz, TargetCurveConfig(type="knee_shelf", knee_hz=3000.0, drop_20k_db=-3.0, bass_shelf_db=3.5))
    assert float(np.interp(40.0, hz, t_knee)) == pytest.approx(3.5, abs=0.2)
    assert float(np.interp(1000.0, hz, t_knee)) == pytest.approx(0.0, abs=0.2)
    assert float(np.interp(20000.0, hz, t_knee)) == pytest.approx(-3.0, abs=0.35)

    t_harman = voicing.target_curve_db(hz, TargetCurveConfig(type="harman_tilt", tilt_db_per_decade=-3.0, bass_shelf_db=0.0))
    assert float(np.interp(1000.0, hz, t_harman)) == pytest.approx(0.0, abs=0.05)
    assert float(np.interp(10000.0, hz, t_harman)) == pytest.approx(-3.0, abs=0.05)

    t_flat = voicing.target_curve_db(hz, TargetCurveConfig(type="flat"))
    assert np.allclose(t_flat, 0.0)

    # Voicing EQ peaking boost
    sec = (VoicingEqSection(type="peaking", freq_hz=2000.0, gain_db=1.5, q=0.75),)
    v_db = voicing.voicing_eq_response_db(hz, sec, fs=48000)
    assert float(np.interp(2000.0, hz, v_db)) == pytest.approx(1.5, abs=0.02)

    # A-weighting power equals 1.0 at 1 kHz and rolls off below 100 Hz
    aw = voicing.a_weighting_power(np.array([50.0, 1000.0, 10000.0]))
    assert aw[1] == pytest.approx(1.0, abs=1e-6)
    assert aw[0] < 0.01

    # Spectral filter application works on arbitrary N ways
    bank = np.zeros((3, 1025), dtype=float)
    bank[:, 512] = 1.0
    nfft = 4096
    f_fft = sp_fft.rfftfreq(nfft, 1.0 / 48000.0)
    H_v = voicing.voicing_eq_minimum_phase_rfft(f_fft, sec, 48000)
    out = voicing.apply_spectral_filter_to_bank(bank, H_v, taps=1025)
    assert out.shape == (3, 1025)
    assert np.all(np.isfinite(out))
