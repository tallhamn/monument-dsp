"""Unit tests for Farina THD, multitone IMD, ground-plane splicing, parallax & Spinorama."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from monument_dsp import distortion, load_config, physics, spinorama

REPO_ROOT = Path(__file__).resolve().parents[1]
M1_YAML = REPO_ROOT / "examples" / "monument-one" / "speaker.yaml"


def test_farina_thd_and_multitone_imd():
    cfg = load_config(M1_YAML)
    fs = cfg.sample_rate
    sw, meta = physics.synthesize_sweep(cfg, "T", main_db=-20.0)
    # Inject known 2nd-harmonic nonlinearity normalized by peak amplitude (exact 1.50% H2)
    x = sw.astype(float)
    pk = float(np.max(np.abs(x)))
    y = x + 0.03 * (x ** 2) / pk
    thd = distortion.extract_farina_thd(
        y,
        sw,
        sweep_hz=tuple(meta["sweep_hz"]),
        seconds=meta["seconds"],
        lead_s=meta["lead_s"],
        origin_samples=0.0,
        fs=fs,
    )
    m = (thd["hz"] >= 2000.0) & (thd["hz"] <= 6000.0)
    assert float(np.median(thd["thd_pct"][m])) == pytest.approx(1.5, abs=0.15)

    mt, mt_meta = distortion.safe_multitone_stimulus(cfg, "5", main_db=-20.0, target_spl_db=84.0)
    mt_f = mt.astype(float)
    mt_pk = float(np.max(np.abs(mt_f)))
    res_clean = distortion.analyze_multitone(mt_f, mt_meta)
    assert res_clean["td_pct"] < 0.05
    res_dist = distortion.analyze_multitone(mt_f + 0.08 * (mt_f ** 3) / (mt_pk ** 2), mt_meta)
    assert res_dist["td_pct"] > 0.5


def test_ground_plane_splice_and_parallax():
    hz = np.geomspace(20.0, 20000.0, 240)
    # Ground plane +6 dB (factor 2) with 1 ms lead relative to elevated
    dt = -0.001
    h_true = 1.0 / (1.0 + (30.0 / hz) ** 2)
    h_gp = 2.0 * h_true * np.exp(-2j * np.pi * hz * dt)
    h_el = h_true.copy()

    spl = spinorama.splice_ground_plane(
        hz,
        h_el,
        h_gp,
        stable_el=(hz >= 100.0),
        stable_gp=(hz <= 400.0),
        overlap_hz=(140.0, 260.0),
        splice_hz=(150.0, 240.0),
    )
    assert spl["coherence"] > 0.999
    assert spl["gain_db"] == pytest.approx(-6.0206, abs=0.05)
    err_db = np.max(np.abs(20.0 * np.log10(np.abs(spl["spliced"]) / np.abs(h_true))))
    assert err_db < 0.05

    # Parallax projection shifts time-of-flight accurately between heights
    h_drivers = np.ones((2, len(hz)), dtype=complex)
    proj = spinorama.project_parallax(
        hz,
        h_drivers,
        driver_heights_m=[0.33, 1.02],
        measured_radius_m=1.75,
        measured_height_m=1.02,
        target_radius_m=3.5,
        target_height_m=1.02,
    )
    assert proj["responses"].shape == h_drivers.shape
    assert np.allclose(np.abs(proj["responses"][1]), 1.0, atol=1e-6)
    assert not np.allclose(np.angle(proj["responses"][0]), 0.0)


def test_spinorama_and_olive_preference_score():
    hz = np.geomspace(20.0, 20000.0, 240)
    h_ang = np.array([-60, -30, 0, 15, 30, 45, 60, 75, 90, 120, 150, 180], dtype=float)
    v_ang = np.array([-20, -10, 0, 10, 20], dtype=float)

    # Smooth flat speaker with gentle high-frequency narrowing
    h_resp = np.zeros((len(h_ang), len(hz)), dtype=complex)
    for i, a in enumerate(h_ang):
        roll = 1.0 / (1.0 + ((abs(a) / 180.0) * (hz / 6000.0)) ** 2)
        h_resp[i] = roll * (hz / np.sqrt(hz ** 2 + 30.0 ** 2))
    v_resp = np.zeros((len(v_ang), len(hz)), dtype=complex)
    for i, a in enumerate(v_ang):
        roll = 1.0 / (1.0 + ((abs(a) / 90.0) * (hz / 8000.0)) ** 2)
        v_resp[i] = roll * (hz / np.sqrt(hz ** 2 + 30.0 ** 2))

    sp = spinorama.spinorama(hz, h_ang, h_resp, v_ang, v_resp)
    olive = spinorama.olive_preference_score(sp)
    assert olive["lfx_hz"] < 45.0
    assert olive["nbd_on_db"] < 0.5
    assert olive["preference_score"] > 5.0
