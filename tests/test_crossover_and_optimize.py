"""Unit tests for generalized N-way crossover math (1..4 ways), cavity notch, pre-EQ & routing guard."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from monument_dsp import crossover, load_config, optimize

REPO_ROOT = Path(__file__).resolve().parents[1]
M1_YAML = REPO_ROOT / "examples" / "monument-one" / "speaker.yaml"
TWO_WAY_YAML = REPO_ROOT / "examples" / "2way-starter" / "speaker.yaml"


@pytest.mark.parametrize("n_ways,freqs,orders,phases,mode", [
    (1, (), (), (), "linear"),
    (2, (2000.0,), (4,), ("linear",), "linear"),
    (2, (2000.0,), (4,), ("minimum",), "minimum"),
    (3, (250.0, 2200.0), (4, 6), ("minimum", "linear"), "mixed"),
    (4, (110.0, 540.0, 2050.0), (4, 6, 4), ("minimum", "linear", "linear"), "mixed"),
    (4, (110.0, 540.0, 2050.0), (4, 6, 4), ("linear", "linear", "linear"), "linear"),
])
def test_n_way_crossover_unity_magnitude_and_zero_relative_phase(n_ways, freqs, orders, phases, mode):
    hz = np.geomspace(20.0, 20000.0, 400)
    des = crossover.CrossoverDesign(
        way_ids=tuple(f"W{i}" for i in range(n_ways)),
        transition_freqs_hz=freqs,
        transition_orders=orders,
        transition_phases=phases,
        phase_mode=mode,
        subsonic_hz=0.0,
        taps=8193,
        fs=48000,
    )
    B = crossover.analytic_branch_spectra(hz, des)
    assert B.shape == (n_ways, len(hz))
    tot = np.sum(B, axis=0)
    assert float(np.max(np.abs(np.abs(tot) - 1.0))) < 1e-10

    # Every adjacent pair has 0 deg relative phase at its crossover frequency
    for k, fc in enumerate(freqs):
        idx = int(np.argmin(np.abs(hz - fc)))
        rel_deg = abs(float(np.angle(B[k, idx] * np.conj(B[k + 1, idx]), deg=True)))
        assert rel_deg < 1e-6


def test_mixed_mode_zero_bass_preringing_and_cavity_notch():
    des = crossover.CrossoverDesign(
        way_ids=("W", "10", "5", "T"),
        transition_freqs_hz=(110.0, 540.0, 2050.0),
        transition_orders=(4, 6, 4),
        transition_phases=("minimum", "linear", "linear"),
        phase_mode="mixed",
        subsonic_hz=28.0,
        subsonic_order=2,
        taps=16385,
        fs=48000,
    )
    taps, meta = crossover.design_crossover_bank(des)
    orig = meta["origin"]
    # Minimum-phase woofer branch has essentially zero energy > 5 ms ahead of origin
    pre_cut = max(0, orig - int(0.005 * 48000))
    w_pre_ratio = float(np.max(np.abs(taps[0, :pre_cut]))) / max(float(np.max(np.abs(taps[0]))), 1e-12)
    assert 20.0 * np.log10(max(w_pre_ratio, 1e-15)) < -70.0

    # Cavity notch detector locates injected W-frame peak accurately
    hz = np.geomspace(20.0, 20000.0, 240)
    sos_peak = crossover.peaking_biquad_sos(215.0, +12.0, 4.0, fs=48000)
    from scipy import signal
    _, h_pk = signal.sosfreqz(sos_peak, worN=hz, fs=48000)
    notch = crossover.detect_cavity_notch(hz, h_pk, search_band=(130.0, 290.0))
    assert notch["found"] is True
    assert abs(notch["frequency_hz"] - 215.0) < 12.0
    assert notch["gain_db"] < -8.0


def test_routing_safety_guard_rejects_swapped_woofer_and_tweeter(tmp_path: Path):
    cfg = load_config(TWO_WAY_YAML)
    des = crossover.CrossoverDesign(
        way_ids=cfg.way_ids,
        transition_freqs_hz=(2000.0,),
        transition_orders=(4,),
        transition_phases=("linear",),
        phase_mode="linear",
        subsonic_hz=32.0,
        subsonic_order=4,
        taps=8193,
        fs=cfg.sample_rate,
    )
    taps, meta = crossover.design_crossover_bank(des)
    exp_dir = tmp_path / "xo"
    crossover.export_crossover_bundle(
        cfg,
        exp_dir,
        taps,
        taps,
        meta=dict(crossover=dict(transition_freqs_hz=[2000.0], phase_mode="linear"), fir_meta=meta),
        camilla_bin=None,
    )

    # Valid bank passes
    chk = crossover.validate_crossover_bank_filters(cfg, exp_dir, "right", [taps[0], taps[1]])
    assert chk["routing_ok"] is True

    # Swapping WF and TW must immediately raise ValueError (never send bass to tweeter!)
    with pytest.raises(ValueError, match="failed LF|failed HF|band-routing"):
        crossover.validate_crossover_bank_filters(cfg, exp_dir, "right", [taps[1], taps[0]])

    # Even without design.json hash, frequency-domain guard rejects swapped filters!
    (exp_dir / "design.json").unlink()
    with pytest.raises(ValueError, match="failed LF|failed HF|band-routing"):
        crossover.validate_crossover_bank_filters(cfg, exp_dir, "right", [taps[1], taps[0]])


def test_exported_bank_headroom_audit_both_2way_and_4way():
    for path in (TWO_WAY_YAML, M1_YAML):
        cfg = load_config(path)
        tr_f = tuple(float(np.median(tr.grid_hz)) for tr in cfg.crossover.transitions)
        tr_o = tuple(tr.orders[0] for tr in cfg.crossover.transitions)
        tr_p = tuple(tr.phase for tr in cfg.crossover.transitions)
        des = crossover.CrossoverDesign(
            way_ids=cfg.way_ids,
            transition_freqs_hz=tr_f,
            transition_orders=tr_o,
            transition_phases=tr_p,
            phase_mode=cfg.crossover.phase_mode,
            subsonic_hz=cfg.crossover.subsonic.hz,
            subsonic_order=cfg.crossover.subsonic.order,
            taps=8193,
            fs=cfg.sample_rate,
        )
        taps, meta = crossover.design_crossover_bank(des)
        hr = optimize.evaluate_exported_bank_headroom(cfg, taps, taps, fir_origin=meta["origin"])
        assert set(hr["per_way_fir_peaks"].keys()) == set(cfg.way_ids)
        assert cfg.camilladsp.presets.safety_reference in hr["by_reference_level"]
