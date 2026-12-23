"""Full synthetic end-to-end pipeline test for the 4-way Monument One dipole reference build."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from scipy import signal

from monument_dsp import bundler, indoor, load_config, outdoor, presets, report
from monument_dsp.capture import SimulationLoopbackEngine
from monument_dsp.crossover import peaking_biquad_sos
from monument_dsp.room_mimo import AllPass

REPO_ROOT = Path(__file__).resolve().parents[1]
M1_YAML = REPO_ROOT / "examples" / "monument-one" / "speaker.yaml"


def _make_synthetic_4way_indoor_engine(cfg, *, left_extra_delay_samples: int = 36, seat_seed: int = 0):
    fs = cfg.sample_rate
    rng = np.random.default_rng(200 + seat_seed)
    n_ir = int(0.45 * fs)
    base_ir = np.zeros(n_ir, dtype=float)
    base_ir[200] = 0.26
    base_ir[480] = 0.05
    base_ir[980] = -0.025

    sos_bnd = peaking_biquad_sos(450.0, +4.0, 2.4, fs=fs)
    ap_asym = AllPass(68.0, 1.6, sample_rate=fs).sos(fs=fs)

    ir_map = {}
    band_defs = [
        (24.0, 220.0),      # W
        (65.0, 1100.0),     # 10
        (200.0, 4800.0),    # 5
        (1300.0, None),     # T
    ]
    for side in ("left", "right"):
        out_map = cfg.outputs_for_side(side)
        extra_d = left_extra_delay_samples if side == "left" else 0
        for wi, way in enumerate(cfg.ways):
            h = np.roll(base_ir, extra_d + int(rng.integers(-1, 2)))
            h[: max(0, extra_d)] = 0.0
            h = signal.sosfilt(sos_bnd, h)
            if side == "right":
                h = signal.sosfilt(ap_asym, h)
            lo_hz, hi_hz = band_defs[wi]
            h = signal.sosfilt(signal.butter(2, lo_hz, btype="highpass", fs=fs, output="sos"), h)
            if hi_hz is not None:
                h = signal.sosfilt(signal.butter(2, hi_hz, btype="lowpass", fs=fs, output="sos"), h)
            ir_map[out_map[way.id]] = h
    return SimulationLoopbackEngine(cfg, channel_irs=ir_map, loopback_lag_samples=48, noise_std=2e-6, seed=seat_seed)


def test_full_e2e_4way_monument_one_pipeline(tmp_path: Path):
    cfg = load_config(M1_YAML)
    cam_bin = os.environ.get("CAMILLADSP_BIN")
    has_cam = bool(cam_bin and Path(cam_bin).is_file())

    # 1) Full synthetic 4-way outdoor Spinorama + cavity notch + mixed-phase crossover design
    out_sim = tmp_path / "m1-outdoor"
    sim_res = outdoor.simulate_outdoor_pipeline(cfg, out_sim, seed=7, taps=8193, phase_mode="mixed")
    assert sim_res["archive_verify"]["passed"] is True
    assert sim_res["sum_verify_right"]["passed"] is True
    assert len(sim_res["design"]["crossover"]["transition_freqs_hz"]) == 3
    assert "W" in sim_res["design"]["cavity_notches"]

    # 2) Pure-SVG & HTML visual report
    rep = report.generate_visual_report(cfg, out_sim / "session", out_sim / "design")
    assert Path(rep["report_html"]).is_file()
    assert rep["olive_preference_score"] > 3.0

    # 3) Windscreen calibration (stationary ON vs OFF on top 2 ways: 5" + T)
    wcal_dir = tmp_path / "wcal"
    fs = cfg.sample_rate
    n_w = int(0.1 * fs)
    ir_bare = np.zeros(n_w, dtype=float)
    ir_bare[140] = 0.30
    sos_foam = peaking_biquad_sos(12000.0, -1.8, 1.0, fs=fs)
    ir_foam = signal.sosfilt(sos_foam, ir_bare)
    r_outs = cfg.outputs_for_side("right")
    eng_on = SimulationLoopbackEngine(cfg, channel_irs={r_outs["5"]: ir_foam, r_outs["T"]: ir_foam}, loopback_lag_samples=48, noise_std=1e-6)
    eng_off = SimulationLoopbackEngine(cfg, channel_irs={r_outs["5"]: ir_bare, r_outs["T"]: ir_bare}, loopback_lag_samples=48, noise_std=1e-6)
    indoor.run_windscreen_cal(cfg, wcal_dir, stage="on", confirm=True, repeats=2, engine_factory=lambda _c: eng_on, live_fsync=False)
    w_res = indoor.run_windscreen_cal(cfg, wcal_dir, stage="off", confirm=True, repeats=2, engine_factory=lambda _c: eng_off, live_fsync=False)
    assert w_res["fit"]["passed"] is True
    assert (wcal_dir / "windscreen-cal.txt").is_file()

    # 4) Center-ways + 7-seat indoor capture + verify-center + MIMO room EQ
    indoor_dir = tmp_path / "indoor"
    eng_center = _make_synthetic_4way_indoor_engine(cfg, left_extra_delay_samples=36, seat_seed=1)
    cw = indoor.run_center_ways_check(
        cfg, indoor_dir / "center-ways", confirm=True, repeats=2, engine_factory=lambda _c: eng_center, live_fsync=False
    )
    assert cw["sides"]["left"]["passed"] is True and cw["sides"]["right"]["passed"] is True

    for idx_s, seat in enumerate(cfg.room.seats.all_seats):
        eng_s = eng_center if seat == cfg.room.seats.primary else _make_synthetic_4way_indoor_engine(cfg, left_extra_delay_samples=20, seat_seed=20 + idx_s)
        in_sess = indoor.run_indoor_capture(
            cfg,
            indoor_dir / "session",
            out_sim / "design",
            only_seat=seat,
            confirm_seat=seat,
            repeats=2,
            engine_factory=lambda _c, e=eng_s: e,
            live_fsync=False,
        )
        assert seat in in_sess["completed"]

    vc = indoor.verify_assembled_center(cfg, indoor_dir / "center-ways", indoor_dir / "session")
    assert vc["passed"] is True
    assert len(vc["sides"]["right"]["bands"]) == 4

    rq = indoor.fit_room_from_session(cfg, indoor_dir / "session", indoor_dir / "room-eq", require_independent_test=True)
    assert rq["playback_authorized"] is False
    assert rq["independent_test_passed"] is True

    # 5) All 4 loudness-matched presets (reference, full-room, vocal-ref, vocal-room) + CamillaDSP 4.1.3 parity
    build_root = tmp_path / "build"
    p_man = presets.build_presets(
        cfg,
        crossover_dir=out_sim / "design",
        build_root=build_root,
        outdoor_session=out_sim / "session",
        indoor_dir=indoor_dir,
        manifest_out=build_root / "presets-manifest.json",
        camilla_bin=cam_bin if has_cam else None,
    )
    assert p_man["playback_authorized"] is False
    assert set(p_man["presets"].keys()) == {"reference", "full-room", "vocal-ref", "vocal-room"}
    for tag, info in p_man["presets"].items():
        assert abs(info["delta_loudness_vs_anchor_db"]) <= 0.05, f"A-pink loudness mismatch on {tag}: {info}"
        if has_cam:
            for exp_info in info["live_exports"].values():
                assert exp_info["live_config_valid"] is True
                assert exp_info["camilla_max_abs_error"] < 2e-6

    # 6) Standalone zero-venv release bundle
    rel = bundler.build_standalone_release(
        cfg,
        tmp_path / "release-m1",
        build_root=build_root,
        camilla_bin=cam_bin if has_cam else False,
        check_camilla=has_cam,
    )
    assert rel["playback_authorized"] is False
    assert len(rel["presets"]) == 4
