"""Full synthetic end-to-end pipeline test for the 2-way active speaker starter template."""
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
TWO_WAY_YAML = REPO_ROOT / "examples" / "2way-starter" / "speaker.yaml"


def _make_synthetic_indoor_engine(cfg, *, left_extra_delay_samples: int = 24, seat_seed: int = 0):
    """Build a physically coherent synthetic stereo indoor engine for center-ways and multi-seat captures."""
    fs = cfg.sample_rate
    rng = np.random.default_rng(100 + seat_seed)
    n_ir = int(0.45 * fs)

    # Simple smooth room modes + realistic direct arrivals
    base_ir = np.zeros(n_ir, dtype=float)
    base_ir[180] = 0.28  # direct arrival (~3.75 ms)
    base_ir[420] = 0.05  # early reflection
    base_ir[900] = -0.03

    sos_bump = peaking_biquad_sos(410.0, +3.5, 2.2, fs=fs)
    ap_asym = AllPass(74.0, 1.5, sample_rate=fs).sos(fs=fs)

    ir_map = {}
    for side in ("left", "right"):
        out_map = cfg.outputs_for_side(side)
        extra_d = left_extra_delay_samples if side == "left" else 0
        for wi, way in enumerate(cfg.ways):
            h = np.roll(base_ir, extra_d + int(rng.integers(-1, 2)))
            h[: max(0, extra_d)] = 0.0
            h = signal.sosfilt(sos_bump, h)
            if side == "right":
                h = signal.sosfilt(ap_asym, h)
            # Band-shape each driver realistically
            if wi == 0:
                sos_lp = signal.butter(2, 3200.0, btype="lowpass", fs=fs, output="sos")
                sos_hp = signal.butter(2, 38.0, btype="highpass", fs=fs, output="sos")
                h = signal.sosfilt(sos_hp, signal.sosfilt(sos_lp, h))
            else:
                sos_hp = signal.butter(2, 1200.0, btype="highpass", fs=fs, output="sos")
                h = signal.sosfilt(sos_hp, h)
            ir_map[out_map[way.id]] = h
    return SimulationLoopbackEngine(cfg, channel_irs=ir_map, loopback_lag_samples=64, noise_std=2e-6, seed=seat_seed)


def test_full_e2e_2way_pipeline(tmp_path: Path):
    cfg = load_config(TWO_WAY_YAML)
    cam_bin = os.environ.get("CAMILLADSP_BIN")
    has_cam = bool(cam_bin and Path(cam_bin).is_file())

    # 1) Full synthetic outdoor Spinorama capture + archive verification + 2-way crossover design
    out_sim = tmp_path / "outdoor-sim"
    sim_res = outdoor.simulate_outdoor_pipeline(cfg, out_sim, seed=11, taps=4097)
    assert sim_res["archive_verify"]["passed"] is True
    assert sim_res["sum_verify_right"]["passed"] is True
    assert len(sim_res["design"]["crossover"]["transition_freqs_hz"]) == 1

    # 2) Pure-SVG & HTML visual report
    rep = report.generate_visual_report(cfg, out_sim / "session", out_sim / "design")
    assert Path(rep["report_html"]).is_file()
    assert len(rep["svg_files"]) == 6

    # 3) Indoor center-ways + multi-seat capture + verify-center + MIMO room-eq
    indoor_dir = tmp_path / "indoor"
    eng_center = _make_synthetic_indoor_engine(cfg, left_extra_delay_samples=24, seat_seed=1)
    cw_res = indoor.run_center_ways_check(
        cfg,
        indoor_dir / "center-ways",
        confirm=True,
        repeats=2,
        engine_factory=lambda _c: eng_center,
        live_fsync=False,
    )
    assert cw_res["sides"]["left"]["passed"] is True
    assert cw_res["sides"]["right"]["passed"] is True

    # Capture all configured seats (train + validation + test)
    for idx_s, seat in enumerate(cfg.room.seats.all_seats):
        eng_s = eng_center if seat == cfg.room.seats.primary else _make_synthetic_indoor_engine(cfg, left_extra_delay_samples=18, seat_seed=10 + idx_s)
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
    assert abs(vc["lr_timing_diff_ms"]) < 0.10

    rq = indoor.fit_room_from_session(cfg, indoor_dir / "session", indoor_dir / "room-eq", require_independent_test=True)
    assert rq["playback_authorized"] is False
    assert rq["independent_test_evaluated"] is True
    assert rq["independent_test_passed"] is True

    # 4) Loudness-matched multi-preset build (fdw_reference, multi_seat, crossover_only)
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
    assert set(p_man["presets"].keys()) == {"reference", "room-flat", "anechoic"}
    for tag, info in p_man["presets"].items():
        assert abs(info["delta_loudness_vs_anchor_db"]) <= 0.06, f"Loudness mismatch on {tag}: {info}"
        if has_cam:
            for exp_info in info["live_exports"].values():
                assert exp_info["camilla_max_abs_error"] < 2e-6

    # 5) Standalone zero-venv release bundler
    rel = bundler.build_standalone_release(
        cfg,
        tmp_path / "release-2way",
        build_root=build_root,
        camilla_bin=cam_bin if has_cam else False,
        check_camilla=has_cam,
    )
    assert rel["playback_authorized"] is False
    assert (tmp_path / "release-2way" / "listen").is_file()
