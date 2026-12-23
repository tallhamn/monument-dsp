"""Tests for CamillaDSP export (CoreAudio + Alsa), render parity, switcher, and zero-venv bundler."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

from monument_dsp import bundler, camilla, crossover, load_config, switcher

REPO_ROOT = Path(__file__).resolve().parents[1]
M1_YAML = REPO_ROOT / "examples" / "monument-one" / "speaker.yaml"
TWO_WAY_YAML = REPO_ROOT / "examples" / "2way-starter" / "speaker.yaml"


def _make_dummy_bank(cfg, out_dir: Path, taps: int = 4097) -> Path:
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
        taps=taps,
        fs=cfg.sample_rate,
    )
    bank, meta = crossover.design_crossover_bank(des)
    crossover.export_crossover_bundle(
        cfg,
        out_dir,
        bank,
        bank,
        meta=dict(crossover=dict(transition_freqs_hz=list(tr_f), phase_mode=cfg.crossover.phase_mode), fir_meta=meta),
        camilla_bin=None,
    )
    return out_dir


def test_camilla_export_coreaudio_and_alsa_and_parity(tmp_path: Path):
    cam_bin = os.environ.get("CAMILLADSP_BIN")

    # 1) 4-way CoreAudio (Monument One)
    cfg4 = load_config(M1_YAML)
    bank4 = _make_dummy_bank(cfg4, tmp_path / "bank4")
    live4 = tmp_path / "live4"
    man4 = camilla.export_live_playback(cfg4, bank4, live4, source_name="virtual", camilla_bin=cam_bin)
    assert man4["playback_authorized"] is False
    assert man4["playback_backend"] == "CoreAudio"
    assert man4["n_ways"] == 4
    assert man4["channel_map_1based"] == {
        "left_W": 1, "right_W": 2, "left_10": 3, "right_10": 4,
        "left_5": 5, "right_5": 6, "left_T": 7, "right_T": 8,
    }
    yml4 = json.loads((live4 / "live-playback.yml").read_text(encoding="utf-8"))
    assert yml4["devices"]["enable_rate_adjust"] is True
    assert yml4["devices"]["playback"]["channels"] == 30
    if cam_bin and Path(cam_bin).is_file():
        assert man4["live_config_valid"] is True
        assert man4["cascaded_camilla_max_abs_error"] < 2e-6

    # 2) 2-way Alsa (2-way starter)
    cfg2 = load_config(TWO_WAY_YAML)
    bank2 = _make_dummy_bank(cfg2, tmp_path / "bank2")
    live2 = tmp_path / "live2"
    man2 = camilla.export_live_playback(cfg2, bank2, live2, source_name="loopback_in", camilla_bin=cam_bin)
    assert man2["playback_authorized"] is False
    assert man2["playback_backend"] == "Alsa"
    assert man2["channel_map_1based"] == {"left_WF": 1, "right_WF": 2, "left_TW": 3, "right_TW": 4}
    yml2 = json.loads((live2 / "live-playback.yml").read_text(encoding="utf-8"))
    assert yml2["devices"]["playback"]["type"] == "Alsa"
    assert yml2["devices"]["playback"]["format"] == "S32LE"
    if cam_bin and Path(cam_bin).is_file():
        # File-verify mirror still runs bit-exact parity even on macOS!
        assert man2["cascaded_camilla_max_abs_error"] < 2e-6

    # 3) Refuse to overwrite unrelated non-empty directory
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("do not delete", encoding="utf-8")
    with pytest.raises(ValueError, match="unrelated non-empty"):
        camilla.export_live_playback(cfg2, bank2, unrelated, camilla_bin=None)


def test_camilla_rejects_unvalidated_and_mismatched_room_solution(tmp_path: Path):
    cfg2 = load_config(TWO_WAY_YAML)
    bank2 = _make_dummy_bank(cfg2, tmp_path / "bank2")

    unval = tmp_path / "room-unval.json"
    unval.write_text(json.dumps({"independent_test_passed": False, "independent_test_issues": ["incomplete"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="independent validation"):
        camilla.export_live_playback(cfg2, bank2, tmp_path / "out1", room_solution_path=unval, camilla_bin=None)

    bad_fp = tmp_path / "room-badfp.json"
    bad_fp.write_text(
        json.dumps({"independent_test_passed": True, "bank_fingerprint": {"design_sha256": "0" * 64}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Crossover mismatch"):
        camilla.export_live_playback(cfg2, bank2, tmp_path / "out2", room_solution_path=bad_fp, camilla_bin=None)


def test_switcher_starts_silent_and_standalone_zero_venv_bundle(tmp_path: Path):
    cfg4 = load_config(M1_YAML)
    bank4 = _make_dummy_bank(cfg4, tmp_path / "bank4")
    build_root = tmp_path / "build"

    cam_bin = os.environ.get("CAMILLADSP_BIN")
    has_cam = bool(cam_bin and Path(cam_bin).is_file())

    # Export all 4 configured presets across both configured sources
    for item in cfg4.camilladsp.presets.items:
        for src in cfg4.camilladsp.sources:
            camilla.export_live_playback(
                cfg4,
                bank4,
                build_root / f"live-playback-{item.tag}-{src}",
                source_name=src,
                camilla_bin=cam_bin if has_cam else None,
            )

    # Interactive switcher starts silent and quits cleanly on 'q' without spawning audio
    fake_exe = Path(cam_bin) if has_cam else (tmp_path / "fake-camilla")
    if not has_cam:
        fake_exe.write_text("#!/bin/sh\nsleep 1\n", encoding="utf-8")
        os.chmod(fake_exe, 0o755)
    rc = switcher.run_switcher(
        cfg4,
        source_name="virtual",
        build_root=build_root,
        camilla_bin=fake_exe,
        input_fn=lambda: "q",
    )
    assert rc == 0

    # Package standalone zero-venv release + PATH symlink
    rel_dir = tmp_path / "release"
    sym_path = tmp_path / "bin" / "listen-m1"
    man = bundler.build_standalone_release(
        cfg4,
        rel_dir,
        build_root=build_root,
        camilla_bin=fake_exe,
        install_symlink=sym_path,
        check_camilla=has_cam,
    )
    assert man["playback_authorized"] is False
    assert len(man["presets"]) == 4
    assert sym_path.is_symlink()
    assert (rel_dir / "README.txt").is_file()
    assert "ACTIVE-SPEAKER" in (rel_dir / "README.txt").read_text(encoding="utf-8")

    # Refuse to overwrite a non-symlink regular file
    reg = tmp_path / "regular-file"
    reg.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="non-symlink"):
        bundler.build_standalone_release(
            cfg4, rel_dir, build_root=build_root, camilla_bin=fake_exe, install_symlink=reg, check_camilla=False
        )

    # Run standalone `listen --info` via symlink from /tmp under stock system python3 (zero venv!)
    sys_py = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
    res = subprocess.run(
        [sys_py, str(sym_path), "--info"],
        cwd="/tmp",
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Standalone Listening Release" in res.stdout
    assert "Presets     : 4" in res.stdout
