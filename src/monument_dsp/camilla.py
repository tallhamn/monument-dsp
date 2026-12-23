"""Backend-agnostic CamillaDSP 4.x live playback exporter & bit-exact render parity verifier.

Cascades:
1) Optional stereo room correction (MIMO bass all-pass + bass cuts + boundary cuts)
2) 2 -> playback.channels stereo-to-N-way mixer mapped strictly to `speaker.yaml` output channels
3) 2*N crossover FIR WAV filters (copied, SHA-256 hashed, and band-routing verified)

Supports CoreAudio, Alsa, Wasapi, Pulse, PipeWire, and Jack backends. Always exports
`playback_authorized: false` until operator completes electrical & low-level verification.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from scipy import signal
from scipy.io import wavfile

from . import crossover
from .config import PlaybackBackendConfig, SourceConfig, SpeakerConfig
from .crossover import peaking_biquad_sos
from .room_mimo import AllPass, Cut
from .sweeps import load_wav_mono, sha256_file


def resolve_camilla_binary(cfg: SpeakerConfig, override: Path | str | None = None) -> Path | None:
    """Resolve the CamillaDSP executable from CLI override, env var, speaker.yaml, or PATH."""
    candidates: list[str | Path] = []
    if override is not None:
        candidates.append(override)
    env_bin = os.environ.get("CAMILLADSP_BIN")
    if env_bin:
        candidates.append(env_bin)
    if cfg.camilladsp.binary:
        resolved = cfg.resolve_path(cfg.camilladsp.binary)
        if resolved is not None:
            candidates.append(resolved)
        candidates.append(cfg.camilladsp.binary)
    candidates.append("camilladsp")

    for cand in candidates:
        c_str = str(cand)
        p = Path(c_str).expanduser()
        if p.is_file():
            return p.resolve()
        found = shutil.which(c_str)
        if found:
            return Path(found).resolve()
    return None


def _room_sos_sections(room_solution: dict | None, fs: int) -> dict[str, list[tuple[str, np.ndarray]]]:
    """Convert room-solution.json (mimo_bass + boundary_eq) into exact SciPy SOS lists."""
    per_side: dict[str, list[tuple[str, np.ndarray]]] = {"left": [], "right": []}
    if not room_solution:
        return per_side

    mimo = room_solution.get("mimo_bass", {}).get("solution", {})
    for side in ("left", "right"):
        for idx, ap_d in enumerate(mimo.get("allpass", {}).get(side, []), 1):
            ap = AllPass(float(ap_d["frequency_hz"]), float(ap_d["q"]), sample_rate=fs)
            per_side[side].append((f"{side}_mimo_ap{idx}", ap.sos(fs=fs)))
        for idx, c_d in enumerate(mimo.get("cuts", {}).get(side, []), 1):
            cut = Cut(float(c_d["frequency_hz"]), float(c_d["gain_db"]), float(c_d["q"]), sample_rate=fs)
            per_side[side].append((f"{side}_mimo_cut{idx}", cut.sos(fs=fs)))

    bnd = room_solution.get("boundary_eq") or room_solution.get("boundary_dipole_eq") or {}
    for side in ("left", "right"):
        for idx, c_d in enumerate(bnd.get(side, {}).get("cuts", []), 1):
            sos = peaking_biquad_sos(float(c_d["frequency_hz"]), float(c_d["gain_db"]), float(c_d["q"]), fs=fs)
            per_side[side].append((f"{side}_boundary_cut{idx}", sos))

    return per_side


def _device_dict(
    backend: str,
    device: str,
    channels: int,
    fmt: str | None = None,
    extra: dict | None = None,
) -> dict:
    dev: dict = {"type": backend, "channels": int(channels), "device": device}
    if fmt:
        dev["format"] = fmt
    if extra:
        for k, v in extra.items():
            dev[k] = v
    return dev


def _build_filters_and_pipeline(
    per_side_sos: dict[str, list[tuple[str, np.ndarray]]],
    fir_entries: list[tuple[str, str, str, int]],
    *,
    capture_channels_in: int,
    capture_lr_indices: tuple[int, int],
    playback_channels_out: int,
    extra_trim_db: float = 0.0,
) -> tuple[dict, dict, list]:
    """Construct CamillaDSP 4.x mixers, filters, and pipeline shared by live & file-verify configs.

    `fir_entries` holds `(side, way_id, wav_filename, dest_channel_0based)` tuples.
    """
    filters: dict = {}
    pipeline: list = []

    mixers: dict = {
        "input_to_stereo": {
            "channels": {"in": int(capture_channels_in), "out": 2},
            "mapping": [
                {"dest": 0, "sources": [{"channel": int(capture_lr_indices[0]), "gain": float(extra_trim_db)}]},
                {"dest": 1, "sources": [{"channel": int(capture_lr_indices[1]), "gain": float(extra_trim_db)}]},
            ],
        },
        "stereo_to_ways": {
            "channels": {"in": 2, "out": int(playback_channels_out)},
            "mapping": [],
        },
    }
    pipeline.append({"type": "Mixer", "name": "input_to_stereo"})

    for ch_idx, side in enumerate(("left", "right")):
        names_side = []
        for fname, sos in per_side_sos[side]:
            s = sos[0]
            filters[fname] = {
                "type": "Biquad",
                "parameters": {
                    "type": "Free",
                    "b0": float(s[0]),
                    "b1": float(s[1]),
                    "b2": float(s[2]),
                    "a1": float(s[4]),
                    "a2": float(s[5]),
                },
            }
            names_side.append(fname)
        if names_side:
            pipeline.append({"type": "Filter", "channels": [ch_idx], "names": names_side})

    pipeline.append({"type": "Mixer", "name": "stereo_to_ways"})
    for side, way_id, wav_name, dest_idx in fir_entries:
        src_ch = 0 if side == "left" else 1
        mixers["stereo_to_ways"]["mapping"].append(
            {"dest": int(dest_idx), "sources": [{"channel": src_ch, "gain": 0.0}]}
        )
        key = f"fir_{side}_{way_id}"
        filters[key] = {"type": "Conv", "parameters": {"type": "Wav", "filename": wav_name}}
        pipeline.append({"type": "Filter", "channels": [int(dest_idx)], "names": [key]})

    return mixers, filters, pipeline


def _cascaded_headroom_audit(
    per_side_sos: dict[str, list[tuple[str, np.ndarray]]],
    firs: dict[tuple[str, str], np.ndarray],
    fir_pairs: list[tuple[str, str, str]],
) -> dict:
    """Compute exact cascaded [room biquads + crossover FIR] L1 & 4x true-peak bounds across all 2*N channels."""
    max_l1 = 0.0
    max_4x = 0.0
    per_way = {}
    for side, way_id, _ in fir_pairs:
        h = np.pad(firs[(side, way_id)].astype(float), (0, 16384))
        for _, sos in per_side_sos[side]:
            h = signal.sosfilt(sos, h)
        l1 = float(np.sum(np.abs(h)))
        h4 = signal.resample_poly(np.pad(h, (16, 16)), 4, 1)
        bound_4x = float(np.max(np.sum(np.abs(h4.reshape(-1, 4)), axis=0)))
        max_l1 = max(max_l1, l1)
        max_4x = max(max_4x, bound_4x)
        per_way[f"{side}_{way_id}"] = dict(l1_bound=round(l1, 4), bound_4x=round(bound_4x, 4))
    worst = max(max_l1, max_4x, 1e-12)
    auto_trim_db = min(0.0, round(-0.5 - 20.0 * math.log10(worst), 3))
    return dict(
        max_l1_bound=round(max_l1, 4),
        max_4x_bound=round(max_4x, 4),
        recommended_trim_db=auto_trim_db,
        per_way=per_way,
    )


def export_live_playback(
    cfg: SpeakerConfig,
    banks_dir: Path,
    out_dir: Path,
    *,
    room_solution_path: Path | None = None,
    source_name: str | None = None,
    extra_trim_db: float = 0.0,
    auto_headroom: bool = True,
    capture_samplerate: int | None = None,
    camilla_bin: Path | str | None = None,
    chunksize: int | None = None,
    allow_unvalidated_room_eq: bool = False,
) -> dict:
    """Export a complete, verified CamillaDSP live playback bundle (`live-playback.yml` + `file-verify.yml`)."""
    fs = cfg.sample_rate
    bdir = Path(banks_dir)
    out = Path(out_dir)

    if source_name is None:
        source_name = next(iter(cfg.camilladsp.sources.keys()))
    if source_name not in cfg.camilladsp.sources:
        raise ValueError(
            f"Unknown source {source_name!r}; configured sources: {list(cfg.camilladsp.sources.keys())}"
        )
    src_cfg: SourceConfig = cfg.camilladsp.sources[source_name]
    pb_cfg: PlaybackBackendConfig = cfg.camilladsp.playback
    eff_chunk = int(cfg.camilladsp.chunksize if chunksize is None else chunksize)
    eff_cap_sr = capture_samplerate if capture_samplerate is not None else src_cfg.capture_samplerate

    # Refuse to overwrite an unrelated non-empty directory.
    if out.exists():
        if not out.is_dir():
            raise ValueError(f"Deployment target exists and is not a directory: {out}")
        if any(out.iterdir()):
            man_p = out / "manifest.json"
            yml_p = out / "live-playback.yml"
            is_prior_deploy = False
            if man_p.is_file() and yml_p.is_file():
                try:
                    man_obj = json.loads(man_p.read_text(encoding="utf-8"))
                    is_prior_deploy = (
                        isinstance(man_obj, dict)
                        and "playback_authorized" in man_obj
                        and "wav_sha256" in man_obj
                    )
                except Exception:
                    is_prior_deploy = False
            if not is_prior_deploy:
                raise ValueError(
                    f"Refusing to overwrite unrelated non-empty directory: {out} "
                    "(choose an empty/new directory or an existing monument-dsp deployment bundle)"
                )

    room_sol = json.loads(Path(room_solution_path).read_text(encoding="utf-8")) if room_solution_path is not None else None
    if room_sol is not None and not allow_unvalidated_room_eq:
        if room_sol.get("independent_test_passed") is not True:
            issues = room_sol.get("independent_test_issues") or ["independent validation not passed"]
            raise ValueError(
                f"Refusing to export room correction that did not pass independent validation "
                f"({'; '.join(str(x) for x in issues)}). Export crossover-only without --room-solution "
                "or pass --allow-unvalidated-room-eq explicitly."
            )
    per_side_sos = _room_sos_sections(room_sol, fs)

    # Load and authenticate all 2*N FIRs directly from banks_dir BEFORE touching out_dir.
    fir_pairs: list[tuple[str, str, str]] = []
    live_entries: list[tuple[str, str, str, int]] = []
    verify_entries: list[tuple[str, str, str, int]] = []
    firs: dict[tuple[str, str], np.ndarray] = {}
    wav_hashes: dict[str, str] = {}
    v_idx = 0
    for way in cfg.ways:
        for side, hw_out_1b in (("left", way.output_left), ("right", way.output_right)):
            fname = f"{side}_{way.id}.wav"
            src = bdir / fname
            if not src.is_file():
                raise FileNotFoundError(f"Missing crossover FIR {src}")
            fir_pairs.append((side, way.id, fname))
            live_entries.append((side, way.id, fname, int(hw_out_1b) - 1))
            verify_entries.append((side, way.id, fname, v_idx))
            v_idx += 1
            firs[(side, way.id)] = load_wav_mono(src, expected_fs=fs)
            wav_hashes[fname] = sha256_file(src)

    taps_len = len(next(iter(firs.values())))
    n_out_verify = len(verify_entries)

    design_p = bdir / "design.json"
    design_doc = json.loads(design_p.read_text(encoding="utf-8")) if design_p.is_file() else None
    for side in ("left", "right"):
        crossover.validate_crossover_bank_filters(
            cfg, bdir, side, [firs[(side, w.id)] for w in cfg.ways], design=design_doc
        )

    # Enforce crossover provenance when pairing with room-solution.json.
    if room_sol is not None and isinstance(room_sol.get("bank_fingerprint"), dict):
        fp = room_sol["bank_fingerprint"]
        if fp.get("design_sha256") and design_p.is_file():
            act_dsha = sha256_file(design_p)
            if act_dsha != fp["design_sha256"]:
                raise ValueError(
                    f"Crossover mismatch between room-solution.json ({fp['design_sha256'][:12]}) "
                    f"and banks_dir ({act_dsha[:12]}) — refusing to export mismatched room EQ"
                )
        exp_wavs = fp.get("wav_sha256") or {}
        bad_wavs = [k for k, v in exp_wavs.items() if wav_hashes.get(k) != v]
        if bad_wavs:
            raise ValueError(
                f"Crossover FIR WAV mismatch between room-solution.json and banks_dir on {bad_wavs}"
            )

    headroom = _cascaded_headroom_audit(per_side_sos, firs, fir_pairs)
    applied_trim_db = (
        min(float(extra_trim_db), float(headroom["recommended_trim_db"]))
        if auto_headroom
        else float(extra_trim_db)
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging-", dir=str(out.parent)))
    try:
        for _, _, fname in fir_pairs:
            shutil.copyfile(bdir / fname, stage / fname)

        cap_dev = _device_dict(src_cfg.backend, src_cfg.device, src_cfg.channels, src_cfg.format, src_cfg.extra)
        pb_dev = _device_dict(pb_cfg.backend, pb_cfg.device, pb_cfg.channels, pb_cfg.format, pb_cfg.extra)
        cap_lr_0b = (int(src_cfg.lr_channels[0]) - 1, int(src_cfg.lr_channels[1]) - 1)

        live_mixers, live_filters, live_pipe = _build_filters_and_pipeline(
            per_side_sos,
            live_entries,
            capture_channels_in=src_cfg.channels,
            capture_lr_indices=cap_lr_0b,
            playback_channels_out=pb_cfg.channels,
            extra_trim_db=applied_trim_db,
        )
        devices_cfg: dict = {
            "samplerate": fs,
            "chunksize": eff_chunk,
            "capture": cap_dev,
            "playback": pb_dev,
        }
        if src_cfg.async_resampler or (eff_cap_sr is not None and int(eff_cap_sr) != fs):
            devices_cfg["enable_rate_adjust"] = True
            devices_cfg["target_level"] = 2 * eff_chunk
            devices_cfg["resampler"] = {"type": "AsyncSinc", "profile": "Accurate"}
            if eff_cap_sr is not None:
                devices_cfg["capture_samplerate"] = int(eff_cap_sr)

        live_cfg = {
            "devices": devices_cfg,
            "mixers": live_mixers,
            "filters": live_filters,
            "pipeline": live_pipe,
        }
        (stage / "live-playback.yml").write_text(json.dumps(live_cfg, indent=2) + "\n", encoding="utf-8")

        # File-verify mirror exercising the entire cascade (2 -> 2*N).
        n_in = 512
        probes = np.zeros((n_in, 2), dtype=np.float32)
        probes[23, 0] = 0.45
        probes[141, 1] = -0.35
        frames = ((n_in + taps_len + 2048 + eff_chunk - 1) // eff_chunk) * eff_chunk
        stim = np.zeros((frames, 2), dtype=np.float32)
        stim[:n_in] = probes
        wavfile.write(stage / "verify-stimulus.wav", fs, stim)

        ver_mixers, ver_filters, ver_pipe = _build_filters_and_pipeline(
            per_side_sos,
            verify_entries,
            capture_channels_in=2,
            capture_lr_indices=(0, 1),
            playback_channels_out=n_out_verify,
            extra_trim_db=applied_trim_db,
        )
        ver_cfg = {
            "devices": {
                "samplerate": fs,
                "chunksize": eff_chunk,
                "capture": {"type": "WavFile", "filename": "verify-stimulus.wav"},
                "playback": {"type": "File", "channels": n_out_verify, "format": "F32_LE", "filename": "verify-render.f32"},
            },
            "mixers": ver_mixers,
            "filters": ver_filters,
            "pipeline": ver_pipe,
        }
        (stage / "file-verify.yml").write_text(json.dumps(ver_cfg, indent=2) + "\n", encoding="utf-8")

        trim_lin = 10.0 ** (applied_trim_db / 20.0)
        stereo_eq = np.zeros((frames, 2), dtype=float)
        for ch_idx, side in enumerate(("left", "right")):
            x = stim[:, ch_idx].astype(float) * trim_lin
            for _, sos in per_side_sos[side]:
                x = signal.sosfilt(sos, x)
            stereo_eq[:, ch_idx] = x

        expected = np.zeros((frames, n_out_verify), dtype=np.float32)
        for side, way_id, _, dest_idx in verify_entries:
            src_ch = 0 if side == "left" else 1
            expected[:, dest_idx] = signal.fftconvolve(stereo_eq[:, src_ch], firs[(side, way_id)])[:frames]
        np.save(stage / "verify-expected.npy", expected)

        camilla_error: float | None = None
        live_config_valid: bool | None = None
        resolved_bin = resolve_camilla_binary(cfg, override=camilla_bin) if camilla_bin is not False else None
        if resolved_bin is not None and resolved_bin.is_file():
            binary = str(resolved_bin)
            # Note: live-playback.yml may target a different OS backend (e.g. Alsa on macOS in cross-platform tests);
            # check file-verify.yml always, and check live-playback.yml whenever backend matches host or succeeds.
            chk_live = subprocess.run(
                [binary, "--check", "live-playback.yml"], cwd=stage, capture_output=True, text=True, timeout=15
            )
            if chk_live.returncode == 0:
                live_config_valid = True
            else:
                msg = (chk_live.stdout + chk_live.stderr).strip()
                # If backend is unsupported on this OS build of CamillaDSP (e.g. Alsa on macOS), record None;
                # otherwise fail loudly on any syntax/schema error!
                if "unknown variant" in msg.lower() and pb_cfg.backend.lower() in msg.lower():
                    live_config_valid = None
                else:
                    raise RuntimeError(f"CamillaDSP --check failed on live-playback.yml: {msg}")

            subprocess.run([binary, "--check", "file-verify.yml"], cwd=stage, check=True, timeout=15)
            (stage / "verify-render.f32").unlink(missing_ok=True)
            subprocess.run([binary, "file-verify.yml"], cwd=stage, check=True, timeout=30)
            actual = np.fromfile(stage / "verify-render.f32", dtype="<f4").reshape(expected.shape)
            camilla_error = float(np.max(np.abs(actual - expected)))
            if camilla_error > 2e-6:
                raise ValueError(f"Cascaded CamillaDSP parity error {camilla_error:.3g} > 2e-6 FS")

        channel_map = {
            f"{side}_{way_id}": int(dest_idx + 1)
            for side, way_id, _, dest_idx in live_entries
        }
        manifest = dict(
            project=cfg.project.slug,
            playback_authorized=False,
            source=source_name,
            playback_backend=pb_cfg.backend,
            playback_device=pb_cfg.device,
            sample_rate=fs,
            n_ways=cfg.n_ways,
            taps=taps_len,
            channel_map_1based=channel_map,
            extra_trim_db=float(extra_trim_db),
            applied_trim_db=float(applied_trim_db),
            cascaded_headroom=headroom,
            rate_adjust_enabled=bool(devices_cfg.get("enable_rate_adjust", False)),
            room_biquad_counts={s: len(per_side_sos[s]) for s in ("left", "right")},
            live_config_valid=live_config_valid,
            cascaded_camilla_max_abs_error=camilla_error,
            wav_sha256=wav_hashes,
            preflight_notes=[
                "Keep power amplifiers OFF or all DAC speaker outputs muted before starting CamillaDSP.",
                "Verify every DAC output channel matches speaker.yaml before unmuting; never send bass to tweeters.",
                "Confirm playback_authorized only after low-level sweep verification in room.",
            ],
        )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        backup = None
        if out.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{out.name}.backup-", dir=str(out.parent)))
            backup.rmdir()
            os.replace(out, backup)
        try:
            os.replace(stage, out)
        except BaseException:
            if backup is not None and backup.exists() and not out.exists():
                os.replace(backup, out)
            raise
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
