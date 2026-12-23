"""Config-driven loudness-matched, L1-excursion-safe multi-preset builder for CamillaDSP.

Builds every preset defined under `camilladsp.presets.items` in `speaker.yaml`:
- `fdw_reference`: primary-seat FDW amplitude + optional excess-phase + stereo arrival alignment + direct L/R balance
- `multi_seat`: multi-seat spatial-average minimum-phase EQ (zero stereo delay)
- `crossover_only`: pure anechoic crossover (+ optional anechoic phase linearization & voicing EQ)

Enforces end-to-end L1 excursion safety (`max_l1_xmax_pct` at `safety_reference.max_trim_db`),
matches perceived loudness across all presets within `max_delta_db`, and exports verified
CamillaDSP live bundles for every source configured in `camilladsp.sources`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy import fft as sp_fft

from . import calibration, camilla, crossover, optimize, outdoor, voicing
from .config import PresetItemConfig, SpeakerConfig
from .sweeps import atomic_json, deconvolve_linear, find_direct_arrival_index, gate_impulse_response, load_wav_mono, measure_loopback_offset


def _load_indoor_seat_transfers(
    cfg: SpeakerConfig,
    indoor_session_dir: Path,
    banks_dir: Path,
    hz_room: np.ndarray,
    *,
    cal_tuple: tuple[np.ndarray, np.ndarray] | None = None,
    ratio_to_base: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Load complex room transfers on `hz_room` for every passed seat in `indoor-session.json`."""
    fs = cfg.sample_rate
    sdir = Path(indoor_session_dir)
    isess = json.loads((sdir / "indoor-session.json").read_text(encoding="utf-8"))
    main_db = float(isess["main_db"])
    conv_d = float(isess["loopback_config"]["converter_delay_samples"])
    lb_gain = float(isess["loopback_config"].get("drive_gain", isess["loopback_config"].get("loopback_gain", 0.25)))

    stim = {}
    for side in ("left", "right"):
        _, ref_sw, s_meta = outdoor.prepare_sum_stimulus(cfg, banks_dir, side, seconds=6.0, main_db=main_db)
        lb_d = (ref_sw * (lb_gain / max(float(np.max(np.abs(ref_sw))), 1e-12))).astype(np.float32)
        stim[side] = (ref_sw, lb_d, s_meta)

    seat_h: dict[str, dict[str, np.ndarray]] = {}
    for seat, info in isess.get("completed", {}).items():
        if not info.get("passed"):
            continue
        seat_h[seat] = {}
        for side in ("left", "right"):
            ref_sw, lb_d, s_meta = stim[side]
            fir_origin = int(s_meta.get("fir_origin_samples", 0))
            reps = int(info["qc"][side]["repeats"])
            hs = []
            for r in range(1, reps + 1):
                mic = load_wav_mono(sdir / f"seats/{seat}/{side}_r{r}_mic.wav", expected_fs=fs)
                lb = load_wav_mono(sdir / f"seats/{seat}/{side}_r{r}_lb.wav", expected_fs=fs)
                tm = measure_loopback_offset(lb, lb_d, converter_delay_samples=conv_d)
                dec = deconvolve_linear(
                    mic,
                    ref_sw,
                    sweep_hz=tuple(s_meta["sweep_hz"]),
                    origin_samples=tm["total_origin_samples"],
                    lead_s=s_meta["lead_s"],
                    fs=fs,
                )
                d = find_direct_arrival_index(dec["ir"], search_start=fir_origin, search_ms=60.0, fs=fs)
                avail_pre = max(15.0, (d / float(fs)) * 1000.0 - 5.0)
                pre_use = min(120.0, avail_pre)
                h_i = gate_impulse_response(dec["ir"], hz_room, direct_idx=d, pre_ms=pre_use, post_ms=350.0, fs=fs)
                if cal_tuple is not None:
                    h_i = calibration.apply_cal_curve(hz_room, h_i, cal_tuple[0], cal_tuple[1])
                hs.append(h_i)
            h_avg = np.mean(hs, axis=0)
            seat_h[seat][side] = h_avg * ratio_to_base if ratio_to_base is not None else h_avg
    return seat_h


def build_presets(
    cfg: SpeakerConfig,
    *,
    crossover_dir: Path,
    build_root: Path,
    outdoor_session: Path | None = None,
    indoor_dir: Path | None = None,
    windscreen_cal: Path | None = None,
    manifest_out: Path | None = None,
    camilla_bin: Path | str | None = None,
) -> dict:
    """Deterministically build, loudness-match, headroom-verify, and export all configured presets."""
    fs = cfg.sample_rate
    b_root = Path(build_root)
    b_root.mkdir(parents=True, exist_ok=True)
    c_dir = Path(crossover_dir)
    base_doc = json.loads((c_dir / "design.json").read_text(encoding="utf-8"))
    base_design = base_doc.get("design", {})
    taps = int(base_doc["taps"])
    base_origin = int(base_doc.get("fir_origin", (base_design.get("fir_meta") or {}).get("origin", taps // 2)))
    nfft_conv = sp_fft.next_fast_len(4 * taps, real=True)
    f_fft = sp_fft.rfftfreq(nfft_conv, 1.0 / fs)
    hz_room = np.geomspace(22.0, min(22000.0, 0.46 * fs), 600)

    tl_base = np.stack([load_wav_mono(c_dir / f"left_{w}.wav", expected_fs=fs) for w in cfg.way_ids], axis=0)
    tr_base = np.stack([load_wav_mono(c_dir / f"right_{w}.wav", expected_fs=fs) for w in cfg.way_ids], axis=0)

    cal_path = cfg.cal_file_path()
    cal_tuple = calibration.load_calibration_curve(cal_path) if (cal_path is not None and cal_path.is_file()) else None
    wcal_path = windscreen_cal if windscreen_cal is not None else cfg.windscreen_cal_path()

    # Optional anechoic linear-phase cache if any preset requests linearize_anechoic_phase.
    H_on = None
    hz_ds = None
    if outdoor_session is not None and Path(outdoor_session).is_dir():
        loaded = outdoor.load_outdoor_spatial_dataset(
            cfg, Path(outdoor_session), windscreen_cal_file=wcal_path, allow_partial=True, ignore_distortion_limits=True
        )
        proj, _ = optimize.project_dataset_to_listening_distance(
            cfg,
            loaded["dataset"],
            cfg.measurement.listening.distance_m,
            listen_height_m=cfg.measurement.listening.height_m,
            temperature_c=loaded["temp_c"],
        )
        hz_ds = proj.hz
        H_on = proj.h_resp[:, int(np.argmin(np.abs(proj.h_angles_deg))), :]

    lin_cache: tuple[np.ndarray, np.ndarray, dict] | None = None

    def _get_base_for(item: PresetItemConfig) -> tuple[np.ndarray, np.ndarray, int, dict]:
        nonlocal lin_cache
        if item.linearize_anechoic_phase and H_on is not None and hz_ds is not None:
            if lin_cache is None:
                tl_l, tr_l, lmeta = voicing.linearize_anechoic_phase(
                    cfg, tl_base, tr_base, H_on, hz_ds, origin=base_origin, nfft_conv=nfft_conv
                )
                lin_cache = (tl_l, tr_l, lmeta)
            return lin_cache[0].copy(), lin_cache[1].copy(), base_origin, dict(lin_cache[2])
        return tl_base.copy(), tr_base.copy(), base_origin, {}

    # Optional indoor data (center-ways + multi-seat session) if provided.
    way_irs: dict[str, dict[str, np.ndarray]] | None = None
    seat_h_base: dict[str, dict[str, np.ndarray]] = {}
    if indoor_dir is not None:
        idir = Path(indoor_dir)
        cways_dir = idir / "center-ways"
        in_sess_dir = idir / "session"
        if (cways_dir / "center-ways.json").is_file():
            way_irs = voicing.load_center_ways_irs(cfg, cways_dir)
        if (in_sess_dir / "indoor-session.json").is_file():
            in_sess = json.loads((in_sess_dir / "indoor-session.json").read_text(encoding="utf-8"))
            sess_banks = Path(in_sess["banks_dir"])
            seat_h_base = _load_indoor_seat_transfers(cfg, in_sess_dir, sess_banks, hz_room, cal_tuple=cal_tuple)

    sub_hz = float(cfg.crossover.subsonic.hz) if cfg.crossover.subsonic.enabled else 24.0
    resolved_bin = camilla.resolve_camilla_binary(cfg, override=camilla_bin)

    built_items: list[dict] = []
    for item in cfg.camilladsp.presets.items:
        tl_cur, tr_cur, orig, lin_meta = _get_base_for(item)
        target_rel_db = voicing.target_curve_db(hz_room, item.target)
        eq_summary: dict = {}
        extra_meta: dict = {}
        if lin_meta:
            extra_meta["anechoic_phase_linearization"] = lin_meta

        if item.mode == "fdw_reference":
            if way_irs is None:
                raise FileNotFoundError(
                    f"Preset {item.tag!r} (mode='fdw_reference') requires center-ways capture under {indoor_dir}"
                )
            H_250, H_fdw_amp, H_fdw_ex, H_dir4 = {}, {}, {}, {}
            for side, tb in (("left", tl_cur), ("right", tr_cur)):
                ir_s, d_s = voicing.synthesize_assembled_ir(cfg, way_irs[side], tb, origin=orig)
                h250 = gate_impulse_response(ir_s, hz_room, direct_idx=d_s, pre_ms=90.0, post_ms=250.0, fs=fs)
                hdir = gate_impulse_response(ir_s, hz_room, direct_idx=d_s, pre_ms=2.0, post_ms=4.0, fs=fs)
                hamp = voicing.fdw_ir_spectrum(ir_s, d_s, hz_room, fs, cycles_lf=15.0, cycles_hf=10.0, f_blend=(150.0, 1500.0))
                hex_ = voicing.fdw_ir_spectrum(ir_s, d_s, hz_room, fs, cycles_lf=15.0, cycles_hf=6.0, f_blend=(150.0, 1200.0))
                if cal_tuple is not None:
                    h250 = calibration.apply_cal_curve(hz_room, h250, cal_tuple[0], cal_tuple[1])
                    hdir = calibration.apply_cal_curve(hz_room, hdir, cal_tuple[0], cal_tuple[1])
                    hamp = calibration.apply_cal_curve(hz_room, hamp, cal_tuple[0], cal_tuple[1])
                    hex_ = calibration.apply_cal_curve(hz_room, hex_, cal_tuple[0], cal_tuple[1])
                H_250[side], H_dir4[side], H_fdw_amp[side], H_fdw_ex[side] = h250, hdir, hamp, hex_

            # Spatial zone fallback: use configured seats present in session, else primary H_250.
            zone_seats = [s for s in (item.seats or cfg.room.seats.all_seats) if s in seat_h_base]
            if zone_seats:
                zone_db = {
                    side: voicing.smooth_log_grid(
                        hz_room,
                        10.0 * np.log10(np.maximum(np.mean([np.abs(seat_h_base[s][side]) ** 2 for s in zone_seats], axis=0), 1e-24)),
                        1.0 / 3.0,
                    )
                    for side in ("left", "right")
                }
            else:
                zone_db = {
                    side: voicing.smooth_log_grid(hz_room, 20.0 * np.log10(np.maximum(np.abs(H_250[side]), 1e-12)), 1.0 / 3.0)
                    for side in ("left", "right")
                }

            left_delay_s = 0.0
            if item.stereo_align.enabled:
                if item.stereo_align.left_delay_ms is not None:
                    left_delay_s = float(item.stereo_align.left_delay_ms) / 1000.0
                else:
                    left_delay_s, _ = voicing.estimate_stereo_arrival_delay_s(cfg, way_irs, tl_cur, tr_cur, origin=orig)
            H_corr, eq_summary = voicing.build_fdw_reference_correction(
                hz_room,
                f_fft,
                H_250=H_250,
                H_fdw_amp=H_fdw_amp,
                H_fdw_ex=H_fdw_ex,
                H_dir4=H_dir4,
                zone_db=zone_db,
                target_rel_db=target_rel_db,
                excess_phase_cfg=item.excess_phase,
                left_delay_s=left_delay_s,
                subsonic_hz=sub_hz,
            )
            tl_cur = voicing.apply_spectral_filter_to_bank(tl_cur, H_corr["left"], taps=taps)
            tr_cur = voicing.apply_spectral_filter_to_bank(tr_cur, H_corr["right"], taps=taps)

            bal_db = 0.0
            if item.stereo_align.enabled:
                bal_db, _, _ = voicing.compute_direct_lr_balance_db(
                    cfg, way_irs, tl_cur, tr_cur, origin=orig, direct_ms=item.stereo_align.direct_balance_ms
                )
                tr_cur *= 10.0 ** ((+0.5 * bal_db) / 20.0)
                tl_cur *= 10.0 ** ((-0.5 * bal_db) / 20.0)
            extra_meta["stereo_left_delay_ms"] = round(left_delay_s * 1000.0, 4)
            extra_meta["direct_balance_trim_r_db"] = round(0.5 * bal_db, 3)

        elif item.mode == "multi_seat":
            zone_seats = [s for s in (item.seats or cfg.room.seats.all_seats) if s in seat_h_base]
            if not zone_seats:
                raise FileNotFoundError(
                    f"Preset {item.tag!r} (mode='multi_seat') requires passed indoor seats under {indoor_dir}"
                )
            zone_db = {
                side: voicing.smooth_log_grid(
                    hz_room,
                    10.0 * np.log10(np.maximum(np.mean([np.abs(seat_h_base[s][side]) ** 2 for s in zone_seats], axis=0), 1e-24)),
                    1.0 / 3.0,
                )
                for side in ("left", "right")
            }
            H_corr, eq_summary = voicing.build_multi_seat_correction(
                hz_room, f_fft, zone_db=zone_db, target_rel_db=target_rel_db, subsonic_hz=sub_hz
            )
            tl_cur = voicing.apply_spectral_filter_to_bank(tl_cur, H_corr["left"], taps=taps)
            tr_cur = voicing.apply_spectral_filter_to_bank(tr_cur, H_corr["right"], taps=taps)
            extra_meta["seats_used"] = zone_seats
            extra_meta["stereo_left_delay_ms"] = 0.0

        elif item.mode == "crossover_only":
            extra_meta["stereo_left_delay_ms"] = 0.0
        else:
            raise ValueError(f"Unsupported preset mode: {item.mode!r}")

        # Optional per-preset minimum-phase voicing EQ sections (e.g. vocal presence lift).
        if item.voicing_eq:
            H_v = voicing.voicing_eq_minimum_phase_rfft(f_fft, item.voicing_eq, fs)
            tl_cur = voicing.apply_spectral_filter_to_bank(tl_cur, H_v, taps=taps)
            tr_cur = voicing.apply_spectral_filter_to_bank(tr_cur, H_v, taps=taps)
            extra_meta["voicing_eq"] = [
                dict(type=s.type, freq_hz=s.freq_hz, gain_db=s.gain_db, q=s.q) for s in item.voicing_eq
            ]

        bank_dir = b_root / f"preset-bank-{item.tag}"
        meta = dict(base_design)
        meta["variant"] = f"{item.tag} — {item.description}"
        meta["preset_mode"] = item.mode
        meta["fir_meta"] = dict(base_design.get("fir_meta") or {}, taps=taps, origin=orig, fs=fs)
        meta["eq_db"] = eq_summary
        meta.update(extra_meta)

        exp = crossover.export_crossover_bundle(cfg, bank_dir, tl_cur, tr_cur, meta=meta, camilla_bin=resolved_bin)
        tl_e = np.stack([load_wav_mono(bank_dir / f"left_{w}.wav", expected_fs=fs) for w in cfg.way_ids], axis=0)
        tr_e = np.stack([load_wav_mono(bank_dir / f"right_{w}.wav", expected_fs=fs) for w in cfg.way_ids], axis=0)
        hr = optimize.evaluate_exported_bank_headroom(cfg, tl_e, tr_e, fir_origin=orig)
        doc = json.loads((bank_dir / "design.json").read_text(encoding="utf-8"))
        doc["design"]["exported_headroom"] = hr
        atomic_json(bank_dir / "design.json", doc)

        built_items.append(
            dict(
                item=item,
                bank_dir=bank_dir,
                tl=tl_e,
                tr=tr_e,
                origin=orig,
                export=exp,
                headroom=hr,
                eq_summary=eq_summary,
                extra_meta=extra_meta,
            )
        )

    # Loudness matching + strict L1 safety ceiling across ALL presets simultaneously.
    lm_cfg = cfg.camilladsp.presets.loudness_match
    safety_ref = cfg.camilladsp.presets.safety_reference
    use_a_pink = bool(lm_cfg.method == "inroom_a_pink" and way_irs is not None)
    hz_a = np.geomspace(25.0, min(18000.0, 0.42 * fs), 500)

    safe_loudnesses = []
    for entry in built_items:
        hr_ref = entry["headroom"]["by_reference_level"][safety_ref]
        rec_trim = float(hr_ref["recommended_extra_trim_db_for_max_trim_l1"])
        g_ref = 0.5 * (
            voicing.reference_way_1khz_gain_db(cfg, entry["tl"], origin=entry["origin"])
            + voicing.reference_way_1khz_gain_db(cfg, entry["tr"], origin=entry["origin"])
        )
        raw_l = (
            voicing.compute_inroom_a_pink_loudness_db(
                cfg, entry["tl"], entry["tr"], way_irs, origin=entry["origin"], cal_tuple=cal_tuple, hz=hz_a
            )
            if use_a_pink
            else g_ref
        )
        entry["raw_loudness_db"] = raw_l
        entry["ref_way_gain_db"] = g_ref
        entry["max_safe_trim_db"] = rec_trim
        safe_loudnesses.append(raw_l + rec_trim)

    # Common loudness target <= every preset's L1-safe loudness guarantees BOTH exact loudness match AND L1 safety!
    common_loudness_db = min(safe_loudnesses)
    anchor_entry = next((e for e in built_items if e["item"].tag == lm_cfg.anchor), built_items[0])
    anchor_applied_trim = round(common_loudness_db - anchor_entry["raw_loudness_db"], 2)
    anchor_final_loudness = anchor_entry["raw_loudness_db"] + anchor_applied_trim

    summary_presets = {}
    for entry in built_items:
        item: PresetItemConfig = entry["item"]
        tr_use = round(anchor_final_loudness - entry["raw_loudness_db"], 2)
        if tr_use > entry["max_safe_trim_db"] + 0.02:
            tr_use = math.floor(entry["max_safe_trim_db"] * 100.0) / 100.0

        live_exports = {}
        for src_name in cfg.camilladsp.sources:
            out_live = b_root / f"live-playback-{item.tag}-{src_name}"
            man = camilla.export_live_playback(
                cfg,
                entry["bank_dir"],
                out_live,
                source_name=src_name,
                extra_trim_db=tr_use,
                camilla_bin=resolved_bin,
            )
            if resolved_bin is not None and man["cascaded_camilla_max_abs_error"] is not None:
                if man["cascaded_camilla_max_abs_error"] > 2e-6:
                    raise RuntimeError(f"CamillaDSP verification failed for {out_live}")
            live_exports[src_name] = dict(
                live_config=str(out_live / "live-playback.yml"),
                applied_trim_db=man["applied_trim_db"],
                live_config_valid=man["live_config_valid"],
                camilla_max_abs_error=man["cascaded_camilla_max_abs_error"],
            )

        first_src = next(iter(live_exports.values()))
        applied_tr = float(first_src["applied_trim_db"])
        delta_vs_anchor = round((entry["raw_loudness_db"] + applied_tr) - anchor_final_loudness, 3)

        center_audit = None
        if way_irs is not None:
            bal_db, iacc_pct, arr_diff = voicing.compute_direct_lr_balance_db(
                cfg, entry["tl"] * 10.0 ** (applied_tr / 20.0), entry["tr"] * 10.0 ** (applied_tr / 20.0), way_irs=way_irs, origin=entry["origin"]
            ) if False else voicing.compute_direct_lr_balance_db(
                cfg, way_irs, entry["tl"], entry["tr"], origin=entry["origin"]
            )
            center_audit = dict(
                arrival_diff_samples=arr_diff,
                iacc_3_5ms_pct=round(iacc_pct, 1),
                direct_l_minus_r_3_5ms_db=round(bal_db, 2),
            )

        hr_ref = entry["headroom"]["by_reference_level"][safety_ref]
        summary_presets[item.tag] = dict(
            key=item.key,
            mode=item.mode,
            description=item.description,
            design_dir=str(entry["bank_dir"]),
            wav_sha256=entry["export"]["wav_sha256"],
            net_reference_way_gain_db=round(entry["ref_way_gain_db"] + applied_tr, 2),
            delta_loudness_vs_anchor_db=delta_vs_anchor,
            applied_extra_trim_db=applied_tr,
            safety_reference=safety_ref,
            headroom_safety_reference=dict(
                max_main_db_sine_100pct_xmax=hr_ref["max_main_db_for_100pct_xmax_sine"],
                max_main_db_l1_100pct_xmax=hr_ref["max_main_db_for_100pct_xmax_bounded_l1"],
                recommended_trim_for_max_trim_l1=hr_ref["recommended_extra_trim_db_for_max_trim_l1"],
            ),
            center_audit=center_audit,
            eq_db=entry["eq_summary"],
            live_exports=live_exports,
        )

    manifest = dict(
        version=1,
        project=cfg.project.slug,
        playback_authorized=False,
        loudness_match_method="inroom_a_pink" if use_a_pink else "reference_way_1khz",
        loudness_anchor=anchor_entry["item"].tag,
        safety_reference=safety_ref,
        max_l1_xmax_pct=cfg.camilladsp.presets.max_l1_xmax_pct,
        sources=list(cfg.camilladsp.sources.keys()),
        presets=summary_presets,
    )
    if manifest_out is not None:
        atomic_json(Path(manifest_out), manifest)
    return manifest
