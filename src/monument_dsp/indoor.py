"""Config-driven indoor measurement host, windscreen calibration, assembled verification & MIMO room EQ.

Supports arbitrary N-way active speakers and arbitrary multi-seat room layouts configured in
`speaker.yaml`. Always records SHA-256 checksums, verifies crossover FIR bank provenance, and
sets `playback_authorized: false` on every generated room solution.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

from . import calibration, crossover, outdoor, room_mimo, voicing
from .capture import open_audio_loopback
from .config import BoundaryEqConfig, SpeakerConfig
from .crossover import peaking_biquad_sos
from .physics import synthesize_sweep
from .room_mimo import Cut
from .sweeps import (
    atomic_json,
    deconvolve_linear,
    direct_ir_drift_samples,
    fdw_transfer_from_ir,
    find_direct_arrival_index,
    gate_impulse_response,
    load_wav_mono,
    measure_loopback_offset,
    sha256_file,
    subsample_arrival_index,
)


def _indoor_subbands(cfg: SpeakerConfig) -> tuple[tuple[str, float, float, float, float, float], ...]:
    """Derive indoor sub-band QC gates starting cleanly above the speaker's subsonic HPF."""
    sub_lo = (cfg.crossover.subsonic.hz + 2.0) if cfg.crossover.subsonic.enabled else 28.0
    lo_start = max(28.0, float(sub_lo))
    base = (
        ("30-35Hz", 30.0, 35.0, 8.0, 0.50, 2.5),
        ("35-80Hz", 35.0, 80.0, 18.0, 0.60, 2.0),
        ("80-130Hz", 80.0, 130.0, 18.0, 0.60, 2.0),
        ("130-250Hz", 130.0, 250.0, 20.0, 0.60, 2.0),
        ("250-1200Hz", 250.0, 1200.0, 20.0, 0.80, 2.0),
    )
    out = []
    for label, lo, hi, snr, cov, rep in base:
        if hi < lo_start * 1.12:
            continue
        eff_lo = max(lo, lo_start)
        lbl = label if eff_lo == lo else f"{int(round(eff_lo))}-{int(round(hi))}Hz"
        out.append((lbl, eff_lo, hi, snr, cov, rep))
    return tuple(out)


def load_bank_fingerprint(cfg: SpeakerConfig, banks_dir: Path) -> dict:
    """Compute and verify cryptographic SHA-256 fingerprint of an N-way crossover FIR bundle."""
    bdir = Path(banks_dir)
    design_p = bdir / "design.json"
    if not design_p.is_file():
        raise FileNotFoundError(f"Missing crossover manifest: {design_p}")
    design_sha = sha256_file(design_p)
    design_doc = json.loads(design_p.read_text(encoding="utf-8"))
    expected_wavs = design_doc.get("wav_sha256") or {}
    wav_sha = {}
    for side in ("left", "right"):
        for w in cfg.way_ids:
            fname = f"{side}_{w}.wav"
            p = bdir / fname
            if not p.is_file():
                raise FileNotFoundError(f"Missing crossover FIR {p}")
            h = sha256_file(p)
            if fname in expected_wavs and expected_wavs[fname] != h:
                raise ValueError(
                    f"Crossover FIR tampered/mismatched on disk: {fname} "
                    f"(expected {expected_wavs[fname][:12]}, got {h[:12]})"
                )
            wav_sha[fname] = h
    return dict(design_sha256=design_sha, wav_sha256=wav_sha)


def assert_bank_fingerprint_matches(expected: dict | None, actual: dict, context: str) -> None:
    """Reject any crossover FIR bundle whose design.json or WAV hashes differ from expected."""
    if not expected:
        return
    if expected.get("design_sha256") and expected["design_sha256"] != actual.get("design_sha256"):
        raise ValueError(
            f"Crossover design.json SHA-256 mismatch during {context}: "
            f"session recorded {expected['design_sha256'][:12]}, bank has {str(actual.get('design_sha256', ''))[:12]}"
        )
    exp_w = expected.get("wav_sha256") or {}
    act_w = actual.get("wav_sha256") or {}
    mismatched = [k for k, v in exp_w.items() if act_w.get(k) != v]
    if mismatched:
        raise ValueError(
            f"Crossover FIR WAV SHA-256 mismatch during {context} on {mismatched} "
            f"(refusing to pair measurements with a different crossover)"
        )


def _eval_indoor_subbands(
    cfg: SpeakerConfig,
    decs: list[dict],
    *,
    fir_origin: int = 0,
    min_snr_db: float = 20.0,
    min_usable_fraction: float = 0.80,
    max_repeat_diff_db: float = 2.0,
) -> tuple[dict, list[str], float, float]:
    """Evaluate impulse-gated sub-band SNR, coverage, and repeat consistency across 25-1200 Hz."""
    fs = cfg.sample_rate
    hz_g = np.arange(25.0, 1200.5, 1.0)
    pre_cap = 250.0 if int(fir_origin) >= 16384 else 100.0
    hs_g, noise_g, supp_g = [], [], []
    for dec in decs:
        ir = dec["ir"]
        d_idx = find_direct_arrival_index(ir, search_start=int(fir_origin), search_ms=60.0, fs=fs)
        avail_pre = max(15.0, (d_idx / float(fs)) * 1000.0 - 5.0)
        pre_use = min(pre_cap, avail_pre)
        h_sig = gate_impulse_response(ir, hz_g, direct_idx=d_idx, pre_ms=pre_use, post_ms=500.0, fs=fs)
        n_p = np.mean(
            [
                np.abs(
                    gate_impulse_response(
                        ir, hz_g, direct_idx=d_idx + round(dt * fs), pre_ms=pre_use, post_ms=500.0, fs=fs
                    )
                )
                ** 2
                for dt in (1.8, 2.5, 3.2)
            ],
            axis=0,
        )
        raw_supp = np.interp(hz_g, dec["freq"], (dec["power_rel"] >= 1e-4).astype(float)) >= 0.5
        hs_g.append(h_sig)
        noise_g.append(n_p)
        supp_g.append(raw_supp)

    res_p = np.zeros_like(hz_g)
    if len(hs_g) >= 2:
        for k in range(1, len(hs_g)):
            res_p = np.maximum(res_p, np.abs(hs_g[k] - hs_g[0]) ** 2 / 2.0)

    snr_per_take = []
    bass_m = hz_g <= 250.0
    for k in range(len(hs_g)):
        floor_k = np.where(bass_m, np.maximum(noise_g[k], res_p), noise_g[k])
        ratio_k = (np.abs(hs_g[k]) ** 2) / np.maximum(floor_k, 1e-30) - 1.0
        s_db = np.where(supp_g[k] & np.isfinite(ratio_k), 10.0 * np.log10(np.maximum(ratio_k, 1e-12)), -99.0)
        snr_per_take.append(s_db)

    sub_report: dict[str, dict] = {}
    sub_issues: list[str] = []
    subbands = _indoor_subbands(cfg)
    for label, lo, hi, b_snr, b_cov, b_rep in subbands:
        eff_snr = min(b_snr, float(min_snr_db))
        eff_cov = min(b_cov, float(min_usable_fraction))
        eff_rep = max(b_rep, float(max_repeat_diff_db))
        bm = (hz_g >= lo) & (hz_g <= hi)
        med_snrs, covs = [], []
        for s_db, sup in zip(snr_per_take, supp_g):
            m_use = bm & sup
            if np.any(m_use):
                s_b = s_db[m_use]
                med_snrs.append(float(np.median(s_b)))
                covs.append(float(np.mean(s_b >= eff_snr)))
            else:
                med_snrs.append(-99.0)
                covs.append(0.0)
        rep_b = 0.0
        if len(hs_g) >= 2:
            m0_s = bm & supp_g[0]
            if np.any(m0_s):
                m0 = 20.0 * np.log10(np.maximum(np.abs(hs_g[0][m0_s]), 1e-12))
                for hk in hs_g[1:]:
                    mk = 20.0 * np.log10(np.maximum(np.abs(hk[m0_s]), 1e-12))
                    rep_b = max(rep_b, float(np.median(np.abs(mk - m0))))
            else:
                rep_b = 99.0
        min_s = float(min(med_snrs)) if med_snrs else -99.0
        min_c = float(min(covs)) if covs else 0.0
        b_ok = True
        if min_s < eff_snr:
            sub_issues.append(f"{label} low SNR {min_s:.1f} dB < {eff_snr:.0f} dB")
            b_ok = False
        if min_c < eff_cov:
            sub_issues.append(f"{label} coverage {100 * min_c:.1f}% < {100 * eff_cov:.0f}%")
            b_ok = False
        if len(hs_g) >= 2 and rep_b > eff_rep:
            sub_issues.append(f"{label} repeat diff {rep_b:.2f} dB > {eff_rep:.1f} dB")
            b_ok = False
        sub_report[label] = dict(
            min_median_snr_db=round(min_s, 2),
            min_usable_fraction=round(min_c, 4),
            repeat_median_diff_db=round(rep_b, 3),
            passed=b_ok,
        )

    lo_all = subbands[0][1] if subbands else 30.0
    all_m = (hz_g >= lo_all) & (hz_g <= 1200.0)
    broad_snrs = [float(np.median(s[all_m & sup])) if np.any(all_m & sup) else -99.0 for s, sup in zip(snr_per_take, supp_g)]
    broad_covs = [float(np.mean(s[all_m & sup] >= float(min_snr_db))) if np.any(all_m & sup) else 0.0 for s, sup in zip(snr_per_take, supp_g)]
    return sub_report, sub_issues, float(min(broad_snrs)) if broad_snrs else -99.0, float(min(broad_covs)) if broad_covs else 0.0


def run_indoor_capture(
    cfg: SpeakerConfig,
    out_dir: Path,
    banks_dir: Path,
    *,
    seats: tuple[str, ...] | None = None,
    repeats: int = 2,
    main_db: float | None = None,
    only_seat: str | None = None,
    confirm_seat: str | None = None,
    redo_seat: str | None = None,
    side_mode: str = "both",
    min_snr_db: float = 20.0,
    min_usable_fraction: float = 0.80,
    max_repeat_diff_db: float = 2.0,
    engine_factory=None,
    prompt_fn=None,
    live_fsync: bool = True,
) -> dict:
    """Resumable live multi-seat synchronized stereo indoor capture through finished crossover FIRs."""
    if side_mode not in ("both", "left", "right"):
        raise ValueError(f"Expected side_mode in ('both', 'left', 'right'), got {side_mode!r}")
    fs = cfg.sample_rate
    eff_seats = cfg.room.seats.all_seats if seats is None else tuple(seats)
    eff_main = cfg.measurement.outdoor.default_main_db if main_db is None else float(main_db)

    out = Path(out_dir)
    bdir = Path(banks_dir)
    out.mkdir(parents=True, exist_ok=True)
    single_confirmed = bool(only_seat is not None and confirm_seat is not None and only_seat == confirm_seat)
    if confirm_seat is not None and not single_confirmed:
        raise ValueError("--confirm SEAT requires matching --only SEAT")
    if engine_factory is None and prompt_fn is None and not single_confirmed and not sys.stdin.isatty():
        raise ValueError("Live indoor capture requires an interactive terminal (or --only SEAT --confirm SEAT)")
    ask = input if prompt_fn is None else prompt_fn

    lb_dict = asdict(cfg.hardware.loopback)
    sess_path = out / "indoor-session.json"
    if sess_path.is_file():
        sess = json.loads(sess_path.read_text(encoding="utf-8"))
        if engine_factory is None and sess.get("mode") != "live":
            raise ValueError(f"Refusing to resume non-live indoor session (mode={sess.get('mode')!r}) on live hardware")
        if abs(float(sess["main_db"]) - eff_main) > 0.05:
            raise ValueError(f"Indoor session main_db mismatch: {sess['main_db']} vs {eff_main}")
        if "repeats" in sess and int(sess["repeats"]) != int(repeats):
            raise ValueError(f"Indoor session repeats mismatch: {sess['repeats']} vs {repeats}")
        if sess.get("loopback_config") != lb_dict:
            raise ValueError("Indoor session loopback_config mismatch")
        if Path(sess["banks_dir"]).resolve() != bdir.resolve():
            raise ValueError(f"Indoor session banks_dir mismatch: {sess['banks_dir']} vs {bdir}")
        bank_fp = load_bank_fingerprint(cfg, bdir)
        assert_bank_fingerprint_matches(sess.get("bank_fingerprint"), bank_fp, "indoor session resume")
    else:
        bank_fp = load_bank_fingerprint(cfg, bdir)
        sess = dict(
            version=1,
            project=cfg.project.slug,
            sample_rate=fs,
            mode="live" if engine_factory is None else "simulated-live",
            created_utc=datetime.now(timezone.utc).isoformat(),
            banks_dir=str(bdir),
            bank_fingerprint=bank_fp,
            main_db=eff_main,
            repeats=int(repeats),
            geometry=dict(
                listen_distance_m=float(cfg.measurement.listening.distance_m),
                rear_wall_cm=float(cfg.room.rear_wall_cm),
                side_wall_cm=float(cfg.room.side_wall_cm),
            ),
            loopback_config=lb_dict,
            seats=list(eff_seats),
            completed={},
            partial={},
            retired=[],
            files={},
        )
        atomic_json(sess_path, sess, fsync=live_fsync)

    if redo_seat is not None:
        if redo_seat not in eff_seats:
            raise ValueError(f"Unknown seat to redo: {redo_seat!r}")
        if redo_seat in sess["completed"]:
            sess["retired"].append(dict(seat=redo_seat, entry=sess["completed"].pop(redo_seat)))
        sess.setdefault("partial", {}).pop(redo_seat, None)
        atomic_json(sess_path, sess, fsync=live_fsync)

    if only_seat is not None and only_seat not in eff_seats:
        raise ValueError(f"Unknown seat: {only_seat!r}")

    sides_to_run = ("left", "right") if side_mode == "both" else (side_mode,)
    stim = {
        side: outdoor.prepare_sum_stimulus(cfg, bdir, side, seconds=6.0, main_db=eff_main)
        for side in sides_to_run
    }

    def _save_wav(rel: str, data: np.ndarray) -> None:
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(p, fs, np.asarray(data, dtype=np.float32))
        sess["files"][rel] = sha256_file(p)

    for idx_s, seat in enumerate(eff_seats, 1):
        if only_seat is not None and seat != only_seat:
            continue
        if seat in sess["completed"]:
            continue
        part_seat = sess.get("partial", {}).get(seat, {})
        if all(part_seat.get(s, {}).get("passed") for s in sides_to_run):
            continue
        if not single_confirmed:
            note = cfg.room.seats.notes.get(seat, "")
            ans = ask(
                f"[{idx_s}/{len(eff_seats)}] Seat '{seat}': {note}\n"
                f"Place {cfg.hardware.microphone.model} at ear height. Press Enter to capture {side_mode} (or 'q' to pause): "
            ).strip().lower()
            if ans == "q":
                atomic_json(sess_path, sess, fsync=live_fsync)
                return sess

        raw_takes = {}
        ctx = open_audio_loopback(cfg) if engine_factory is None else nullcontext((engine_factory(cfg), lambda: None, {"mode": "injected"}))
        with ctx as (eng, guard, _observed):
            for side in sides_to_run:
                multi, ref_sw, _s_meta = stim[side]
                out_map = cfg.outputs_for_side(side)
                outs = tuple(out_map[w] for w in cfg.way_ids)
                side_list = []
                for _ in range(repeats):
                    guard()
                    take = eng.take(multi, outs, ref_wave=ref_sw, compute_timing=False)
                    guard()
                    side_list.append(take)
                raw_takes[side] = side_list

        seat_qc = dict(sess.setdefault("partial", {}).get(seat, {}))
        seat_issues = []
        for side in sides_to_run:
            _, ref_sw, s_meta = stim[side]
            takes = raw_takes[side]
            for take in takes:
                if take["timing"] is None:
                    take["timing"] = measure_loopback_offset(
                        take["loopback"],
                        take["loopback_drive"],
                        converter_delay_samples=cfg.hardware.loopback.converter_delay_samples,
                    )
            corrs, lags, decs = [], [], []
            for rep, take in enumerate(takes, 1):
                _save_wav(f"seats/{seat}/{side}_r{rep}_mic.wav", take["mic"])
                _save_wav(f"seats/{seat}/{side}_r{rep}_lb.wav", take["loopback"])
                dec = deconvolve_linear(
                    take["mic"],
                    ref_sw,
                    sweep_hz=tuple(s_meta["sweep_hz"]),
                    origin_samples=take["timing"]["total_origin_samples"],
                    lead_s=s_meta["lead_s"],
                    fs=fs,
                )
                decs.append(dec)
                corrs.append(float(take["timing"]["correlation"]))
                lags.append(float(take["timing"]["measured_lag_samples"]))

            rep_diff = 0.0
            rep_complex_med_db = -99.0
            rep_complex_p90_db = -99.0
            rep_drift_samples = 0.0
            rep_polarity_ok = True
            fir_origin = int(s_meta.get("fir_origin_samples", 0))
            if len(decs) >= 2:
                hz_rc = np.arange(35.0, 1200.5, 1.0)
                pre_cap_rc = 250.0 if fir_origin >= 16384 else 100.0
                hs_rc = []
                for dk in decs[:2]:
                    dk_idx = find_direct_arrival_index(dk["ir"], search_start=fir_origin, search_ms=60.0, fs=fs)
                    ap_rc = max(15.0, (dk_idx / float(fs)) * 1000.0 - 5.0)
                    hs_rc.append(gate_impulse_response(dk["ir"], hz_rc, direct_idx=dk_idx, pre_ms=min(pre_cap_rc, ap_rc), post_ms=500.0, fs=fs))
                H0, H1 = hs_rc[0], hs_rc[1]
                m0 = 20.0 * np.log10(np.maximum(np.abs(H0), 1e-12))
                m1 = 20.0 * np.log10(np.maximum(np.abs(H1), 1e-12))
                rep_diff = float(np.median(np.abs(m1 - m0)))
                denom = np.maximum(np.maximum(np.abs(H0), np.abs(H1)), 1e-12)
                cdiff_db = 20.0 * np.log10(np.maximum(np.abs(H1 - H0) / denom, 1e-9))
                rep_complex_med_db = float(np.median(cdiff_db))
                rep_complex_p90_db = float(np.percentile(cdiff_db, 90))

                worst_drift = 0.0
                for d_other in decs[1:]:
                    drift, pol_ok = direct_ir_drift_samples(
                        decs[0]["ir"], d_other["ir"], search_start=fir_origin, search_ms=60.0, win_ms=25.0, fs=fs
                    )
                    if not pol_ok:
                        rep_polarity_ok = False
                    if abs(drift) > abs(worst_drift):
                        worst_drift = float(drift)
                rep_drift_samples = worst_drift

            subband_qc, subband_issues, gated_snr_med, gated_ufrac = _eval_indoor_subbands(
                cfg,
                decs,
                fir_origin=fir_origin,
                min_snr_db=min_snr_db,
                min_usable_fraction=min_usable_fraction,
                max_repeat_diff_db=max_repeat_diff_db,
            )
            lag_span = float(max(lags) - min(lags)) if lags else 0.0
            issues = []
            if min(corrs) < 0.99:
                issues.append(f"weak loopback corr {min(corrs):.4f}")
            if lag_span > 0.20:
                issues.append(f"loopback lag jitter {lag_span:.3f} samples")
            if gated_snr_med < min_snr_db:
                issues.append(f"low in-band SNR {gated_snr_med:.1f} dB < {min_snr_db:.0f} dB")
            if gated_ufrac < min_usable_fraction:
                issues.append(f"usable coverage {100 * gated_ufrac:.1f}% < {100 * min_usable_fraction:.0f}%")
            issues.extend(subband_issues)
            if rep_diff > max_repeat_diff_db:
                issues.append(f"repeat mag mismatch {rep_diff:.2f} dB > {max_repeat_diff_db:.1f} dB")
            if len(decs) >= 2 and not rep_polarity_ok:
                issues.append("repeat polarity inversion detected")
            if len(decs) >= 2 and abs(rep_drift_samples) > 0.50:
                issues.append(f"repeat acoustic arrival drift {rep_drift_samples:+.3f} samples > 0.50")
            if len(decs) >= 2 and (rep_complex_med_db > -14.0 or rep_complex_p90_db > -8.0):
                issues.append(f"repeat complex mismatch med={rep_complex_med_db:.1f} / p90={rep_complex_p90_db:.1f} dB")
            side_ok = len(issues) == 0
            if not side_ok:
                seat_issues.append(f"{side}: {', '.join(issues)}")
            seat_qc[side] = dict(
                repeats=repeats,
                min_snr_db=round(gated_snr_med, 2),
                min_usable_fraction=round(gated_ufrac, 4),
                subbands=subband_qc,
                repeat_median_diff_db=round(rep_diff, 3),
                repeat_complex_median_db=round(rep_complex_med_db, 2),
                repeat_complex_p90_db=round(rep_complex_p90_db, 2),
                repeat_acoustic_drift_samples=round(rep_drift_samples, 4),
                repeat_polarity_ok=bool(rep_polarity_ok),
                min_corr=round(min(corrs), 6),
                lag_span_samples=round(lag_span, 4),
                issues=issues,
                passed=side_ok,
            )

        if seat_issues:
            passing_sides = {s: q for s, q in seat_qc.items() if q.get("passed")}
            if passing_sides:
                sess.setdefault("partial", {})[seat] = passing_sides
            sess["last_qc_warning"] = dict(seat=seat, issues="; ".join(seat_issues), qc=seat_qc)
            sess["retired"].append(dict(seat=seat, reason="; ".join(seat_issues), qc=seat_qc))
            atomic_json(sess_path, sess, fsync=live_fsync)
            return sess

        sess.pop("last_qc_warning", None)
        if "left" in seat_qc and "right" in seat_qc and seat_qc["left"]["passed"] and seat_qc["right"]["passed"]:
            sess["completed"][seat] = dict(qc=seat_qc, passed=True, captured_utc=datetime.now(timezone.utc).isoformat())
            sess["partial"].pop(seat, None)
        else:
            sess["partial"][seat] = seat_qc
        atomic_json(sess_path, sess, fsync=live_fsync)

    return sess


def _power_smooth_to_log(f_lin: np.ndarray, h_lin: np.ndarray, log_f: np.ndarray, oct_bw: float = 1.0 / 6.0) -> np.ndarray:
    p_lin = np.abs(h_lin) ** 2
    out_db = np.empty(len(log_f), dtype=float)
    half = 2.0 ** (0.5 * oct_bw)
    for i, fc in enumerate(log_f):
        m = (f_lin >= fc / half) & (f_lin <= fc * half)
        if np.any(m):
            out_db[i] = 10.0 * math.log10(max(float(np.mean(p_lin[m])), 1e-24))
        else:
            out_db[i] = 10.0 * math.log10(max(float(np.interp(fc, f_lin, p_lin)), 1e-24))
    return out_db


def fit_boundary_cuts(
    hz: np.ndarray,
    h_train: np.ndarray,
    h_hold: np.ndarray | None = None,
    *,
    sample_rate: int = 48000,
    boundary_cfg: BoundaryEqConfig | None = None,
    base_img_h: np.ndarray | None = None,
    center_train_index: int | None = None,
    max_center_new_dip_db: float = 1.25,
    max_center_rms_regression_db: float = 0.25,
) -> dict:
    """Fit consensus cut-only peaking EQ in the configured boundary band (default 250-600 Hz)."""
    bcfg = BoundaryEqConfig() if boundary_cfg is None else boundary_cfg
    band_hz = bcfg.band_hz
    f = np.asarray(hz, dtype=float)
    lo_w = max(120.0, band_hz[0] * 0.72)
    hi_w = min(float(f[-1]), band_hz[1] * 2.0)
    wide = (f >= lo_w) & (f <= hi_w)
    f_w = f[wide]
    log_f = np.geomspace(lo_w, hi_w, 120)
    in_band = (log_f >= band_hz[0]) & (log_f <= band_hz[1])
    anchors = (log_f <= band_hz[0] * 0.96) | (log_f >= band_hz[1] * 1.08)
    x_log = np.log2(log_f)

    train_res_by_side: dict[str, np.ndarray] = {}
    consensus_by_side: dict[str, np.ndarray] = {}
    hold_res_by_side: dict[str, np.ndarray] = {}
    for s_idx, side in enumerate(("left", "right")):
        res_seats = []
        for k in range(h_train.shape[0]):
            m_sm = _power_smooth_to_log(f_w, h_train[k, s_idx, wide], log_f, oct_bw=1.0 / 6.0)
            slope, intercept = np.polyfit(x_log[anchors], m_sm[anchors], 1)
            res_seats.append(m_sm - (slope * x_log + intercept))
        train_res_by_side[side] = np.stack(res_seats, axis=0)
        consensus_by_side[side] = np.quantile(train_res_by_side[side], 0.30, axis=0)
        if h_hold is not None and h_hold.shape[0] > 0:
            h_res = []
            for k in range(h_hold.shape[0]):
                m_sm = _power_smooth_to_log(f_w, h_hold[k, s_idx, wide], log_f, oct_bw=1.0 / 6.0)
                slope, intercept = np.polyfit(x_log[anchors], m_sm[anchors], 1)
                h_res.append(m_sm - (slope * x_log + intercept))
            hold_res_by_side[side] = np.stack(h_res, axis=0)

    def _center_ok(side: str, next_eq_db: np.ndarray) -> bool:
        if center_train_index is None or not (0 <= center_train_index < train_res_by_side[side].shape[0]):
            return True
        r0 = train_res_by_side[side][center_train_index, in_band]
        r1 = r0 + next_eq_db[in_band]
        rms0 = float(np.sqrt(np.mean(r0 ** 2)))
        rms1 = float(np.sqrt(np.mean(r1 ** 2)))
        new_dip = float(np.max(np.maximum(0.0, np.minimum(r0, 0.0) - np.minimum(r1, 0.0))))
        return bool(rms1 <= rms0 + max_center_rms_regression_db and new_dip <= max_center_new_dip_db)

    cuts_out: dict[str, list[Cut]] = {"left": [], "right": []}
    cur_h = {"left": np.ones_like(log_f, dtype=complex), "right": np.ones_like(log_f, dtype=complex)}
    f_img = np.geomspace(300.0, min(4000.0, 0.45 * sample_rate), 128)
    if base_img_h is not None:
        img_h = {
            "left": np.asarray(base_img_h[0], dtype=complex).copy(),
            "right": np.asarray(base_img_h[1], dtype=complex).copy(),
        }
    else:
        img_h = {"left": np.ones_like(f_img, dtype=complex), "right": np.ones_like(f_img, dtype=complex)}

    def _stereo_ok(side: str, h_cand_img: np.ndarray) -> bool:
        hl = (img_h["left"] * h_cand_img) if side == "left" else img_h["left"]
        hr = (img_h["right"] * h_cand_img) if side == "right" else img_h["right"]
        ph_diff = float(np.max(np.abs(np.angle(hl * np.conj(hr), deg=True))))
        mag_diff = float(
            np.max(np.abs(20.0 * np.log10(np.maximum(np.abs(hl), 1e-12) / np.maximum(np.abs(hr), 1e-12))))
        )
        return bool(ph_diff <= bcfg.max_lr_phase_deg and mag_diff <= bcfg.max_lr_mag_diff_db)

    def _available_bins(existing_cuts: list[Cut]) -> np.ndarray:
        avail = in_band.copy()
        for c in existing_cuts:
            avail &= np.abs(np.log2(log_f / c.frequency_hz)) >= 1.0 / 6.0
        return np.flatnonzero(avail)

    # Symmetric shared cuts first (preserves 0 deg L/R imaging).
    for _ in range(bcfg.max_cuts_per_side):
        shared_rem = np.minimum(
            consensus_by_side["left"] + 20.0 * np.log10(np.maximum(np.abs(cur_h["left"]), 1e-12)),
            consensus_by_side["right"] + 20.0 * np.log10(np.maximum(np.abs(cur_h["right"]), 1e-12)),
        )
        b_idx = _available_bins(cuts_out["left"] + cuts_out["right"])
        if len(b_idx) == 0:
            break
        pk_i = int(b_idx[int(np.argmax(shared_rem[b_idx]))])
        pk_db = float(shared_rem[pk_i])
        if pk_db < 1.2:
            break
        fc = float(log_f[pk_i])
        best = (1e18, None, None, None)
        for q in (1.5, 2.2, 3.2, 4.5):
            for g in np.linspace(-min(bcfg.max_cut_db, pk_db + 0.5), -1.0, 9):
                sos = peaking_biquad_sos(fc, float(g), q, fs=sample_rate)
                _, h_eq = signal.sosfreqz(sos, worN=log_f, fs=sample_rate)
                eq_db = 20.0 * np.log10(np.maximum(np.abs(h_eq), 1e-12))
                if not all(
                    _center_ok(s, 20.0 * np.log10(np.maximum(np.abs(cur_h[s] * h_eq), 1e-12)))
                    for s in ("left", "right")
                ):
                    continue
                cost_lr = 0.0
                for s in ("left", "right"):
                    rem_s = consensus_by_side[s] + 20.0 * np.log10(np.maximum(np.abs(cur_h[s]), 1e-12))
                    err = (rem_s + eq_db)[in_band]
                    cost_lr += float(np.sqrt(np.mean(err ** 2 + 1.5 * np.minimum(err, 0.0) ** 2)))
                if cost_lr < best[0]:
                    _, h_eq_img = signal.sosfreqz(sos, worN=f_img, fs=sample_rate)
                    best = (cost_lr, Cut(round(fc, 1), round(float(g), 2), q, sample_rate=sample_rate), h_eq, h_eq_img)
        if best[1] is None:
            break
        hold_ok = True
        if hold_res_by_side:
            for s in ("left", "right"):
                prev_db = 20.0 * np.log10(np.maximum(np.abs(cur_h[s]), 1e-12))
                next_db = 20.0 * np.log10(np.maximum(np.abs(cur_h[s] * best[2]), 1e-12))
                bef = np.sqrt(np.mean((hold_res_by_side[s][:, in_band] + prev_db[None, in_band]) ** 2, axis=1))
                aft = np.sqrt(np.mean((hold_res_by_side[s][:, in_band] + next_db[None, in_band]) ** 2, axis=1))
                if float(np.mean(aft)) > float(np.mean(bef)) + 0.15:
                    hold_ok = False
                    break
        if not hold_ok:
            break
        for s in ("left", "right"):
            cuts_out[s].append(best[1])
            cur_h[s] = cur_h[s] * best[2]
            img_h[s] = img_h[s] * best[3]

    # Asymmetric residual cuts only if stereo imaging & holdout pass.
    for side in ("left", "right"):
        while len(cuts_out[side]) < bcfg.max_cuts_per_side:
            prev_db = 20.0 * np.log10(np.maximum(np.abs(cur_h[side]), 1e-12))
            rem = consensus_by_side[side] + prev_db
            b_idx = _available_bins(cuts_out[side])
            if len(b_idx) == 0:
                break
            pk_i = int(b_idx[int(np.argmax(rem[b_idx]))])
            pk_db = float(rem[pk_i])
            if pk_db < 1.2:
                break
            fc = float(log_f[pk_i])
            best = (1e18, None, None, None)
            for q in (1.5, 2.2, 3.2, 4.5):
                for g in np.linspace(-min(bcfg.max_cut_db, pk_db + 0.5), -1.0, 9):
                    sos = peaking_biquad_sos(fc, float(g), q, fs=sample_rate)
                    _, h_eq_img = signal.sosfreqz(sos, worN=f_img, fs=sample_rate)
                    if not _stereo_ok(side, h_eq_img):
                        continue
                    _, h_eq = signal.sosfreqz(sos, worN=log_f, fs=sample_rate)
                    eq_db = 20.0 * np.log10(np.maximum(np.abs(h_eq), 1e-12))
                    if not _center_ok(side, prev_db + eq_db):
                        continue
                    err = (rem + eq_db)[in_band]
                    cost = float(np.sqrt(np.mean(err ** 2 + 1.5 * np.minimum(err, 0.0) ** 2)))
                    if cost < best[0]:
                        best = (cost, Cut(round(fc, 1), round(float(g), 2), q, sample_rate=sample_rate), h_eq, h_eq_img)
            if best[1] is None:
                break
            if side in hold_res_by_side:
                next_db = 20.0 * np.log10(np.maximum(np.abs(cur_h[side] * best[2]), 1e-12))
                bef = np.sqrt(np.mean((hold_res_by_side[side][:, in_band] + prev_db[None, in_band]) ** 2, axis=1))
                aft = np.sqrt(np.mean((hold_res_by_side[side][:, in_band] + next_db[None, in_band]) ** 2, axis=1))
                if float(np.mean(aft)) > float(np.mean(bef)) + 0.15:
                    break
            cuts_out[side].append(best[1])
            cur_h[side] = cur_h[side] * best[2]
            img_h[side] = img_h[side] * best[3]

    report = {}
    for side in ("left", "right"):
        fin_db = 20.0 * np.log10(np.maximum(np.abs(cur_h[side]), 1e-12))
        report[side] = dict(
            cuts=[asdict(c) for c in cuts_out[side]],
            peak_before_db=round(float(np.max(consensus_by_side[side][in_band])), 2),
            peak_after_db=round(float(np.max((consensus_by_side[side] + fin_db)[in_band])), 2),
        )
    lr_ph = float(np.max(np.abs(np.angle(img_h["left"] * np.conj(img_h["right"]), deg=True))))
    report["hf_stereo_phase_diff_deg"] = round(lr_ph, 2)
    return dict(cuts=cuts_out, report=report)


def _evaluate_boundary_cuts_on_seats(
    hz: np.ndarray,
    h_seats: np.ndarray,
    cuts: dict[str, list[Cut]],
    *,
    sample_rate: int = 48000,
    band_hz: tuple[float, float] = (250.0, 600.0),
) -> dict:
    f = np.asarray(hz, dtype=float)
    lo_w = max(120.0, band_hz[0] * 0.72)
    hi_w = min(float(f[-1]), band_hz[1] * 2.0)
    wide = (f >= lo_w) & (f <= hi_w)
    f_w = f[wide]
    log_f = np.geomspace(lo_w, hi_w, 120)
    in_band = (log_f >= band_hz[0]) & (log_f <= band_hz[1])
    anchors = (log_f <= band_hz[0] * 0.96) | (log_f >= band_hz[1] * 1.08)
    x_log = np.log2(log_f)
    out = {}
    for s_idx, side in enumerate(("left", "right")):
        h_eq = np.ones_like(log_f, dtype=complex)
        for c in cuts.get(side, []):
            sos = peaking_biquad_sos(c.frequency_hz, c.gain_db, c.q, fs=sample_rate)
            _, hc = signal.sosfreqz(sos, worN=log_f, fs=sample_rate)
            h_eq = h_eq * hc
        eq_db = 20.0 * np.log10(np.maximum(np.abs(h_eq), 1e-12))
        bef_rms, aft_rms, max_dips = [], [], []
        for k in range(h_seats.shape[0]):
            m_sm = _power_smooth_to_log(f_w, h_seats[k, s_idx, wide], log_f, oct_bw=1.0 / 6.0)
            slope, intercept = np.polyfit(x_log[anchors], m_sm[anchors], 1)
            res = m_sm - (slope * x_log + intercept)
            r0 = res[in_band]
            r1 = (res + eq_db)[in_band]
            bef_rms.append(float(np.sqrt(np.mean(r0 ** 2))))
            aft_rms.append(float(np.sqrt(np.mean(r1 ** 2))))
            max_dips.append(float(np.max(np.maximum(0.0, np.minimum(r0, 0.0) - np.minimum(r1, 0.0)))))
        out[side] = dict(
            mean_rms_before_db=round(float(np.mean(bef_rms)), 3),
            mean_rms_after_db=round(float(np.mean(aft_rms)), 3),
            improvement_db=round(float(np.mean(bef_rms) - np.mean(aft_rms)), 3),
            max_new_dip_db=round(float(np.max(max_dips)) if max_dips else 0.0, 3),
        )
    return out


def fit_room_from_session(
    cfg: SpeakerConfig,
    session_dir: Path,
    out_dir: Path,
    *,
    banks_dir: Path | None = None,
    include_boundary_eq: bool | None = None,
    cal_file: Path | None = None,
    require_independent_test: bool = False,
) -> dict:
    """Ingest verified indoor session, fit MIMO bass all-pass + cuts & optional boundary cuts."""
    fs = cfg.sample_rate
    sdir = Path(session_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sess = json.loads((sdir / "indoor-session.json").read_text(encoding="utf-8"))
    bdir = Path(banks_dir) if banks_dir is not None else Path(sess["banks_dir"])
    bank_fp = load_bank_fingerprint(cfg, bdir)
    assert_bank_fingerprint_matches(sess.get("bank_fingerprint"), bank_fp, "room-eq fitting")
    main_db = float(sess["main_db"])
    conv_d = float(sess["loopback_config"]["converter_delay_samples"])
    lb_gain = float(sess["loopback_config"].get("drive_gain", sess["loopback_config"].get("loopback_gain", 0.25)))

    for rel, expected_h in sess.get("files", {}).items():
        p = sdir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing indoor recording: {p}")
        if sha256_file(p) != expected_h:
            raise ValueError(f"Checksum mismatch on indoor recording: {rel}")

    eff_cal = cal_file if cal_file is not None else cfg.cal_file_path()
    cal_tuple = None
    cal_meta = dict(applied=False, file=None)
    if eff_cal is not None and Path(eff_cal).is_file():
        cal_tuple = calibration.load_calibration_curve(Path(eff_cal))
        cal_meta = dict(applied=True, file=str(eff_cal))
    elif sess.get("mode") == "live" and cfg.hardware.microphone.cal_file:
        raise FileNotFoundError(f"Live indoor session requires configured mic calibration file: {eff_cal}")

    mimo_cfg = cfg.room.mimo_bass
    bnd_cfg = cfg.room.boundary_eq
    do_bnd = bnd_cfg.enabled if include_boundary_eq is None else bool(include_boundary_eq)

    hz_lo = min(24.0, mimo_cfg.band_hz[0] - 1.0)
    hz_hi = max(1200.5, bnd_cfg.band_hz[1] * 2.0 + 1.0)
    hz_grid = np.arange(hz_lo, hz_hi, 0.5)
    stim = {
        side: outdoor.prepare_sum_stimulus(cfg, bdir, side, seconds=6.0, main_db=main_db)
        for side in ("left", "right")
    }

    seat_h = {}
    for seat, info in sess["completed"].items():
        if info.get("passed") is False or not all(info["qc"][s].get("passed", False) for s in ("left", "right")):
            continue
        pair_arr = np.zeros((2, len(hz_grid)), dtype=complex)
        for s_idx, side in enumerate(("left", "right")):
            _, ref_sw, s_meta = stim[side]
            peak = float(np.max(np.abs(ref_sw)))
            lb_drive = (ref_sw * (lb_gain / max(peak, 1e-12))).astype(np.float32)
            reps = int(info["qc"][side]["repeats"])
            fir_origin = int(s_meta.get("fir_origin_samples", 0))
            hs, decs_side = [], []
            for r in range(1, reps + 1):
                mic = load_wav_mono(sdir / f"seats/{seat}/{side}_r{r}_mic.wav", expected_fs=fs)
                lb = load_wav_mono(sdir / f"seats/{seat}/{side}_r{r}_lb.wav", expected_fs=fs)
                tm = measure_loopback_offset(lb, lb_drive, converter_delay_samples=conv_d)
                dec = deconvolve_linear(
                    mic,
                    ref_sw,
                    sweep_hz=tuple(s_meta["sweep_hz"]),
                    origin_samples=tm["total_origin_samples"],
                    lead_s=s_meta["lead_s"],
                    fs=fs,
                )
                decs_side.append(dec)
                direct_idx = find_direct_arrival_index(dec["ir"], search_start=fir_origin, search_ms=60.0, fs=fs)
                avail_pre_ms = max(15.0, (direct_idx / float(fs)) * 1000.0 - 5.0)
                pre_cap = 250.0 if fir_origin >= 16384 else 100.0
                hi = gate_impulse_response(
                    dec["ir"], hz_grid, direct_idx=direct_idx, pre_ms=min(pre_cap, avail_pre_ms), post_ms=500.0, fs=fs
                )
                if cal_tuple is not None:
                    hi = calibration.apply_cal_curve(hz_grid, hi, cal_tuple[0], cal_tuple[1])
                hs.append(hi)
            _, sub_bad, _, _ = _eval_indoor_subbands(cfg, decs_side, fir_origin=fir_origin)
            if sub_bad:
                raise ValueError(f"Indoor recording {seat}/{side} failed independent sub-band QC: {'; '.join(sub_bad)}")
            if len(hs) >= 2:
                chk_m = (hz_grid >= 35.0) & (hz_grid <= 1000.0)
                h0_c = hs[0][chk_m]
                for rep_i, hk_all in enumerate(hs[1:], 2):
                    hk_c = hk_all[chk_m]
                    if float(np.real(np.sum(hk_c * np.conj(h0_c)))) <= 0.0:
                        raise ValueError(f"Indoor repeat polarity inversion on {seat}/{side} repeats 1 & {rep_i}")
                    den = np.maximum(np.maximum(np.abs(h0_c), np.abs(hk_c)), 1e-12)
                    cdiff = float(np.median(20.0 * np.log10(np.maximum(np.abs(hk_c - h0_c) / den, 1e-9))))
                    if cdiff > -10.0:
                        raise ValueError(f"Indoor repeat complex mismatch ({cdiff:.1f} dB) on {seat}/{side}")
            pair_arr[s_idx] = np.mean(np.stack(hs, axis=0), axis=0)
        seat_h[seat] = pair_arr

    if not seat_h:
        raise ValueError("No passed completed indoor seats found in session")

    seats_cfg = cfg.room.seats
    train_names = [s for s in seats_cfg.train if s in seat_h]
    val_names = [s for s in seats_cfg.validation if s in seat_h]
    test_names = [s for s in seats_cfg.test if s in seat_h]
    hold_names = val_names + test_names
    if not train_names:
        raise ValueError(f"No training seats ({seats_cfg.train}) found in completed seats {list(seat_h.keys())}")
    if require_independent_test:
        if not seats_cfg.test:
            raise ValueError("require_independent_test=True requires non-empty room.seats.test in speaker.yaml")
        missing_tr = [s for s in seats_cfg.train if s not in train_names]
        missing_va = [s for s in seats_cfg.validation if s not in val_names]
        missing_te = [s for s in seats_cfg.test if s not in test_names]
        if missing_tr or missing_va or missing_te:
            raise ValueError(
                f"Strict 3-way validation requires all configured seats "
                f"(missing train={missing_tr}, validation={missing_va}, test={missing_te})"
            )

    h_train = np.stack([seat_h[s] for s in train_names], axis=0)
    h_val = np.stack([seat_h[s] for s in val_names], axis=0) if val_names else None
    h_test = np.stack([seat_h[s] for s in test_names], axis=0) if test_names else None
    h_hold = np.stack([seat_h[s] for s in hold_names], axis=0) if hold_names else None

    bass_mask = hz_grid <= (mimo_cfg.band_hz[1] + 10.0)
    if mimo_cfg.enabled:
        sol, mimo_train = room_mimo.mimo_fit(hz_grid[bass_mask], h_train[:, :, bass_mask], mimo_cfg=mimo_cfg, sample_rate=fs)
    else:
        sol = room_mimo.MimoSolution(cuts={"left": (), "right": ()}, allpass={"left": (), "right": ()}, sample_rate=fs)
        mimo_train = room_mimo.evaluate_mimo(sol, hz_grid[bass_mask], h_train[:, :, bass_mask], mimo_cfg=mimo_cfg, sample_rate=fs)
    mimo_val = room_mimo.evaluate_mimo(sol, hz_grid[bass_mask], h_val[:, :, bass_mask], mimo_cfg=mimo_cfg, sample_rate=fs) if h_val is not None else None
    mimo_test = room_mimo.evaluate_mimo(sol, hz_grid[bass_mask], h_test[:, :, bass_mask], mimo_cfg=mimo_cfg, sample_rate=fs) if h_test is not None else None
    mimo_hold = room_mimo.evaluate_mimo(sol, hz_grid[bass_mask], h_hold[:, :, bass_mask], mimo_cfg=mimo_cfg, sample_rate=fs) if h_hold is not None else None

    z_mimo_full = room_mimo.mimo_response(sol, hz_grid, sample_rate=fs)
    h_train_post = h_train * z_mimo_full[None, :, :]
    h_val_post = (h_val * z_mimo_full[None, :, :]) if h_val is not None else None
    h_test_post = (h_test * z_mimo_full[None, :, :]) if h_test is not None else None

    f_img_check = np.geomspace(300.0, min(4000.0, 0.45 * fs), 128)
    base_img_h = room_mimo.mimo_response(sol, f_img_check, sample_rate=fs)
    primary = seats_cfg.primary
    center_tr_idx = train_names.index(primary) if primary in train_names else None
    boundary = (
        fit_boundary_cuts(
            hz_grid,
            h_train_post,
            h_val_post,
            sample_rate=fs,
            boundary_cfg=bnd_cfg,
            base_img_h=base_img_h,
            center_train_index=center_tr_idx,
        )
        if do_bnd
        else dict(cuts={"left": [], "right": []}, report={})
    )
    bnd_report = dict(boundary["report"])
    if do_bnd and h_val_post is not None:
        bnd_report["validation_eval"] = _evaluate_boundary_cuts_on_seats(
            hz_grid, h_val_post, boundary["cuts"], sample_rate=fs, band_hz=bnd_cfg.band_hz
        )
    if do_bnd and h_test_post is not None:
        bnd_report["untouched_test_eval"] = _evaluate_boundary_cuts_on_seats(
            hz_grid, h_test_post, boundary["cuts"], sample_rate=fs, band_hz=bnd_cfg.band_hz
        )

    per_seat_comparison = {}
    for seat_name in [s for s in seats_cfg.all_seats if s in seat_h] + [s for s in seat_h if s not in seats_cfg.all_seats]:
        role = (
            "train" if seat_name in train_names
            else "validation" if seat_name in val_names
            else "test" if seat_name in test_names
            else "other"
        )
        h_s = seat_h[seat_name][None, :, :]
        m_s = room_mimo.evaluate_mimo(sol, hz_grid[bass_mask], h_s[:, :, bass_mask], mimo_cfg=mimo_cfg, sample_rate=fs)
        h_s_post = h_s * z_mimo_full[None, :, :]
        b_s = (
            _evaluate_boundary_cuts_on_seats(hz_grid, h_s_post, boundary["cuts"], sample_rate=fs, band_hz=bnd_cfg.band_hz)
            if do_bnd
            else None
        )
        per_seat_comparison[seat_name] = dict(split_role=role, mimo_bass=m_s, boundary_eq=b_s)

    complete_3way = bool(
        len(train_names) == len(seats_cfg.train)
        and len(val_names) == len(seats_cfg.validation)
        and len(test_names) == len(seats_cfg.test)
        and len(seats_cfg.test) > 0
    )
    test_issues = []
    if not complete_3way:
        test_issues.append(
            f"incomplete 3-way split (train={len(train_names)}/{len(seats_cfg.train)}, "
            f"val={len(val_names)}/{len(seats_cfg.validation)}, test={len(test_names)}/{len(seats_cfg.test)})"
        )
    if mimo_test is not None:
        if float(mimo_test["max_seat_regression_db"]) > 0.50:
            test_issues.append(f"MIMO bass regressed untouched test seat by +{mimo_test['max_seat_regression_db']:.2f} dB")
        if float(mimo_test["final_score_db"]) > float(mimo_test["baseline_score_db"]) + 0.15:
            test_issues.append(
                f"MIMO bass worsened untouched test score ({mimo_test['baseline_score_db']:.2f} -> {mimo_test['final_score_db']:.2f} dB)"
            )
        if float(mimo_test["added_deficit_db"]) > 1.0:
            test_issues.append(f"MIMO bass added +{mimo_test['added_deficit_db']:.2f} dB deficit on untouched test seats")
    if do_bnd and "untouched_test_eval" in bnd_report:
        for side_t in ("left", "right"):
            imp_t = float(bnd_report["untouched_test_eval"][side_t]["improvement_db"])
            if imp_t < -0.15:
                test_issues.append(f"boundary EQ worsened untouched test {side_t} RMS by {-imp_t:.2f} dB")
    if primary in per_seat_comparison:
        c_m = per_seat_comparison[primary]["mimo_bass"]
        if float(c_m["max_seat_regression_db"]) > 0.50:
            test_issues.append(f"MIMO bass regressed primary seat by +{c_m['max_seat_regression_db']:.2f} dB")
        if float(c_m["added_deficit_db"]) > 1.0:
            test_issues.append(f"MIMO bass added +{c_m['added_deficit_db']:.2f} dB deficit at primary seat")
        c_b = per_seat_comparison[primary]["boundary_eq"]
        if c_b is not None:
            for side_c in ("left", "right"):
                if float(c_b[side_c]["improvement_db"]) < -0.35:
                    test_issues.append(f"boundary EQ worsened primary {side_c} RMS by {-c_b[side_c]['improvement_db']:.2f} dB")
                if float(c_b[side_c]["max_new_dip_db"]) > 1.50:
                    test_issues.append(f"boundary EQ introduced -{c_b[side_c]['max_new_dip_db']:.2f} dB dip at primary {side_c}")

    independent_test_passed = bool(complete_3way and len(test_issues) == 0)

    payload = dict(
        project=cfg.project.slug,
        sample_rate=fs,
        banks_dir=str(bdir),
        bank_fingerprint=bank_fp,
        primary_seat=primary,
        train_seats=train_names,
        validation_seats=val_names,
        test_seats=test_names,
        holdout_seats=hold_names,
        independent_test_evaluated=complete_3way,
        independent_test_sufficient=complete_3way,
        independent_test_passed=independent_test_passed,
        independent_test_issues=test_issues,
        per_seat_comparison=per_seat_comparison,
        geometry=sess.get("geometry", {}),
        mimo_bass=dict(
            train=mimo_train,
            validation=mimo_val,
            test=mimo_test,
            holdout=mimo_hold,
            solution=sol.to_dict(),
        ),
        boundary_eq=bnd_report,
        mic_calibration=cal_meta,
        playback_authorized=False,
    )
    atomic_json(out / "room-solution.json", payload)
    return payload


def _wcal_ways(cfg: SpeakerConfig) -> tuple[str, ...]:
    """Select the top 2 ways (or single way for 1-way speakers) for foam windscreen calibration."""
    if cfg.n_ways >= 2:
        return (cfg.ways[-2].id, cfg.ways[-1].id)
    return (cfg.ways[-1].id,)


def fit_windscreen_cal(
    cfg: SpeakerConfig,
    wcal_dir: Path,
    *,
    max_arrival_shift_samples: float = 1.5,
    max_within_stage_drift_top_samples: float = 0.35,
    max_within_stage_drift_mid_samples: float = 0.60,
    max_overlap_rms_db: float = 1.0,
    max_repeat_rms_db: float = 0.50,
) -> dict:
    """Fit smooth anechoic-gated foam windscreen transfer curve (H_screen / H_bare in dB)."""
    fs = cfg.sample_rate
    wdir = Path(wcal_dir)
    sess = json.loads((wdir / "wcal-session.json").read_text(encoding="utf-8"))
    main_db = float(sess["main_db"])
    conv_d = float(sess["loopback_config"]["converter_delay_samples"])
    lb_gain = float(sess["loopback_config"].get("drive_gain", sess["loopback_config"].get("loopback_gain", 0.25)))
    repeats = int(sess["repeats"])
    w_list = tuple(sess.get("ways", _wcal_ways(cfg)))
    for stg in ("on", "off"):
        if stg not in sess.get("stages", {}) or not sess["stages"][stg].get("passed"):
            raise ValueError(f"Windscreen calibration requires passed 'on' and 'off' stages (missing/failed: {stg!r})")

    hz = np.geomspace(200.0, min(20000.0, 0.44 * fs), 96)
    mag_stage: dict[str, dict[str, np.ndarray]] = {"on": {}, "off": {}}
    arrivals: dict[str, dict[str, list[float]]] = {"on": {}, "off": {}}
    within_drift: dict[str, dict[str, float]] = {"on": {}, "off": {}}
    rep_spreads_db: list[np.ndarray] = []

    top_way = w_list[-1]
    mid_way = w_list[0] if len(w_list) >= 2 else None

    for stg in ("on", "off"):
        for wid in w_list:
            sw, meta = synthesize_sweep(cfg, wid, main_db=main_db)
            lb_ref = sw * (lb_gain / max(float(np.max(np.abs(sw))), 1e-12))
            mags, arrs, irs = [], [], []
            for rep in range(1, repeats + 1):
                mic = load_wav_mono(wdir / f"wcal/{stg}/{wid}_r{rep}_mic.wav", expected_fs=fs)
                lb = load_wav_mono(wdir / f"wcal/{stg}/{wid}_r{rep}_lb.wav", expected_fs=fs)
                tm = measure_loopback_offset(lb, lb_ref, converter_delay_samples=conv_d)
                dec = deconvolve_linear(
                    mic,
                    sw,
                    sweep_hz=tuple(meta["sweep_hz"]),
                    origin_samples=tm["total_origin_samples"],
                    lead_s=meta["lead_s"],
                    fs=fs,
                )
                d_idx = find_direct_arrival_index(dec["ir"], search_start=0, search_ms=40.0, fs=fs)
                arrs.append(subsample_arrival_index(dec["ir"], search_start=0, search_ms=40.0, fs=fs))
                irs.append(dec["ir"])
                hg = fdw_transfer_from_ir(
                    dec["ir"],
                    hz,
                    direct_idx=d_idx,
                    pre_ms=1.2,
                    pre_ms_wide=2.0,
                    wide_post_ms=8.0,
                    tight_post_ms=2.5,
                    blend_hz=(600.0, 1400.0),
                    fs=fs,
                )
                mags.append(np.abs(hg))

            worst_d = 0.0
            for r_ir in irs[1:]:
                dr, pol_ok = direct_ir_drift_samples(irs[0], r_ir, search_start=0, search_ms=40.0, win_ms=3.0, fs=fs)
                if not pol_ok:
                    worst_d = max(abs(worst_d), 99.0)
                elif abs(dr) > abs(worst_d):
                    worst_d = dr
            within_drift[stg][wid] = round(float(worst_d), 4)

            mag_arr = np.stack(mags, axis=0)
            rms_mag = np.sqrt(np.mean(mag_arr ** 2, axis=0))
            mag_stage[stg][wid] = rms_mag
            arrivals[stg][wid] = arrs
            if len(mags) >= 2:
                sw_p = cfg.way(wid).sweep
                b_m = (hz >= max(300.0, sw_p.start_hz * 1.4)) & (hz <= min(float(hz[-1]), sw_p.end_hz * 0.9))
                if np.any(b_m):
                    diff_r = 20.0 * np.log10(np.maximum(mag_arr[:, b_m], 1e-12) / np.maximum(rms_mag[None, b_m], 1e-12))
                    rep_spreads_db.append(diff_r.reshape(-1))

    t_shift_samples = float(np.mean(arrivals["on"][top_way]) - np.mean(arrivals["off"][top_way]))
    t_shift_mm = t_shift_samples / float(fs) * 343.0 * 1000.0
    r_top_db = 20.0 * np.log10(np.maximum(mag_stage["on"][top_way], 1e-12) / np.maximum(mag_stage["off"][top_way], 1e-12))

    ov_rms_db = 0.0
    if mid_way is not None:
        r_mid_db = 20.0 * np.log10(np.maximum(mag_stage["on"][mid_way], 1e-12) / np.maximum(mag_stage["off"][mid_way], 1e-12))
        sw_m = cfg.way(mid_way).sweep
        sw_t = cfg.way(top_way).sweep
        ov_lo = max(sw_t.start_hz * 1.35, 1200.0)
        ov_hi = min(sw_m.end_hz * 0.85, 5000.0)
        if ov_hi <= ov_lo * 1.2:
            ov_lo, ov_hi = 1800.0, 3500.0
        ov_m = (hz >= ov_lo) & (hz <= ov_hi)
        if np.any(ov_m):
            ov_rms_db = float(np.sqrt(np.mean((r_mid_db[ov_m] - r_top_db[ov_m]) ** 2)))
        u = np.clip(np.log(hz / ov_lo) / math.log(ov_hi / ov_lo), 0.0, 1.0)
        w_t = np.sin(0.5 * np.pi * u) ** 2
        raw_db = (1.0 - w_t) * r_mid_db + w_t * r_top_db
    else:
        raw_db = r_top_db

    repeat_rms_db = float(np.sqrt(np.mean(np.concatenate(rep_spreads_db) ** 2))) if rep_spreads_db else 0.0

    base_m = (hz >= 200.0) & (hz <= 400.0)
    baseline_offset_db = float(np.median(raw_db[base_m])) if np.any(base_m) else 0.0
    anchored = raw_db - baseline_offset_db

    pts_per_oct = len(hz) / math.log2(float(hz[-1]) / float(hz[0]))
    sigma = max(0.8, 0.42 * (1.0 / 6.0) * pts_per_oct)
    smooth_db = ndimage.gaussian_filter1d(anchored, sigma=sigma, mode="nearest")
    taper = np.clip(np.log(hz / 300.0) / math.log(600.0 / 300.0), 0.0, 1.0)
    final_db = smooth_db * (np.sin(0.5 * np.pi * taper) ** 2)

    issues = []
    for stg in ("on", "off"):
        if abs(within_drift[stg][top_way]) > max_within_stage_drift_top_samples:
            issues.append(f"{stg}/{top_way} repeat drift {within_drift[stg][top_way]:+.3f} samp > {max_within_stage_drift_top_samples}")
        if mid_way is not None and abs(within_drift[stg][mid_way]) > max_within_stage_drift_mid_samples:
            issues.append(f"{stg}/{mid_way} repeat drift {within_drift[stg][mid_way]:+.3f} samp > {max_within_stage_drift_mid_samples}")
    if abs(t_shift_samples) > max_arrival_shift_samples:
        issues.append(f"tripod moved between ON and OFF ({t_shift_samples:+.2f} samples / {t_shift_mm:+.1f} mm)")
    if mid_way is not None and ov_rms_db > max_overlap_rms_db:
        issues.append(f"{mid_way} vs {top_way} overlap mismatch ({ov_rms_db:.2f} dB RMS > {max_overlap_rms_db:.1f} dB)")
    if repeat_rms_db > max_repeat_rms_db:
        issues.append(f"within-stage repeat spread {repeat_rms_db:.2f} dB RMS > {max_repeat_rms_db:.2f} dB")
    passed = len(issues) == 0

    max_abs_dev = float(np.max(np.abs(final_db)))
    effect_exceeds_repeatability = bool(passed and max_abs_dev > max(0.5, 3.0 * repeat_rms_db))

    cal_txt = wdir / "windscreen-cal.txt"
    if passed:
        cal_lines = [
            f"# {cfg.project.name} Indoor Foam Windscreen Calibration (H_screen / H_bare in dB)",
            f"# Generated UTC: {datetime.now(timezone.utc).isoformat()}",
            f"# Stationarity shift ({top_way}): {t_shift_samples:+.3f} samples ({t_shift_mm:+.1f} mm) | overlap RMS: {ov_rms_db:.3f} dB | repeat RMS: {repeat_rms_db:.3f} dB",
            "20.00 0.0000",
        ]
        for f_v, d_v in zip(hz, final_db):
            cal_lines.append(f"{float(f_v):.2f} {float(d_v):+.4f}")
        cal_txt.write_text("\n".join(cal_lines) + "\n", encoding="utf-8")
        cal_file_str: str | None = str(cal_txt)
        cal_sha: str | None = sha256_file(cal_txt)
    else:
        cal_txt.unlink(missing_ok=True)
        cal_file_str = None
        cal_sha = None

    summary_pts = {
        f"{int(fk)}Hz": round(float(np.interp(math.log(fk), np.log(hz), final_db)), 3)
        for fk in (500, 1000, 2000, 4000, 8000, 12000, 16000, 20000)
        if fk <= float(hz[-1])
    }
    report = dict(
        passed=passed,
        issues=issues,
        ways=list(w_list),
        cal_file=cal_file_str,
        cal_sha256=cal_sha,
        top_way_arrival_shift_samples=round(t_shift_samples, 3),
        top_way_arrival_shift_mm=round(t_shift_mm, 2),
        within_stage_drift_samples=within_drift,
        within_stage_repeat_rms_db=round(repeat_rms_db, 3),
        overlap_rms_db=round(ov_rms_db, 3),
        baseline_offset_db=round(baseline_offset_db, 3),
        attenuation_db=summary_pts,
        max_abs_dev_db=round(max_abs_dev, 3),
        effect_exceeds_repeatability=effect_exceeds_repeatability,
        recommended_to_apply=effect_exceeds_repeatability,
    )
    atomic_json(wdir / "windscreen-cal.json", report)
    return report


def run_windscreen_cal(
    cfg: SpeakerConfig,
    out_dir: Path,
    *,
    stage: str = "both",
    repeats: int = 2,
    main_db: float | None = None,
    confirm: bool = False,
    min_snr_db: float = 22.0,
    max_repeat_diff_db: float = 0.8,
    engine_factory=None,
    prompt_fn=None,
    live_fsync: bool = True,
) -> dict:
    """Stationary 1 m windscreen ON vs OFF calibration using top 2 ways."""
    if stage not in ("on", "off", "both"):
        raise ValueError(f"Expected stage in ('on', 'off', 'both'), got {stage!r}")
    if confirm and stage == "both":
        raise ValueError("w-cal --confirm cannot run both stages without pausing to remove windscreen")
    fs = cfg.sample_rate
    eff_main = cfg.measurement.outdoor.default_main_db if main_db is None else float(main_db)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if engine_factory is None and prompt_fn is None and not confirm and not sys.stdin.isatty():
        raise ValueError("Live windscreen calibration requires an interactive terminal (or --stage on/off --confirm)")
    ask = input if prompt_fn is None else prompt_fn

    w_list = _wcal_ways(cfg)
    lb_dict = asdict(cfg.hardware.loopback)
    sess_path = out / "wcal-session.json"
    if sess_path.is_file():
        sess = json.loads(sess_path.read_text(encoding="utf-8"))
        if engine_factory is None and sess.get("mode") != "live":
            raise ValueError("Refusing to resume non-live w-cal session on live hardware")
        if abs(float(sess["main_db"]) - eff_main) > 0.05:
            raise ValueError(f"w-cal main_db mismatch: {sess['main_db']} vs {eff_main}")
        if int(sess["repeats"]) != int(repeats):
            raise ValueError(f"w-cal repeats mismatch: {sess['repeats']} vs {repeats}")
        if sess.get("loopback_config") != lb_dict:
            raise ValueError("w-cal loopback_config mismatch")
    else:
        sess = dict(
            version=1,
            project=cfg.project.slug,
            sample_rate=fs,
            ways=list(w_list),
            mode="live" if engine_factory is None else "simulated-live",
            created_utc=datetime.now(timezone.utc).isoformat(),
            main_db=eff_main,
            repeats=int(repeats),
            loopback_config=lb_dict,
            stages={},
            files={},
        )
        atomic_json(sess_path, sess, fsync=live_fsync)

    sess.pop("fit", None)
    (out / "windscreen-cal.txt").unlink(missing_ok=True)
    atomic_json(sess_path, sess, fsync=live_fsync)

    stages_to_run = ("on", "off") if stage == "both" else (stage,)
    sweeps = {w: synthesize_sweep(cfg, w, main_db=eff_main) for w in w_list}
    right_outs = cfg.outputs_for_side("right")

    def _save_wav(rel: str, data: np.ndarray) -> None:
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(p, fs, np.asarray(data, dtype=np.float32))
        sess["files"][rel] = sha256_file(p)

    for stg in stages_to_run:
        if not confirm:
            msg = (
                f"Stage 1/2 (Windscreen ON): Set {cfg.hardware.microphone.model} ~1 m on Right axis with FOAM ON. Press Enter: "
                if stg == "on"
                else f"Stage 2/2 (Bare {cfg.hardware.microphone.model}): Slide FOAM OFF without moving tripod! Press Enter: "
            )
            if ask(msg).strip().lower() == "q":
                atomic_json(sess_path, sess, fsync=live_fsync)
                return sess

        raw_takes: dict[str, list[dict]] = {}
        ctx = open_audio_loopback(cfg) if engine_factory is None else nullcontext((engine_factory(cfg), lambda: None, {"mode": "injected"}))
        with ctx as (eng, guard, _):
            for w in w_list:
                sw, _ = sweeps[w]
                w_takes = []
                for _ in range(repeats):
                    guard()
                    take = eng.take(sw, right_outs[w], ref_wave=sw, compute_timing=False)
                    guard()
                    w_takes.append(take)
                raw_takes[w] = w_takes

        stg_qc = {}
        stg_issues = []
        for idx_w, w in enumerate(w_list):
            sw, meta = sweeps[w]
            sw_p = cfg.way(w).sweep
            band = (max(200.0, sw_p.start_hz * 1.3), min(0.42 * fs, sw_p.end_hz * 0.9))
            decs, corrs, lags, snrs = [], [], [], []
            for rep, take in enumerate(raw_takes[w], 1):
                if take["timing"] is None:
                    take["timing"] = measure_loopback_offset(
                        take["loopback"],
                        take["loopback_drive"],
                        converter_delay_samples=cfg.hardware.loopback.converter_delay_samples,
                    )
                _save_wav(f"wcal/{stg}/{w}_r{rep}_mic.wav", take["mic"])
                _save_wav(f"wcal/{stg}/{w}_r{rep}_lb.wav", take["loopback"])
                dec = deconvolve_linear(
                    take["mic"],
                    sw,
                    sweep_hz=tuple(meta["sweep_hz"]),
                    origin_samples=take["timing"]["total_origin_samples"],
                    lead_s=meta["lead_s"],
                    fs=fs,
                )
                decs.append(dec)
                corrs.append(float(take["timing"]["correlation"]))
                lags.append(float(take["timing"]["measured_lag_samples"]))
                ib = (dec["freq"] >= band[0]) & (dec["freq"] <= band[1]) & (dec["power_rel"] >= 1e-4)
                snrs.append(float(np.median(dec["snr_db"][ib])) if np.any(ib) else -99.0)

            rep_diff, rep_drift, rep_pol_ok = 0.0, 0.0, True
            if len(decs) >= 2:
                ib = (decs[0]["freq"] >= band[0]) & (decs[0]["freq"] <= band[1]) & (decs[0]["power_rel"] >= 1e-4)
                if np.any(ib):
                    m0 = 20.0 * np.log10(np.maximum(np.abs(decs[0]["H"][ib]), 1e-12))
                    m1 = 20.0 * np.log10(np.maximum(np.abs(decs[1]["H"][ib]), 1e-12))
                    rep_diff = float(np.median(np.abs(m1 - m0)))
                for dk in decs[1:]:
                    dr, pok = direct_ir_drift_samples(decs[0]["ir"], dk["ir"], search_start=0, search_ms=40.0, win_ms=3.0, fs=fs)
                    if not pok:
                        rep_pol_ok = False
                    if abs(dr) > abs(rep_drift):
                        rep_drift = dr
            lag_span = float(max(lags) - min(lags)) if lags else 0.0
            max_w_drift = 0.35 if idx_w == len(w_list) - 1 else 0.60
            w_issues = []
            if min(corrs) < 0.99:
                w_issues.append(f"weak loopback corr {min(corrs):.4f}")
            if lag_span > 0.20:
                w_issues.append(f"loopback jitter {lag_span:.3f} samp")
            if min(snrs) < min_snr_db:
                w_issues.append(f"low SNR {min(snrs):.1f} dB < {min_snr_db:.0f} dB")
            if rep_diff > max_repeat_diff_db:
                w_issues.append(f"repeat diff {rep_diff:.2f} dB > {max_repeat_diff_db:.1f} dB")
            if len(decs) >= 2 and not rep_pol_ok:
                w_issues.append("repeat polarity inversion")
            if len(decs) >= 2 and abs(rep_drift) > max_w_drift:
                w_issues.append(f"within-stage repeat drift {rep_drift:+.3f} samp > {max_w_drift}")
            stg_qc[w] = dict(
                passed=not w_issues,
                min_snr_db=round(min(snrs), 2),
                repeat_diff_db=round(rep_diff, 3),
                repeat_drift_samples=round(rep_drift, 4),
                min_corr=round(min(corrs), 6),
                lag_span_samples=round(lag_span, 4),
                issues=w_issues,
            )
            stg_issues.extend(f"{w}: {x}" for x in w_issues)

        sess["stages"][stg] = dict(
            passed=not stg_issues,
            ways=stg_qc,
            issues=stg_issues,
            captured_utc=datetime.now(timezone.utc).isoformat(),
        )
        atomic_json(sess_path, sess, fsync=live_fsync)

    if all(sess["stages"].get(s, {}).get("passed") for s in ("on", "off")):
        sess["fit"] = fit_windscreen_cal(cfg, out)
        atomic_json(sess_path, sess, fsync=live_fsync)
    return sess


def run_center_ways_check(
    cfg: SpeakerConfig,
    out_dir: Path,
    *,
    side_mode: str = "both",
    ways: tuple[str, ...] | None = None,
    repeats: int = 2,
    main_db: float | None = None,
    level_offset_db: float = -6.0,
    confirm: bool = False,
    min_snr_db: float = 18.0,
    max_repeat_diff_db: float = 2.0,
    engine_factory=None,
    prompt_fn=None,
    live_fsync: bool = True,
) -> dict:
    """Per-way indoor check at the primary listening seat to verify assembled crossover & build presets."""
    if side_mode not in ("both", "left", "right"):
        raise ValueError(f"Expected side_mode in ('both', 'left', 'right'), got {side_mode!r}")
    fs = cfg.sample_rate
    eff_ways = cfg.way_ids if ways is None else tuple(ways)
    eff_main = cfg.measurement.outdoor.default_main_db if main_db is None else float(main_db)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if engine_factory is None and prompt_fn is None and not confirm and not sys.stdin.isatty():
        raise ValueError("Live center-ways capture requires an interactive terminal (or --confirm)")
    ask = input if prompt_fn is None else prompt_fn

    lb_dict = asdict(cfg.hardware.loopback)
    sess_path = out / "center-ways.json"
    if sess_path.is_file():
        sess = json.loads(sess_path.read_text(encoding="utf-8"))
        if engine_factory is None and sess.get("mode") != "live":
            raise ValueError("Refusing to resume non-live center-ways session on live hardware")
        if abs(float(sess["main_db"]) - eff_main) > 0.05:
            raise ValueError(f"center-ways main_db mismatch: {sess['main_db']} vs {eff_main}")
        if abs(float(sess.get("level_offset_db", -6.0)) - float(level_offset_db)) > 0.05:
            raise ValueError("center-ways level_offset_db mismatch")
        if int(sess["repeats"]) != int(repeats):
            raise ValueError("center-ways repeats mismatch")
        if sess.get("loopback_config") != lb_dict:
            raise ValueError("center-ways loopback_config mismatch")
    else:
        sess = dict(
            version=1,
            project=cfg.project.slug,
            sample_rate=fs,
            primary_seat=cfg.room.seats.primary,
            mode="live" if engine_factory is None else "simulated-live",
            created_utc=datetime.now(timezone.utc).isoformat(),
            main_db=eff_main,
            level_offset_db=float(level_offset_db),
            repeats=int(repeats),
            ways=list(eff_ways),
            loopback_config=lb_dict,
            sides={},
            files={},
        )
        atomic_json(sess_path, sess, fsync=live_fsync)

    if not confirm:
        if (
            ask(
                f"Place bare {cfg.hardware.microphone.model} at primary seat '{cfg.room.seats.primary}'. "
                f"Press Enter to sweep {side_mode} {eff_ways} (or 'q'): "
            )
            .strip()
            .lower()
            == "q"
        ):
            atomic_json(sess_path, sess, fsync=live_fsync)
            return sess

    sides_to_run = ("left", "right") if side_mode == "both" else (side_mode,)
    sweeps = {w: synthesize_sweep(cfg, w, main_db=eff_main, level_offset_db=level_offset_db) for w in eff_ways}

    def _save_wav(rel: str, data: np.ndarray) -> None:
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(p, fs, np.asarray(data, dtype=np.float32))
        sess["files"][rel] = sha256_file(p)

    raw_takes: dict[tuple[str, str], list[dict]] = {}
    ctx = open_audio_loopback(cfg) if engine_factory is None else nullcontext((engine_factory(cfg), lambda: None, {"mode": "injected"}))
    with ctx as (eng, guard, _):
        for side in sides_to_run:
            omap = cfg.outputs_for_side(side)
            for w in eff_ways:
                sw, _ = sweeps[w]
                w_takes = []
                for _ in range(repeats):
                    guard()
                    take = eng.take(sw, omap[w], ref_wave=sw, compute_timing=False)
                    guard()
                    w_takes.append(take)
                raw_takes[(side, w)] = w_takes

    for side in sides_to_run:
        side_qc = {}
        side_issues = []
        for w in eff_ways:
            sw, meta = sweeps[w]
            sw_p = cfg.way(w).sweep
            band = (max(25.0, sw_p.start_hz * 1.3), min(0.42 * fs, sw_p.end_hz * 0.85))
            decs, corrs, lags, snrs = [], [], [], []
            for rep, take in enumerate(raw_takes[(side, w)], 1):
                if take["timing"] is None:
                    take["timing"] = measure_loopback_offset(
                        take["loopback"],
                        take["loopback_drive"],
                        converter_delay_samples=cfg.hardware.loopback.converter_delay_samples,
                    )
                _save_wav(f"center/{side}_{w}_r{rep}_mic.wav", take["mic"])
                _save_wav(f"center/{side}_{w}_r{rep}_lb.wav", take["loopback"])
                dec = deconvolve_linear(
                    take["mic"],
                    sw,
                    sweep_hz=tuple(meta["sweep_hz"]),
                    origin_samples=take["timing"]["total_origin_samples"],
                    lead_s=meta["lead_s"],
                    fs=fs,
                )
                decs.append(dec)
                corrs.append(float(take["timing"]["correlation"]))
                lags.append(float(take["timing"]["measured_lag_samples"]))
                ib = (dec["freq"] >= band[0]) & (dec["freq"] <= band[1]) & (dec["power_rel"] >= 1e-4)
                snrs.append(float(np.median(dec["snr_db"][ib])) if np.any(ib) else -99.0)
            rep_diff = 0.0
            if len(decs) >= 2:
                ib = (decs[0]["freq"] >= band[0]) & (decs[0]["freq"] <= band[1]) & (decs[0]["power_rel"] >= 1e-4)
                if np.any(ib):
                    m0 = 20.0 * np.log10(np.maximum(np.abs(decs[0]["H"][ib]), 1e-12))
                    m1 = 20.0 * np.log10(np.maximum(np.abs(decs[1]["H"][ib]), 1e-12))
                    rep_diff = float(np.median(np.abs(m1 - m0)))
            w_issues = []
            if min(corrs) < 0.99:
                w_issues.append(f"weak loopback corr {min(corrs):.4f}")
            if min(snrs) < min_snr_db:
                w_issues.append(f"low SNR {min(snrs):.1f} dB")
            if rep_diff > max_repeat_diff_db:
                w_issues.append(f"repeat diff {rep_diff:.2f} dB")
            side_qc[w] = dict(passed=not w_issues, min_snr_db=round(min(snrs), 2), repeat_diff_db=round(rep_diff, 3), issues=w_issues)
            side_issues.extend(f"{w}: {x}" for x in w_issues)
        sess["sides"][side] = dict(passed=not side_issues, ways=side_qc, issues=side_issues)
    atomic_json(sess_path, sess, fsync=live_fsync)
    return sess


def verify_assembled_center(
    cfg: SpeakerConfig,
    center_ways_dir: Path,
    indoor_session_dir: Path,
    *,
    banks_dir: Path | None = None,
    seat: str | None = None,
    max_rms_error_db: float = 1.5,
    max_level_offset_db: float = 1.5,
    max_band_offset_db: float = 1.5,
    max_band_balance_db: float = 1.25,
    max_phase_rms_deg: float = 25.0,
    max_timing_error_ms: float = 0.15,
    min_polarity_corr: float = 0.70,
) -> dict:
    """Compare predicted assembled N-way response (center-ways + FIRs) vs physically measured sweep."""
    fs = cfg.sample_rate
    eff_seat = cfg.room.seats.primary if seat is None else seat
    cdir = Path(center_ways_dir)
    sdir = Path(indoor_session_dir)
    csess = json.loads((cdir / "center-ways.json").read_text(encoding="utf-8"))
    isess = json.loads((sdir / "indoor-session.json").read_text(encoding="utf-8"))
    bdir = Path(banks_dir) if banks_dir is not None else Path(isess["banks_dir"])
    bank_fp = load_bank_fingerprint(cfg, bdir)
    assert_bank_fingerprint_matches(isess.get("bank_fingerprint"), bank_fp, "assembled center verification")

    if eff_seat not in isess.get("completed", {}):
        raise ValueError(f"Seat {eff_seat!r} not completed in {sdir / 'indoor-session.json'}")
    if abs(float(csess["main_db"]) - float(isess["main_db"])) > 0.05:
        raise ValueError(f"main_db mismatch between center-ways ({csess['main_db']}) and indoor session ({isess['main_db']})")

    bjson = json.loads((bdir / "design.json").read_text(encoding="utf-8"))
    fir_origin = int(bjson.get("fir_origin", (bjson.get("design", {}).get("fir_meta") or {}).get("origin", int(bjson["taps"]) // 2)))
    hz = np.geomspace(30.0, min(12000.0, 0.42 * fs), 260)
    captured_ways = [w for w in cfg.way_ids if w in csess.get("ways", ())]
    if len(captured_ways) < cfg.n_ways:
        raise ValueError(f"Assembled center verification requires all {cfg.n_ways} ways; got {captured_ways}")

    conv_c = float(csess["loopback_config"]["converter_delay_samples"])
    lb_c = float(csess["loopback_config"].get("drive_gain", csess["loopback_config"].get("loopback_gain", 0.25)))
    reps_c = int(csess["repeats"])
    lvl_c = float(csess.get("level_offset_db", -6.0))
    main_db = float(isess["main_db"])

    conv_i = float(isess["loopback_config"]["converter_delay_samples"])
    lb_i = float(isess["loopback_config"].get("drive_gain", isess["loopback_config"].get("loopback_gain", 0.25)))

    # Dynamically construct N per-way verification passbands from crossover transitions in design.json.
    xo = (bjson.get("design") or {}).get("crossover") or {}
    trans_freqs = [float(x) for x in xo.get("transition_freqs_hz", [])]
    if len(trans_freqs) != cfg.n_ways - 1:
        trans_freqs = [float(np.median(tr.grid_hz)) for tr in cfg.crossover.transitions]
    sub_lo = max(35.0, (cfg.crossover.subsonic.hz + 7.0) if cfg.crossover.subsonic.enabled else 35.0)
    edges = [sub_lo, *trans_freqs, min(10000.0, 0.38 * fs)]
    way_bands = [
        (f"{wid}_{int(round(edges[i]))}_{int(round(edges[i + 1]))}Hz", edges[i], edges[i + 1])
        for i, wid in enumerate(cfg.way_ids)
        if edges[i + 1] > edges[i] * 1.15
    ]

    sides_rep = {}
    all_passed = True
    for side in ("left", "right"):
        if not csess.get("sides", {}).get(side, {}).get("passed"):
            continue
        if not isess["completed"][eff_seat]["qc"].get(side, {}).get("passed"):
            continue
        side_taps = np.stack([load_wav_mono(bdir / f"{side}_{w}.wav", expected_fs=fs) for w in cfg.way_ids], axis=0)
        H_fir = crossover.eval_fir_bank(side_taps, hz, fs, origin=fir_origin)

        h_pred = np.zeros(len(hz), dtype=complex)
        for wi, way in enumerate(cfg.ways):
            sw, meta = synthesize_sweep(cfg, way.id, main_db=main_db, level_offset_db=lvl_c)
            lb_ref = sw * (lb_c / max(float(np.max(np.abs(sw))), 1e-12))
            pre_w = 90.0 if way.sweep.start_hz <= 60.0 else float(way.qc.wide_pre_ms if way.qc else 10.0)
            hs_w = []
            for rep in range(1, reps_c + 1):
                mic = load_wav_mono(cdir / f"center/{side}_{way.id}_r{rep}_mic.wav", expected_fs=fs)
                lb = load_wav_mono(cdir / f"center/{side}_{way.id}_r{rep}_lb.wav", expected_fs=fs)
                tm = measure_loopback_offset(lb, lb_ref, converter_delay_samples=conv_c)
                dec = deconvolve_linear(
                    mic,
                    sw,
                    sweep_hz=tuple(meta["sweep_hz"]),
                    origin_samples=tm["total_origin_samples"],
                    lead_s=meta["lead_s"],
                    fs=fs,
                )
                d_idx = find_direct_arrival_index(dec["ir"], search_start=0, search_ms=60.0, fs=fs)
                hs_w.append(gate_impulse_response(dec["ir"], hz, direct_idx=d_idx, pre_ms=pre_w, post_ms=250.0, fs=fs))
            h_pred = h_pred + np.mean(np.stack(hs_w, axis=0), axis=0) * H_fir[wi]

        _, ref_sw, s_meta = outdoor.prepare_sum_stimulus(cfg, bdir, side, seconds=6.0, main_db=main_db)
        peak_ref = float(np.max(np.abs(ref_sw)))
        lb_drive = (ref_sw * (lb_i / max(peak_ref, 1e-12))).astype(np.float32)
        reps_i = int(isess["completed"][eff_seat]["qc"][side]["repeats"])
        hs_m = []
        for rep in range(1, reps_i + 1):
            mic = load_wav_mono(sdir / f"seats/{eff_seat}/{side}_r{rep}_mic.wav", expected_fs=fs)
            lb = load_wav_mono(sdir / f"seats/{eff_seat}/{side}_r{rep}_lb.wav", expected_fs=fs)
            tm = measure_loopback_offset(lb, lb_drive, converter_delay_samples=conv_i)
            dec = deconvolve_linear(
                mic,
                ref_sw,
                sweep_hz=tuple(s_meta["sweep_hz"]),
                origin_samples=tm["total_origin_samples"],
                lead_s=s_meta["lead_s"],
                fs=fs,
            )
            d_idx = find_direct_arrival_index(dec["ir"], search_start=fir_origin, search_ms=60.0, fs=fs)
            avail_pre = max(15.0, (d_idx / float(fs)) * 1000.0 - 5.0)
            pre_cap = 250.0 if fir_origin >= 16384 else 100.0
            hs_m.append(gate_impulse_response(dec["ir"], hz, direct_idx=d_idx, pre_ms=min(pre_cap, avail_pre), post_ms=250.0, fs=fs))
        h_meas = np.mean(np.stack(hs_m, axis=0), axis=0)

        p_db = voicing.smooth_log_grid(hz, 20.0 * np.log10(np.maximum(np.abs(h_pred), 1e-12)), 1.0 / 6.0)
        m_db = voicing.smooth_log_grid(hz, 20.0 * np.log10(np.maximum(np.abs(h_meas), 1e-12)), 1.0 / 6.0)
        m_full = (hz >= sub_lo) & (hz <= min(8000.0, float(hz[-1])))
        m_low = (hz >= sub_lo) & (hz <= 1200.0)
        diff_full = m_db[m_full] - p_db[m_full]
        lvl_off_db = float(np.median(diff_full))
        rms_full = float(np.sqrt(np.mean((diff_full - lvl_off_db) ** 2)))
        rms_low = float(np.sqrt(np.mean(((m_db[m_low] - p_db[m_low]) - lvl_off_db) ** 2)))

        band_metrics = {}
        side_issues = []
        if rms_full > max_rms_error_db:
            side_issues.append(f"broadband RMS error {rms_full:.2f} dB > {max_rms_error_db:.2f} dB")
        if abs(lvl_off_db) > max_level_offset_db:
            side_issues.append(f"broadband level offset {lvl_off_db:+.2f} dB > ±{max_level_offset_db:.2f} dB")
        for b_name, f_lo, f_hi in way_bands:
            bm = (hz >= f_lo) & (hz <= f_hi)
            if not np.any(bm):
                continue
            bd = m_db[bm] - p_db[bm]
            b_off = float(np.median(bd))
            b_bal = float(b_off - lvl_off_db)
            b_rms = float(np.sqrt(np.mean((bd - b_off) ** 2)))
            b_ok = bool(abs(b_off) <= max_band_offset_db and abs(b_bal) <= max_band_balance_db and b_rms <= max_rms_error_db)
            band_metrics[b_name] = dict(
                offset_db=round(b_off, 3),
                relative_balance_db=round(b_bal, 3),
                rms_error_db=round(b_rms, 3),
                passed=b_ok,
            )
            if not b_ok:
                side_issues.append(f"band {b_name} mismatch (offset {b_off:+.2f} dB, rel {b_bal:+.2f} dB, rms {b_rms:.2f} dB)")

        m_pol = (hz >= 100.0) & (hz <= min(4000.0, float(hz[-1])))
        num_pol = float(np.real(np.sum(h_meas[m_pol] * np.conj(h_pred[m_pol]))))
        den_pol = float(np.sqrt(np.sum(np.abs(h_meas[m_pol]) ** 2) * np.sum(np.abs(h_pred[m_pol]) ** 2)))
        pol_corr = num_pol / max(den_pol, 1e-30)

        m_ph = (hz >= 60.0) & (hz <= min(8000.0, float(hz[-1])))
        p_abs = np.abs(h_pred[m_ph])
        valid_ph = p_abs >= 0.15 * float(np.median(p_abs))
        ph_diff_deg = np.angle(h_meas[m_ph][valid_ph] * np.conj(h_pred[m_ph][valid_ph]), deg=True)
        phase_rms_deg = float(np.sqrt(np.mean(ph_diff_deg ** 2))) if len(ph_diff_deg) else 180.0

        m_tm = (hz >= 200.0) & (hz <= min(8000.0, float(hz[-1])))
        f_tm = hz[m_tm]
        c_tm = h_meas[m_tm] * np.conj(h_pred[m_tm])
        taus_coarse = np.linspace(-0.015, 0.015, 1501)
        scores_c = np.abs(np.real(np.exp(2j * np.pi * taus_coarse[:, None] * f_tm[None, :]) @ c_tm))
        tau0 = float(taus_coarse[int(np.argmax(scores_c))])
        taus_fine = np.linspace(tau0 - 0.00005, tau0 + 0.00005, 101)
        scores_f = np.abs(np.real(np.exp(2j * np.pi * taus_fine[:, None] * f_tm[None, :]) @ c_tm))
        tau_ms = float(taus_fine[int(np.argmax(scores_f))]) * 1000.0

        if pol_corr < min_polarity_corr:
            side_issues.append(f"polarity correlation {pol_corr:+.3f} < {min_polarity_corr:.2f}")
        if phase_rms_deg > max_phase_rms_deg:
            side_issues.append(f"phase RMS error {phase_rms_deg:.1f} deg > {max_phase_rms_deg:.1f} deg")
        if abs(tau_ms) > max_timing_error_ms:
            side_issues.append(f"arrival timing error {tau_ms:+.3f} ms > ±{max_timing_error_ms:.2f} ms")

        s_ok = len(side_issues) == 0
        if not s_ok:
            all_passed = False
        sides_rep[side] = dict(
            passed=s_ok,
            issues=side_issues,
            level_offset_db=round(lvl_off_db, 3),
            rms_error_broadband_db=round(rms_full, 3),
            rms_error_low_db=round(rms_low, 3),
            polarity_corr=round(pol_corr, 4),
            phase_rms_deg=round(phase_rms_deg, 2),
            timing_error_ms=round(tau_ms, 4),
            bands=band_metrics,
        )

    if not sides_rep:
        raise ValueError("No common passed sides between center-ways and indoor session")

    lr_timing_diff_ms = None
    cross_issues = []
    if "left" in sides_rep and "right" in sides_rep:
        lr_timing_diff_ms = round(float(sides_rep["right"]["timing_error_ms"] - sides_rep["left"]["timing_error_ms"]), 4)
        if abs(lr_timing_diff_ms) > max_timing_error_ms:
            cross_issues.append(f"L/R inter-channel timing mismatch {lr_timing_diff_ms:+.3f} ms > ±{max_timing_error_ms:.2f} ms")
            all_passed = False

    out_rep = dict(
        seat=eff_seat,
        banks_dir=str(bdir),
        bank_fingerprint=bank_fp,
        passed=all_passed,
        lr_timing_diff_ms=lr_timing_diff_ms,
        issues=cross_issues,
        sides=sides_rep,
    )
    atomic_json(sdir / "verify-center.json", out_rep)
    return out_rep
