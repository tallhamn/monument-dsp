"""Generalized N-way Spinorama, parallax, distortion & excursion-gated crossover optimizer.

Evaluates arbitrary N-way crossover candidates against:
- Geometric listening-distance parallax projection
- ANSI/CTA-2034-A Spinorama (ON, LW, ER, SP, ERDI, SPDI, PIR) & Sean Olive Preference Score
- Directivity Index transition smoothness across all crossovers
- Vertical seated/standing lobing consistency & optional off-axis standing positions
- Measured Farina THD & multitone IMD lower crossover frequency floors
- Datasheet Thiele-Small playback excursion and end-to-end sine + bounded-L1 headroom audits
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import itertools
import math
import numpy as np
from scipy import fft as sp_fft, signal as sp_sig

from .config import SpeakerConfig
from .crossover import (
    CrossoverDesign,
    analytic_branch_spectra,
    design_crossover_bank,
    detect_cavity_notch,
    eval_fir_bank,
    prelinearize_driver,
)
from .physics import (
    driver_excursion_tf_mm_per_v,
    driver_power_from_amp_vrms,
    effective_sensitivity_db_2v83,
    excursion_mm_per_v,
    terminal_v_per_fs,
)
from .spinorama import olive_preference_score, project_parallax, spinorama


def evaluate_exported_bank_headroom(
    cfg: SpeakerConfig,
    left_taps: np.ndarray,
    right_taps: np.ndarray,
    *,
    fir_origin: int | None = None,
    extra_trim_db: float = 0.0,
    main_db_points: tuple[float, ...] = (-24.0, -10.0, 0.0, 6.0),
) -> dict:
    """End-to-end physical voltage, thermal power, and cone excursion audit on exported FIR WAVs.

    Audits BOTH:
    1) Worst-case 0 dBFS steady sine excitation across 15 Hz..Nyquist, AND
    2) Exact worst-case bounded non-clipping time-domain input (|u[n]| <= 1.0) via the L1 norm
       of the cascaded [FIR * electromechanical X/V] impulse response!
    """
    lt = np.asarray(left_taps, dtype=float)
    rt = np.asarray(right_taps, dtype=float)
    n_ways = cfg.n_ways
    fs = cfg.sample_rate
    if lt.shape != rt.shape or lt.ndim != 2 or lt.shape[0] != n_ways:
        raise ValueError(f"Expected ({n_ways}, taps) arrays for left_taps and right_taps")

    f = np.geomspace(15.0, min(20000.0, 0.45 * fs), 1200)
    h_l = np.abs(eval_fir_bank(lt, f, fs, origin=fir_origin))
    h_r = np.abs(eval_fir_bank(rt, f, fs, origin=fir_origin))
    extra_scale = 10.0 ** (float(extra_trim_db) / 20.0)
    h_worst = np.maximum(h_l, h_r) * extra_scale

    n_taps = lt.shape[1]
    nfft_x = sp_fft.next_fast_len(n_taps + 16384, real=True)
    f_x = sp_fft.rfftfreq(nfft_x, 1.0 / fs)

    per_way_base = {}
    for i, way in enumerate(cfg.ways):
        wid = way.id
        drv = way.driver
        amp_gain = cfg.amp_gain_db_for(wid)
        h_mag = h_worst[i]
        pk_gain = float(np.max(h_mag))
        pk_gain_hz = float(f[int(np.argmax(h_mag))])
        x_per_v = excursion_mm_per_v(drv, f)
        x_per_vfs = h_mag * x_per_v
        idx_x = int(np.argmax(x_per_vfs))

        tf_x = driver_excursion_tf_mm_per_v(drv, f_x)
        l1_l = float(np.sum(np.abs(sp_fft.irfft(sp_fft.rfft(lt[i] * extra_scale, n=nfft_x) * tf_x, n=nfft_x))))
        l1_r = float(np.sum(np.abs(sp_fft.irfft(sp_fft.rfft(rt[i] * extra_scale, n=nfft_x) * tf_x, n=nfft_x))))
        l1_x_per_vfs = max(l1_l, l1_r)

        per_way_base[wid] = dict(
            driver=drv,
            amp_gain_db=amp_gain,
            max_fir_gain_db=round(20.0 * math.log10(max(pk_gain, 1e-12)), 2),
            max_fir_gain_hz=round(pk_gain_hz, 1),
            worst_x_mm_per_vpeak_fs=float(x_per_vfs[idx_x]),
            bounded_l1_x_mm_per_vpeak_fs=float(l1_x_per_vfs),
            worst_x_hz=round(float(f[idx_x]), 1),
            max_fir_mag=pk_gain,
        )

    by_ref = {}
    for ref_name, ref_lvl in cfg.hardware.interface.reference_levels.items():
        fs_dbu = ref_lvl.full_scale_dbu
        max_trim = ref_lvl.max_trim_db

        max_main_100 = 99.0
        max_main_80 = 99.0
        max_main_bounded_100 = 99.0
        max_main_therm = 99.0
        limiting_way_x = cfg.way_ids[0]
        limiting_way_bounded = cfg.way_ids[0]
        limiting_way_t = cfg.way_ids[0]

        for wid, info in per_way_base.items():
            drv = info["driver"]
            v_peak_0db = terminal_v_per_fs(0.0, info["amp_gain_db"], fs_dbu)
            x0 = v_peak_0db * info["worst_x_mm_per_vpeak_fs"]
            m100 = 20.0 * math.log10(drv.xmax_one_way_mm / max(x0, 1e-12))
            m80 = 20.0 * math.log10((0.80 * drv.xmax_one_way_mm) / max(x0, 1e-12))
            if m100 < max_main_100:
                max_main_100 = m100
                max_main_80 = m80
                limiting_way_x = wid
            xb0 = v_peak_0db * info["bounded_l1_x_mm_per_vpeak_fs"]
            mb100 = 20.0 * math.log10(drv.xmax_one_way_mm / max(xb0, 1e-12))
            if mb100 < max_main_bounded_100:
                max_main_bounded_100 = mb100
                limiting_way_bounded = wid
            v_rms_0 = (v_peak_0db / math.sqrt(2.0)) * info["max_fir_mag"]
            p_drv_0, _ = driver_power_from_amp_vrms(drv, v_rms_0)
            mt = 10.0 * math.log10(drv.power_long_w / max(p_drv_0, 1e-12))
            if mt < max_main_therm:
                max_main_therm = mt
                limiting_way_t = wid

        pts = sorted({*main_db_points, max_trim})
        at_main = {}
        for m_db in pts:
            ways_rep = {}
            all_safe_sine = True
            all_safe_bounded = True
            for wid, info in per_way_base.items():
                drv = info["driver"]
                v_pk_fs = terminal_v_per_fs(float(m_db), info["amp_gain_db"], fs_dbu)
                v_pk = v_pk_fs * info["max_fir_mag"]
                v_rms = v_pk / math.sqrt(2.0)
                p_drv, p_amp = driver_power_from_amp_vrms(drv, v_rms)
                x_mm = v_pk_fs * info["worst_x_mm_per_vpeak_fs"]
                x_pct = 100.0 * x_mm / drv.xmax_one_way_mm
                xb_mm = v_pk_fs * info["bounded_l1_x_mm_per_vpeak_fs"]
                xb_pct = 100.0 * xb_mm / drv.xmax_one_way_mm
                if x_pct > 100.0 or p_drv > drv.power_long_w:
                    all_safe_sine = False
                if xb_pct > 100.0 or p_drv > drv.power_long_w:
                    all_safe_bounded = False
                ways_rep[wid] = dict(
                    v_peak_v=round(v_pk, 2),
                    v_rms_v=round(v_rms, 2),
                    sine_power_per_driver_w=round(p_drv, 2),
                    sine_amp_power_w=round(p_amp, 2),
                    peak_excursion_mm=round(x_mm, 3),
                    xmax_pct=round(x_pct, 1),
                    bounded_l1_excursion_mm=round(xb_mm, 3),
                    bounded_l1_xmax_pct=round(xb_pct, 1),
                    worst_x_hz=info["worst_x_hz"],
                )
            at_main[f"{m_db:+.0f}dB"] = dict(
                all_ways_within_100pct_xmax_and_thermal=all_safe_sine,
                all_ways_within_100pct_bounded_l1_xmax=all_safe_bounded,
                ways=ways_rep,
            )

        # Recommended extra trim to hold <= target % Xmax L1 at max_trim_db.
        target_l1_frac = cfg.camilladsp.presets.max_l1_xmax_pct / 100.0
        margin_db = 20.0 * math.log10(max(target_l1_frac, 0.1))  # e.g. -1.938 dB for 80%
        rec_trim = round(min(0.0, (max_main_bounded_100 + margin_db) - max_trim), 2)
        default_v_rms_0 = terminal_v_per_fs(0.0, cfg.hardware.amplifier.gain_db, fs_dbu) / math.sqrt(2.0)

        by_ref[ref_name] = dict(
            full_scale_dbu=round(fs_dbu, 4),
            max_trim_db=round(max_trim, 2),
            v_rms_at_0db_main_full_scale=round(default_v_rms_0, 2),
            max_main_db_for_100pct_xmax_sine=round(max_main_100, 2),
            max_main_db_for_80pct_xmax_sine=round(max_main_80, 2),
            max_main_db_for_100pct_xmax_bounded_l1=round(max_main_bounded_100, 2),
            limiting_way_excursion=limiting_way_x,
            limiting_way_bounded_l1=limiting_way_bounded,
            max_main_db_for_long_term_thermal_sine=round(max_main_therm, 2),
            limiting_way_thermal=limiting_way_t,
            safe_at_max_trim_sine=bool(max_main_100 >= max_trim and max_main_therm >= max_trim),
            safe_at_max_trim_bounded_l1=bool(max_main_bounded_100 >= max_trim and max_main_therm >= max_trim),
            recommended_extra_trim_db_for_max_trim_l1=rec_trim,
            at_main_db=at_main,
        )

    return dict(
        model_basis="exported_wav_firs_end_to_end",
        default_amp_gain_db=float(cfg.hardware.amplifier.gain_db),
        extra_trim_db=float(extra_trim_db),
        per_way_fir_peaks={
            wid: dict(
                max_fir_gain_db=v["max_fir_gain_db"],
                max_fir_gain_hz=v["max_fir_gain_hz"],
                worst_x_hz=v["worst_x_hz"],
            )
            for wid, v in per_way_base.items()
        },
        by_reference_level=by_ref,
        caveat="Theoretical linear T/S worst-case 0 dBFS sine and bounded |u[n]|<=1 L1 stress model; ignores enclosure air-spring compliance and room loading.",
    )


def check_playback_excursion(
    cfg: SpeakerConfig,
    hz: np.ndarray,
    design: CrossoverDesign,
    *,
    per_way_eq: np.ndarray | None = None,
    target_spl_1m_db: float | None = None,
    max_xmax_fraction: float | None = None,
) -> dict:
    """Verify worst-case sine peak cone excursion across all N ways at target playback SPL @ 1 m."""
    f = np.asarray(hz, dtype=float)
    spl = cfg.crossover.target_playback_spl_db if target_spl_1m_db is None else float(target_spl_1m_db)
    x_lim = cfg.crossover.max_xmax_fraction if max_xmax_fraction is None else float(max_xmax_fraction)

    branches = analytic_branch_spectra(f, design)
    if per_way_eq is not None:
        branches = branches * per_way_eq

    per_way = {}
    worst_frac = 0.0
    violations = []
    for i, way in enumerate(cfg.ways):
        wid = way.id
        drv = way.driver
        eff_sens = effective_sensitivity_db_2v83(drv)
        v_rms_pass = 2.83 * (10.0 ** ((spl - eff_sens) / 20.0))
        v_peak_pass = v_rms_pass * math.sqrt(2.0)
        v_spec = v_peak_pass * np.abs(branches[i])

        # Preserve baffle-loss LF excursion margin for open-baffle dipole / W-frame ways.
        if drv.dipole_cutoff_hz > 0.0 and drv.max_dipole_boost_linear > 1.0:
            eq_boost = np.maximum(np.abs(per_way_eq[i]), 1.0) if per_way_eq is not None else np.ones_like(f)
            f_floor = max(20.0, drv.dipole_cutoff_hz / max(drv.max_dipole_boost_linear, 1.0) * 0.5)
            dipole_req = np.clip(drv.dipole_cutoff_hz / np.maximum(f, f_floor), 1.0, drv.max_dipole_boost_linear)
            v_spec = v_spec * np.maximum(1.0, dipole_req / eq_boost)

        x_mm = v_spec * excursion_mm_per_v(drv, f)
        idx_max = int(np.argmax(x_mm))
        pk_mm = float(x_mm[idx_max])
        frac = pk_mm / drv.xmax_one_way_mm
        worst_frac = max(worst_frac, frac)
        ok = bool(frac <= x_lim)
        if not ok:
            violations.append(f"{wid}: {pk_mm:.2f} mm ({frac * 100:.0f}% Xmax) @ {f[idx_max]:.0f} Hz")
        per_way[wid] = dict(
            peak_mm=round(pk_mm, 3),
            xmax_mm=drv.xmax_one_way_mm,
            xmax_fraction=round(frac, 4),
            worst_hz=round(float(f[idx_max]), 1),
            passed=ok,
        )
    return dict(
        target_spl_1m_db=spl,
        max_xmax_fraction_limit=x_lim,
        worst_xmax_fraction=round(worst_frac, 4),
        passed=len(violations) == 0,
        violations=violations,
        per_way=per_way,
    )


@dataclass(frozen=True)
class SpatialDriverSet:
    """Complex per-driver anechoic responses across horizontal, vertical, and optional standing orbits."""

    way_ids: tuple[str, ...]
    hz: np.ndarray
    h_angles_deg: np.ndarray
    h_resp: np.ndarray  # (N_ways, N_h, N_f)
    v_angles_deg: np.ndarray
    v_resp: np.ndarray  # (N_ways, N_v, N_f)
    meas_distance_m: float = 1.75
    meas_height_m: float = 1.02
    valid: np.ndarray | None = None
    standing_labels: tuple[str, ...] = ()
    standing_resp: np.ndarray | None = None
    standing_ref_h_deg: tuple[float, ...] = ()
    standing_meas_heights_m: tuple[float, ...] = ()
    standing_target_heights_m: tuple[float, ...] = ()

    def validate(self) -> None:
        n_w = len(self.way_ids)
        if self.hz.ndim != 1 or len(self.hz) < 32 or not np.all(np.diff(self.hz) > 0):
            raise ValueError("Expected strictly increasing 1D frequency grid (>= 32 bins)")
        if self.h_resp.shape != (n_w, len(self.h_angles_deg), len(self.hz)):
            raise ValueError(f"h_resp shape mismatch: {self.h_resp.shape}")
        if self.v_resp.shape != (n_w, len(self.v_angles_deg), len(self.hz)):
            raise ValueError(f"v_resp shape mismatch: {self.v_resp.shape}")
        if not (np.isfinite(self.h_resp).all() and np.isfinite(self.v_resp).all()):
            raise ValueError("Non-finite complex responses in SpatialDriverSet")
        if self.standing_resp is not None:
            n_st = len(self.standing_labels)
            if self.standing_resp.shape != (n_w, n_st, len(self.hz)):
                raise ValueError(f"standing_resp shape mismatch: {self.standing_resp.shape}")
            if not np.isfinite(self.standing_resp).all():
                raise ValueError("Non-finite complex responses in standing_resp")


def project_dataset_to_listening_distance(
    cfg: SpeakerConfig,
    dataset: SpatialDriverSet,
    listen_distance_m: float | None = None,
    *,
    listen_height_m: float | None = None,
    temperature_c: float | None = None,
) -> tuple[SpatialDriverSet, dict]:
    """Apply geometric parallax phase + spreading projection from measurement distance to seat."""
    dataset.validate()
    f = dataset.hz
    n_w = len(dataset.way_ids)
    heights = tuple(cfg.way(w).height_m for w in dataset.way_ids)
    dist = cfg.measurement.listening.distance_m if listen_distance_m is None else float(listen_distance_m)
    height = cfg.measurement.listening.height_m if listen_height_m is None else float(listen_height_m)
    temp = cfg.measurement.listening.temperature_c if temperature_c is None else float(temperature_c)

    par = project_parallax(
        f,
        np.ones((n_w, len(f)), dtype=complex),
        driver_heights_m=heights,
        measured_radius_m=dataset.meas_distance_m,
        measured_height_m=dataset.meas_height_m,
        target_radius_m=dist,
        target_height_m=height,
        temperature_c=temp,
        ref_idx=cfg.reference_way_index,
    )
    shifts = par["responses"]

    st_proj = None
    if dataset.standing_resp is not None and len(dataset.standing_labels) > 0:
        st_proj = np.empty_like(dataset.standing_resp)
        for k in range(len(dataset.standing_labels)):
            h_meas_k = float(dataset.standing_meas_heights_m[k]) if k < len(dataset.standing_meas_heights_m) else dataset.meas_height_m
            h_targ_k = float(dataset.standing_target_heights_m[k]) if k < len(dataset.standing_target_heights_m) else h_meas_k
            st_proj[:, k, :] = project_parallax(
                f,
                dataset.standing_resp[:, k, :],
                driver_heights_m=heights,
                measured_radius_m=dataset.meas_distance_m,
                measured_height_m=h_meas_k,
                target_radius_m=dist,
                target_height_m=h_targ_k,
                temperature_c=temp,
                ref_idx=cfg.reference_way_index,
            )["responses"]

    projected = SpatialDriverSet(
        way_ids=dataset.way_ids,
        hz=dataset.hz,
        h_angles_deg=dataset.h_angles_deg,
        h_resp=dataset.h_resp * shifts[:, None, :],
        v_angles_deg=dataset.v_angles_deg,
        v_resp=dataset.v_resp * shifts[:, None, :],
        meas_distance_m=dist,
        meas_height_m=height,
        valid=dataset.valid,
        standing_labels=dataset.standing_labels,
        standing_resp=st_proj,
        standing_ref_h_deg=dataset.standing_ref_h_deg,
        standing_meas_heights_m=dataset.standing_target_heights_m or dataset.standing_meas_heights_m,
        standing_target_heights_m=dataset.standing_target_heights_m,
    )
    par_summary = dict(
        measured_radius_m=float(dataset.meas_distance_m),
        target_radius_m=dist,
        target_height_m=height,
        relative_delay_shift_us={w: round(par["relative_delay_shift_us"][i], 2) for i, w in enumerate(dataset.way_ids)},
        relative_level_shift_db={w: round(par["relative_level_shift_db"][i], 4) for i, w in enumerate(dataset.way_ids)},
        speed_of_sound_m_s=par["speed_of_sound_m_s"],
    )
    return projected, par_summary


def fit_driver_alignment(
    way_ids: tuple[str, ...],
    hz: np.ndarray,
    on_axis_resp: np.ndarray,
    edges: tuple[float, ...],
    *,
    per_edge_max_delay_ms: tuple[float, ...] | None = None,
    branches: np.ndarray | None = None,
    trims_db: dict[str, float] | None = None,
    polarity_flip_penalty_db: float = 0.05,
    delay_wrap_penalty_db_per_ms: float = 0.08,
) -> dict:
    """Fit inter-driver delays and polarities top-down (`way[N-1] <- ... <- way[0]`)."""
    n_w = len(way_ids)
    f = np.asarray(hz, dtype=float)
    delays_s = [0.0] * n_w
    polarities = [1] * n_w
    if n_w <= 1:
        return dict(
            delays_s={way_ids[0]: 0.0},
            delays_us={way_ids[0]: 0.0},
            polarities={way_ids[0]: 1},
        )

    max_delays = per_edge_max_delay_ms or tuple(2.0 for _ in edges)
    if branches is not None:
        gains = np.array(
            [10.0 ** (float(trims_db.get(w, 0.0)) / 20.0) if trims_db else 1.0 for w in way_ids],
            dtype=float,
        )
        eff = on_axis_resp * branches * gains[:, None]
    else:
        eff = None

    for j in range(n_w - 2, -1, -1):
        fc = float(edges[j])
        lim_s = float(max_delays[j]) * 1e-3
        if eff is not None:
            lo, hi = fc * 0.50, fc * 2.20
            mask = (f >= lo) & (f <= hi) & np.isfinite(eff[j]) & np.isfinite(eff[j + 1])
            if np.sum(mask) < 3:
                continue
            fm = f[mask]
            a_hi = eff[j + 1, mask] * np.exp(-2j * np.pi * fm * delays_s[j + 1]) * polarities[j + 1]
            a_lo = eff[j, mask]
            wt = np.sqrt(np.abs(a_hi) * np.abs(a_lo))
            wt_sum = float(np.sum(wt))
            if wt_sum <= 1e-18:
                continue
            wt = wt / wt_sum
            tau_scan = delays_s[j + 1] + np.linspace(-lim_s, lim_s, 601)
            rel_ms = np.abs(tau_scan - delays_s[j + 1]) * 1000.0
            best_score, best_pol, anchor_tau = 1e18, 1, delays_s[j + 1]
            for pol in (1, -1):
                sh = (pol * a_lo)[None, :] * np.exp(-2j * np.pi * tau_scan[:, None] * fm[None, :])
                coh = np.abs(a_hi[None, :] + sh)
                incoh = np.abs(a_hi)[None, :] + np.abs(sh)
                canc_db = np.maximum(20.0 * np.log10(np.maximum(incoh, 1e-12) / np.maximum(coh, 1e-12)), 0.0)
                score = (
                    np.sqrt(np.sum(wt[None, :] * (canc_db ** 2), axis=1))
                    + delay_wrap_penalty_db_per_ms * rel_ms
                    + (polarity_flip_penalty_db if pol < 0 else 0.0)
                )
                k = int(np.argmin(score))
                if float(score[k]) < best_score:
                    best_score = float(score[k])
                    best_pol = pol
                    anchor_tau = float(tau_scan[k])
            span = min(150e-6, 0.25 / max(fc, 20.0))
            fine = np.linspace(anchor_tau - span, anchor_tau + span, 101)
            sh = (best_pol * a_lo)[None, :] * np.exp(-2j * np.pi * fine[:, None] * fm[None, :])
            coh = np.abs(a_hi[None, :] + sh)
            incoh = np.abs(a_hi)[None, :] + np.abs(sh)
            canc_db = np.maximum(20.0 * np.log10(np.maximum(incoh, 1e-12) / np.maximum(coh, 1e-12)), 0.0)
            score = np.sqrt(np.sum(wt[None, :] * (canc_db ** 2), axis=1))
            delays_s[j] = float(fine[int(np.argmin(score))])
            polarities[j] = best_pol
        else:
            lo, hi = fc / 1.45, fc * 1.45
            mask = (f >= lo) & (f <= hi) & np.isfinite(on_axis_resp[j]) & np.isfinite(on_axis_resp[j + 1])
            if np.sum(mask) < 3:
                continue
            fm = f[mask]
            h_hi = on_axis_resp[j + 1, mask] * np.exp(-2j * np.pi * fm * delays_s[j + 1]) * polarities[j + 1]
            h_lo = on_axis_resp[j, mask]
            cross = h_hi * np.conj(h_lo)
            unit_c = cross / np.maximum(np.abs(cross), 1e-15)
            tau_scan = delays_s[j + 1] + np.linspace(-lim_s, lim_s, 601)
            coh_pos = np.real(np.exp(2j * np.pi * np.outer(tau_scan, fm)) @ unit_c) / len(fm)
            k_pos = int(np.argmax(coh_pos))
            k_neg = int(np.argmin(coh_pos))
            best_pol = -1 if (-float(coh_pos[k_neg]) > float(coh_pos[k_pos]) + 0.12) else 1
            anchor_tau = float(tau_scan[k_neg if best_pol < 0 else k_pos])
            span = min(250e-6, 0.25 / max(fc, 20.0))
            w = np.exp(-0.5 * (np.log2(fm / fc) / 0.30) ** 2)
            fine = np.linspace(anchor_tau - span, anchor_tau + span, 101)
            shifted = (best_pol * h_lo)[None, :] * np.exp(-2j * np.pi * fine[:, None] * fm[None, :])
            sum_pow = np.sum(w[None, :] * (np.abs(h_hi[None, :] + shifted) ** 2), axis=1)
            delays_s[j] = float(fine[int(np.argmax(sum_pow))])
            polarities[j] = best_pol

    min_d = min(delays_s)
    delays_s = [d - min_d for d in delays_s]
    return dict(
        delays_s={w: round(delays_s[i], 7) for i, w in enumerate(way_ids)},
        delays_us={w: round(delays_s[i] * 1e6, 2) for i, w in enumerate(way_ids)},
        polarities={w: int(polarities[i]) for i, w in enumerate(way_ids)},
    )


def evaluate_candidate(
    dataset: SpatialDriverSet,
    design: CrossoverDesign,
    *,
    per_way_eq: np.ndarray | None = None,
    delays_s: dict[str, float] | None = None,
    polarities: dict[str, int] | None = None,
    trims_db: dict[str, float] | None = None,
) -> dict:
    """Evaluate an N-way crossover candidate across Spinorama, vertical field & standing checks."""
    f = dataset.hz
    branches = analytic_branch_spectra(f, design)
    if per_way_eq is not None:
        branches = branches * per_way_eq
    for i, w in enumerate(dataset.way_ids):
        if trims_db and w in trims_db:
            branches[i] *= 10.0 ** (float(trims_db[w]) / 20.0)
        if polarities and w in polarities and int(polarities[w]) < 0:
            branches[i] *= -1.0
        if delays_s and w in delays_s:
            branches[i] *= np.exp(-2j * np.pi * f * float(delays_s[w]))

    h_contrib = dataset.h_resp * branches[:, None, :]
    v_contrib = dataset.v_resp * branches[:, None, :]
    h_sum = np.sum(h_contrib, axis=0)
    v_sum = np.sum(v_contrib, axis=0)

    spin = spinorama(f, dataset.h_angles_deg, h_sum, dataset.v_angles_deg, v_sum)
    olive = olive_preference_score(spin)

    lw_mask = (f >= max(40.0, design.subsonic_hz * 1.4)) & (f <= min(18000.0, 0.40 * design.fs))
    lw_ref = float(np.median(spin["listening_window_db"][(f >= 200.0) & (f <= 5000.0)]))
    lw_rms = float(np.sqrt(np.mean((spin["listening_window_db"][lw_mask] - lw_ref) ** 2)))
    on_rms = float(np.sqrt(np.mean((spin["on_axis_db"][lw_mask] - lw_ref) ** 2)))

    di_mask = (f >= 200.0) & (f <= 10000.0)
    x_di = np.log2(f[di_mask])
    erdi = spin["erdi_db"][di_mask]
    spdi = spin["spdi_db"][di_mask]
    erdi_rms = float(np.sqrt(np.mean((erdi - np.polyval(np.polyfit(x_di, erdi, 1), x_di)) ** 2)))
    spdi_rms = float(np.sqrt(np.mean((spdi - np.polyval(np.polyfit(x_di, spdi, 1), x_di)) ** 2)))

    v_mask = (dataset.v_angles_deg >= -12.0) & (dataset.v_angles_deg <= 24.0)
    v_band = (f >= 150.0) & (f <= 10000.0)
    v_db = 20.0 * np.log10(np.maximum(np.abs(v_sum[v_mask][:, v_band]), 1e-12))
    v_spread_rms = float(np.sqrt(np.mean(np.var(v_db, axis=0)))) if np.any(v_mask) else 0.0

    idx0 = int(np.argmin(np.abs(dataset.h_angles_deg)))
    incoh = np.sum(np.abs(h_contrib[:, idx0, :]), axis=0)
    coh = np.abs(h_sum[idx0])
    canc_db = np.maximum(20.0 * np.log10(np.maximum(incoh, 1e-12) / np.maximum(coh, 1e-12)), 0.0)
    canc_rms = float(np.sqrt(np.mean(canc_db[lw_mask] ** 2)))

    standing_rms = 0.0
    standing_eval = {}
    if dataset.standing_resp is not None and len(dataset.standing_labels) > 0:
        st_contrib = dataset.standing_resp * branches[:, None, :]
        st_sum = np.sum(st_contrib, axis=0)
        m_st_norm = (f >= 400.0) & (f <= 1000.0)
        m_st_xo = (f >= 1200.0) & (f <= 4000.0)
        st_rms_vals = []
        for k_st, lbl in enumerate(dataset.standing_labels):
            ref_az = float(dataset.standing_ref_h_deg[k_st]) if k_st < len(dataset.standing_ref_h_deg) else 0.0
            ref_i = int(np.argmin(np.abs(dataset.h_angles_deg - ref_az)))
            d_st = 20.0 * np.log10(np.maximum(np.abs(st_sum[k_st]), 1e-12))
            d_ref = 20.0 * np.log10(np.maximum(np.abs(h_sum[ref_i]), 1e-12))
            if np.any(m_st_norm):
                d_st = d_st - float(np.median(d_st[m_st_norm]))
                d_ref = d_ref - float(np.median(d_ref[m_st_norm]))
            diff = d_st[m_st_xo] - d_ref[m_st_xo]
            k_rms = float(np.sqrt(np.mean(diff ** 2)))
            standing_eval[lbl] = dict(
                ref_azimuth_deg=ref_az,
                xo_1200_4000_rms_db=round(k_rms, 3),
                xo_1200_4000_max_dip_db=round(float(np.min(diff)), 2),
                max_dip_hz=round(float(f[m_st_xo][int(np.argmin(diff))]), 1),
            )
            st_rms_vals.append(k_rms)
        standing_rms = float(np.mean(st_rms_vals)) if st_rms_vals else 0.0

    cost = (
        0.28 * lw_rms
        + 0.14 * on_rms
        + 0.22 * erdi_rms
        + 0.14 * spdi_rms
        + 0.14 * v_spread_rms
        + 0.08 * canc_rms
        + (0.10 * standing_rms if standing_eval else 0.0)
        - 0.06 * olive["preference_score"]
    )
    return dict(
        cost=round(float(cost), 5),
        lw_rms_db=round(lw_rms, 4),
        on_rms_db=round(on_rms, 4),
        erdi_smooth_rms_db=round(erdi_rms, 4),
        spdi_smooth_rms_db=round(spdi_rms, 4),
        vertical_spread_rms_db=round(v_spread_rms, 4),
        cancellation_rms_db=round(canc_rms, 4),
        standing_rms_db=round(standing_rms, 4) if standing_eval else None,
        standing_eval=standing_eval,
        olive=olive,
        spin=spin,
    )


def optimize_crossover(
    cfg: SpeakerConfig,
    dataset: SpatialDriverSet,
    *,
    listen_distance_m: float | None = None,
    listen_height_m: float | None = None,
    temperature_c: float | None = None,
    phase_mode: str | None = None,
    min_crossover_hz: dict[str, float] | None = None,
    target_playback_spl_db: float | None = None,
    max_xmax_fraction: float | None = None,
    subsonic_hz: float | None = None,
    subsonic_order: int | None = None,
    transition_grids_override: list[tuple[float, ...]] | None = None,
    orders_override: list[tuple[int, ...]] | None = None,
    apply_cavity_notch: bool = True,
    apply_prelinearization: bool = True,
    refine_continuous: bool = True,
    taps: int | None = None,
) -> dict:
    """End-to-end N-way Spinorama + parallax + distortion/excursion-gated crossover optimizer."""
    dataset.validate()
    if dataset.way_ids != cfg.way_ids:
        raise ValueError(f"Dataset ways {dataset.way_ids} do not match config ways {cfg.way_ids}")

    fs = cfg.sample_rate
    n_w = cfg.n_ways
    way_ids = cfg.way_ids
    eff_phase_mode = cfg.crossover.phase_mode if phase_mode is None else str(phase_mode)
    eff_taps = cfg.crossover.taps if taps is None else int(taps)
    eff_sub_hz = (cfg.crossover.subsonic.hz if cfg.crossover.subsonic.enabled else 0.0) if subsonic_hz is None else float(subsonic_hz)
    eff_sub_ord = cfg.crossover.subsonic.order if subsonic_order is None else int(subsonic_order)
    eff_spl = cfg.crossover.target_playback_spl_db if target_playback_spl_db is None else float(target_playback_spl_db)
    eff_xmax = cfg.crossover.max_xmax_fraction if max_xmax_fraction is None else float(max_xmax_fraction)

    projected, parallax_info = project_dataset_to_listening_distance(
        cfg,
        dataset,
        listen_distance_m=listen_distance_m,
        listen_height_m=listen_height_m,
        temperature_c=temperature_c,
    )
    f = projected.hz
    idx0 = int(np.argmin(np.abs(projected.h_angles_deg)))
    on_raw = projected.h_resp[:, idx0, :].copy()
    valid = projected.valid if projected.valid is not None else np.ones((n_w, len(f)), dtype=bool)

    def _passbands_for(fcs: tuple[float, ...]) -> dict[str, tuple[float, float]]:
        bands: dict[str, tuple[float, float]] = {}
        for i, way in enumerate(cfg.ways):
            lo = max(24.0, eff_sub_hz, way.sweep.start_hz) if i == 0 else float(fcs[i - 1])
            hi = min(18000.0, 0.40 * fs, way.sweep.end_hz * 0.9) if i == n_w - 1 else float(fcs[i])
            bands[way.id] = (lo, max(hi, lo * 1.15))
        return bands

    def _compute_trims(on_curves: np.ndarray, bands_dict: dict[str, tuple[float, float]]) -> dict[str, float]:
        lvls = []
        for i, wid in enumerate(way_ids):
            lo, hi = bands_dict[wid]
            m = valid[i] & (f >= lo) & (f <= hi)
            lvls.append(
                float(np.median(20.0 * np.log10(np.maximum(np.abs(on_curves[i, m]), 1e-12))))
                if np.any(m)
                else 0.0
            )
        targ = min(lvls)
        return {wid: round(targ - lvls[i], 3) for i, wid in enumerate(way_ids)}

    # 1. Automatic minimum-phase cavity notch on any way configured with cavity_notch.enabled.
    cavity_notches: dict[str, dict] = {}
    notch_resps = np.ones((n_w, len(f)), dtype=complex)
    if apply_cavity_notch:
        for i, way in enumerate(cfg.ways):
            if way.cavity_notch.enabled:
                cn = detect_cavity_notch(
                    f,
                    on_raw[i],
                    valid=valid[i],
                    search_band=way.cavity_notch.search_band_hz,
                    min_prominence_db=way.cavity_notch.min_prominence_db,
                    max_cut_db=way.cavity_notch.max_cut_db,
                    fs=fs,
                )
                cavity_notches[way.id] = cn
                if cn.get("found"):
                    _, notch_resps[i] = sp_sig.sosfreqz(np.asarray(cn["sos"]), worN=f, fs=fs)

    # 2. Distortion-gated candidate grids for all N - 1 transitions.
    limits = min_crossover_hz or {}
    transitions = cfg.crossover.transitions
    tr_phases = tuple(tr.phase for tr in transitions)
    tr_max_delays = tuple(tr.max_delay_ms for tr in transitions)
    tr_min_ratios = tuple(tr.min_ratio_to_prev for tr in transitions)

    cand_grids: list[list[float]] = []
    cand_orders: list[tuple[int, ...]] = []
    floor_per_tr: list[float] = []
    for k, tr in enumerate(transitions):
        raw_grid = transition_grids_override[k] if transition_grids_override is not None else tr.grid_hz
        min_lim = float(limits.get(tr.high_way, 0.0))
        floor_per_tr.append(min_lim)
        filt = [float(x) for x in raw_grid if float(x) >= min_lim]
        if not filt:
            raise ValueError(
                f"Distortion ceiling {min_lim:.1f} Hz on {tr.high_way} eliminated all candidates in {raw_grid}"
            )
        cand_grids.append(filt)
        raw_ord = orders_override[k] if orders_override is not None else tr.orders
        eff_ph_k = "linear" if eff_phase_mode == "linear" else ("minimum" if eff_phase_mode == "minimum" else tr.phase)
        cand_orders.append((4,) if eff_ph_k == "minimum" else tuple(raw_ord))

    # 3. Cached per-way pre-linearization builder.
    pre_cache: dict[tuple, tuple[np.ndarray, dict]] = {}

    def _build_pre_eq(bands_dict: dict[str, tuple[float, float]], base_boost_db: float = 3.0):
        arr = notch_resps.copy()
        fns = {}
        info = {}
        if not apply_prelinearization:
            return arr, fns, info
        for i, way in enumerate(cfg.ways):
            wid = way.id
            pl = way.prelinearization
            b_lo, b_hi = round(float(bands_dict[wid][0]), 1), round(float(bands_dict[wid][1]), 1)
            mb = round(float(base_boost_db) * pl.max_boost_scale, 2)
            key = (wid, b_lo, b_hi, mb)
            if key not in pre_cache:
                base_h = on_raw[i] * notch_resps[i]
                res = prelinearize_driver(
                    f,
                    base_h,
                    valid[i],
                    (b_lo, b_hi),
                    max_boost_db=mb,
                    max_cut_db=pl.max_cut_db,
                    ref_percentile=pl.ref_percentile,
                    hold_upper_cut=pl.hold_upper_cut,
                    fs=fs,
                )
                pre_cache[key] = (notch_resps[i] * res["eq_fn"](f), res)
            resp_i, res = pre_cache[key]
            arr[i] = resp_i
            fns[wid] = res["eq_fn"]
            info[wid] = {k: v for k, v in res.items() if k != "eq_fn"}
        return arr, fns, info

    def _eval_one(des_try: CrossoverDesign, base_boost_db: float = 3.0):
        b_try = _passbands_for(des_try.transition_freqs_hz)
        peq, efns, einfo = _build_pre_eq(b_try, base_boost_db=base_boost_db)
        exc = check_playback_excursion(
            cfg,
            f,
            des_try,
            per_way_eq=peq,
            target_spl_1m_db=eff_spl,
            max_xmax_fraction=eff_xmax,
        )
        if not exc["passed"]:
            return None, exc
        on_eq = on_raw * peq
        tr = _compute_trims(on_eq, b_try)
        br = analytic_branch_spectra(f, des_try)
        al = fit_driver_alignment(
            way_ids,
            f,
            on_eq,
            des_try.transition_freqs_hz,
            per_edge_max_delay_ms=tr_max_delays,
            branches=br,
            trims_db=tr,
        )
        met = evaluate_candidate(
            projected,
            des_try,
            per_way_eq=peq,
            delays_s=al["delays_s"],
            polarities=al["polarities"],
            trims_db=tr,
        )
        return dict(design=des_try, align=al, metrics=met, excursion=exc, trims=tr, eq_fns=efns, pre_eq_info=einfo), exc

    def _valid_spacing(fcs: tuple[float, ...]) -> bool:
        for k in range(1, len(fcs)):
            if fcs[k] <= fcs[k - 1] * tr_min_ratios[k]:
                return False
        return True

    # 4. Screen distortion- and excursion-eligible candidates (retry cut-only if 3 dB boost trips Xmax).
    best = None
    best_boost_db = 3.0
    evaluated = 0
    excursion_rejected = 0

    freq_combos = [c for c in itertools.product(*cand_grids) if _valid_spacing(c)] if n_w > 1 else [()]
    order_combos = list(itertools.product(*cand_orders)) if n_w > 1 else [()]

    for boost_try in (3.0, 0.0):
        best_boost_db = boost_try
        for fcs in freq_combos:
            for ords in order_combos:
                des = CrossoverDesign(
                    way_ids=way_ids,
                    transition_freqs_hz=fcs,
                    transition_orders=ords,
                    transition_phases=tr_phases,
                    phase_mode=eff_phase_mode,
                    subsonic_hz=eff_sub_hz,
                    subsonic_order=eff_sub_ord,
                    taps=eff_taps,
                    fs=fs,
                )
                cand, _ = _eval_one(des, base_boost_db=boost_try)
                if cand is None:
                    excursion_rejected += 1
                    continue
                evaluated += 1
                if best is None or cand["metrics"]["cost"] < best["metrics"]["cost"]:
                    best = cand
        if best is not None:
            break

    if best is None:
        raise ValueError(
            f"No valid crossover candidates survived distortion/excursion gates "
            f"(excursion_rejected={excursion_rejected})"
        )

    # 5. Coordinate-descent continuous local refinement around winning transition frequencies.
    bc: CrossoverDesign = best["design"]
    if refine_continuous and n_w > 1:
        for step_frac in (0.06, 0.025):
            improved = True
            while improved:
                improved = False
                for d_idx in range(n_w - 1):
                    tr_spec = transitions[d_idx]
                    cur_val = bc.transition_freqs_hz[d_idx]
                    rb = tr_spec.refine_bounds_hz
                    lo_bound = max(floor_per_tr[d_idx], rb[0] if rb else min(cand_grids[d_idx]) * 0.75)
                    hi_bound = min(0.40 * fs, rb[1] if rb else max(cand_grids[d_idx]) * 1.25)
                    for sgn in (-1.0, 1.0):
                        vals = list(bc.transition_freqs_hz)
                        vals[d_idx] = round(cur_val * (1.0 + sgn * step_frac), 1)
                        if not (lo_bound <= vals[d_idx] <= hi_bound):
                            continue
                        tup = tuple(vals)
                        if not _valid_spacing(tup):
                            continue
                        trial_des = CrossoverDesign(
                            way_ids=way_ids,
                            transition_freqs_hz=tup,
                            transition_orders=bc.transition_orders,
                            transition_phases=bc.transition_phases,
                            phase_mode=eff_phase_mode,
                            subsonic_hz=eff_sub_hz,
                            subsonic_order=eff_sub_ord,
                            taps=eff_taps,
                            fs=fs,
                        )
                        cand, _ = _eval_one(trial_des, base_boost_db=best_boost_db)
                        if cand is None:
                            excursion_rejected += 1
                            continue
                        evaluated += 1
                        if cand["metrics"]["cost"] < best["metrics"]["cost"] - 1e-4:
                            best = cand
                            bc = trial_des
                            improved = True

    trims_db = best["trims"]
    eq_fns = best["eq_fns"]
    pre_eq_info = best["pre_eq_info"]

    # 6. Synthesize final N x taps FIR bank with cavity notches + pre-linearization + alignment.
    def final_eq_fn(wid: str, q_hz: np.ndarray) -> np.ndarray:
        resp = np.ones(len(q_hz), dtype=complex)
        cn = cavity_notches.get(wid)
        if cn and cn.get("found"):
            _, nr = sp_sig.sosfreqz(np.asarray(cn["sos"]), worN=q_hz, fs=fs)
            resp *= nr
        if wid in eq_fns:
            resp *= eq_fns[wid](q_hz)
        return resp

    final_taps, fir_meta = design_crossover_bank(
        best["design"],
        per_way_eq_fn=final_eq_fn,
        per_way_delay_s=best["align"]["delays_s"],
        per_way_trim_db=trims_db,
        per_way_polarity=best["align"]["polarities"],
    )

    clean_notches = {
        wid: {k: v for k, v in cn.items() if k != "corrected_h"}
        for wid, cn in cavity_notches.items()
    }
    return dict(
        config=asdict(best["design"]),
        alignment=best["align"],
        trims_db=trims_db,
        parallax=parallax_info,
        distortion_limits_hz=limits,
        cavity_notches=clean_notches,
        prelinearization=pre_eq_info,
        playback_excursion=best["excursion"],
        excursion_rejected_candidates=excursion_rejected,
        evaluated_candidates=evaluated,
        metrics={k: v for k, v in best["metrics"].items() if k != "spin"},
        spinorama={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in best["metrics"]["spin"].items()},
        fir_meta=fir_meta,
        taps=final_taps,
    )
