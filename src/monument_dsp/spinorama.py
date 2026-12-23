"""Ground-plane complex splicing, parallax projection, ANSI/CTA-2034 Spinorama, and Olive Score.

Zero audio device I/O. Works for any N-way speaker geometry.
"""
from __future__ import annotations

import math
import numpy as np


def _db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def splice_ground_plane(
    hz: np.ndarray,
    elevated: np.ndarray,
    gp: np.ndarray,
    stable_el: np.ndarray,
    stable_gp: np.ndarray,
    *,
    overlap_hz: tuple[float, float] = (140.0, 260.0),
    splice_hz: tuple[float, float] = (150.0, 240.0),
    max_delay_ms: float = 4.0,
    allow_polarity_flip: bool = False,
) -> dict:
    """Complex gain- and delay-aligned splice of reflection-free ground-plane LF into elevated far-field."""
    f = np.asarray(hz, dtype=float)
    h_el = np.asarray(elevated, dtype=complex)
    h_gp = np.asarray(gp, dtype=complex)
    ok_el = np.asarray(stable_el, dtype=bool) & np.isfinite(h_el) & (np.abs(h_el) > 1e-12)
    ok_gp = np.asarray(stable_gp, dtype=bool) & np.isfinite(h_gp) & (np.abs(h_gp) > 1e-12)

    ov = ok_el & ok_gp & (f >= overlap_hz[0]) & (f <= overlap_hz[1])
    if int(np.sum(ov)) < 5:
        raise ValueError(f"Insufficient shared overlap bins in {overlap_hz} Hz for ground-plane splice")

    f_ov = f[ov]
    ratio = h_el[ov] / h_gp[ov]
    gain = float(np.median(np.abs(ratio)))
    unit_ratio = ratio / np.maximum(np.abs(ratio), 1e-15)

    taus_coarse = np.linspace(-max_delay_ms * 1e-3, max_delay_ms * 1e-3, 801)
    proj = np.real(np.exp(2j * np.pi * np.outer(taus_coarse, f_ov)) @ np.conj(unit_ratio)) / len(f_ov)
    if allow_polarity_flip:
        idx_pos = int(np.argmax(np.abs(proj)))
        best_sign = 1 if proj[idx_pos] >= 0 else -1
    else:
        idx_pos = int(np.argmax(proj))
        best_sign = 1
    best_tau = float(taus_coarse[idx_pos])

    dt_step = (taus_coarse[1] - taus_coarse[0]) * 2.0
    taus_fine = np.linspace(best_tau - dt_step, best_tau + dt_step, 401)
    proj_fine = np.real(np.exp(2j * np.pi * np.outer(taus_fine, f_ov)) @ np.conj(unit_ratio)) / len(f_ov)
    idx_fine = int(np.argmax(best_sign * proj_fine))
    best_tau = float(taus_fine[idx_fine])
    best_score = float(best_sign * proj_fine[idx_fine])

    aligned_gp = h_gp * (best_sign * gain * np.exp(2j * np.pi * f * best_tau))
    delta_ov = aligned_gp[ov] / h_el[ov]
    mag_p90_db = float(np.percentile(np.abs(_db(delta_ov)), 90))
    phase_p90_deg = float(np.percentile(np.abs(np.angle(delta_ov, deg=True)), 90))

    s_lo, s_hi = float(splice_hz[0]), float(splice_hz[1])
    if not (0.0 < s_lo < s_hi):
        raise ValueError("Invalid splice_hz band")
    u = np.clip(np.log(np.maximum(f, 1e-6) / s_lo) / math.log(s_hi / s_lo), 0.0, 1.0)
    w_el = np.sin(0.5 * np.pi * u) ** 2
    w_gp = 1.0 - w_el

    spliced = np.full_like(h_el, np.nan + 0j)
    valid = np.zeros(len(f), dtype=bool)
    below = f <= s_lo
    above = f >= s_hi
    mid = (~below) & (~above)

    spliced[below & ok_gp] = aligned_gp[below & ok_gp]
    valid[below & ok_gp] = True
    spliced[above & ok_el] = h_el[above & ok_el]
    valid[above & ok_el] = True
    both_mid = mid & ok_el & ok_gp
    spliced[both_mid] = w_gp[both_mid] * aligned_gp[both_mid] + w_el[both_mid] * h_el[both_mid]
    valid[both_mid] = True
    gp_only_mid = mid & (~ok_el) & ok_gp
    spliced[gp_only_mid] = aligned_gp[gp_only_mid]
    valid[gp_only_mid] = True

    return dict(
        spliced=spliced,
        valid=valid,
        aligned_gp=aligned_gp,
        gain_db=float(20.0 * math.log10(max(gain, 1e-12))),
        delay_us=float(-best_tau * 1e6),
        sign=int(best_sign),
        coherence=best_score,
        overlap_mag_p90_db=mag_p90_db,
        overlap_phase_p90_deg=phase_p90_deg,
        overlap_bins=int(np.sum(ov)),
        consistent=bool(mag_p90_db <= 1.0 and phase_p90_deg <= 12.0 and best_score >= 0.95),
    )


def project_parallax(
    hz: np.ndarray,
    responses: np.ndarray,
    *,
    driver_heights_m: tuple[float, ...] | list[float] | np.ndarray,
    measured_radius_m: float,
    measured_height_m: float,
    target_radius_m: float,
    target_height_m: float,
    temperature_c: float = 20.0,
    ref_idx: int | None = None,
) -> dict:
    """Project N-way complex responses geometrically from measurement distance to listening seat."""
    f = np.asarray(hz, dtype=float)
    h = np.asarray(responses, dtype=complex)
    heights = np.asarray(driver_heights_m, dtype=float)
    if h.ndim != 2 or h.shape[1] != len(f):
        raise ValueError("Expected responses with shape (n_ways, len(hz))")
    if len(heights) != h.shape[0]:
        raise ValueError("driver_heights_m length must match responses.shape[0]")

    c = 331.3 + 0.606 * float(temperature_c)
    d_meas = np.hypot(float(measured_radius_m), float(measured_height_m) - heights)
    d_targ = np.hypot(float(target_radius_m), float(target_height_m) - heights)

    r_idx = (len(heights) - 1) if ref_idx is None else int(ref_idx)
    delta_d = (d_targ - d_targ[r_idx]) - (d_meas - d_meas[r_idx])
    delta_t_s = delta_d / c
    spread_gain = (d_meas / d_targ) / (d_meas[r_idx] / d_targ[r_idx])

    projected = h * spread_gain[:, None] * np.exp(-2j * np.pi * np.outer(delta_t_s, f))
    return dict(
        responses=projected,
        relative_delay_shift_us=(delta_t_s * 1e6).tolist(),
        relative_level_shift_db=(20.0 * np.log10(spread_gain)).tolist(),
        speed_of_sound_m_s=float(c),
        measured_distances_m=d_meas.tolist(),
        target_distances_m=d_targ.tolist(),
    )


def _interp_angle_power(angles_deg: np.ndarray, mag_sq: np.ndarray, target_deg: float) -> np.ndarray:
    order = np.argsort(angles_deg)
    ang = angles_deg[order]
    p = mag_sq[order]
    if target_deg <= ang[0]:
        return p[0]
    if target_deg >= ang[-1]:
        return p[-1]
    hi = int(np.searchsorted(ang, target_deg))
    lo = hi - 1
    w = (target_deg - ang[lo]) / max(ang[hi] - ang[lo], 1e-12)
    return (1.0 - w) * p[lo] + w * p[hi]


def spinorama(
    hz: np.ndarray,
    horiz_deg: np.ndarray,
    horiz_responses: np.ndarray,
    vert_deg: np.ndarray,
    vert_responses: np.ndarray,
) -> dict:
    """Compute ANSI/CTA-2034-A Spinorama curves (ON, LW, ER, SP, ERDI, SPDI, PIR)."""
    f = np.asarray(hz, dtype=float)
    h_ang = np.asarray(horiz_deg, dtype=float)
    v_ang = np.asarray(vert_deg, dtype=float)
    h_p = np.abs(np.asarray(horiz_responses, dtype=complex)) ** 2
    v_p = np.abs(np.asarray(vert_responses, dtype=complex)) ** 2
    if h_p.shape != (len(h_ang), len(f)) or v_p.shape != (len(v_ang), len(f)):
        raise ValueError("Polar angle arrays and response matrices do not match")

    has_neg_h = bool(np.any(h_ang < 0))
    min_h_ang = float(h_ang.min())

    def h_at(deg: float) -> np.ndarray:
        if has_neg_h and deg >= min_h_ang:
            return _interp_angle_power(h_ang, h_p, deg)
        return _interp_angle_power(h_ang, h_p, abs(deg))

    def v_at(deg: float) -> np.ndarray:
        return _interp_angle_power(v_ang, v_p, deg)

    on_p = h_at(0.0)
    lw_p = np.mean(
        [on_p, h_at(10), h_at(-10), h_at(20), h_at(-20), h_at(30), h_at(-30), v_at(10), v_at(-10)],
        axis=0,
    )

    floor_p = np.mean([v_at(-20), v_at(-30), v_at(-40)], axis=0)
    ceil_p = np.mean([v_at(40), v_at(50), v_at(60)], axis=0)
    front_p = np.mean([on_p, h_at(10), h_at(-10), h_at(20), h_at(-20), h_at(30), h_at(-30)], axis=0)
    side_p = np.mean([h_at(a) for a in (40, -40, 50, -50, 60, -60, 70, -70, 80, -80)], axis=0)
    rear_p = np.mean(
        [
            h_at(a)
            for a in (90, -90, 100, -100, 110, -110, 120, -120, 130, -130, 140, -140, 150, -150, 160, -160, 170, -170, 180)
        ],
        axis=0,
    )
    er_p = np.mean([floor_p, ceil_p, front_p, side_p, rear_p], axis=0)

    sp_num = np.zeros_like(f)
    sp_den = 0.0
    v_sym_max = min(abs(float(v_ang.min())), abs(float(v_ang.max())))
    for theta in range(0, 181, 10):
        t0 = math.radians(max(0.0, theta - 5.0))
        t1 = math.radians(min(180.0, theta + 5.0))
        weight = math.cos(t0) - math.cos(t1)
        if theta in (0, 180):
            ring_p = h_at(float(theta))
        else:
            samples = [h_at(float(theta)), h_at(-float(theta))]
            if theta <= v_sym_max:
                samples.append(v_at(float(theta)))
                samples.append(v_at(-float(theta)))
            ring_p = np.mean(samples, axis=0)
        sp_num += weight * ring_p
        sp_den += weight
    sp_p = sp_num / max(sp_den, 1e-12)

    pir_p = 0.12 * lw_p + 0.44 * er_p + 0.44 * sp_p

    def to_db(pwr: np.ndarray) -> np.ndarray:
        return 10.0 * np.log10(np.maximum(pwr, 1e-24))

    on_db = to_db(on_p)
    lw_db = to_db(lw_p)
    er_db = to_db(er_p)
    sp_db = to_db(sp_p)
    pir_db = to_db(pir_p)
    return dict(
        hz=f,
        on_axis_db=on_db,
        listening_window_db=lw_db,
        early_reflections_db=er_db,
        sound_power_db=sp_db,
        predicted_in_room_db=pir_db,
        erdi_db=lw_db - er_db,
        spdi_db=lw_db - sp_db,
        early_components_db=dict(
            floor=to_db(floor_p),
            ceiling=to_db(ceil_p),
            front=to_db(front_p),
            side=to_db(side_p),
            rear=to_db(rear_p),
        ),
        vertical_clamped=bool(v_ang.min() > -40.0 or v_ang.max() < 60.0),
    )


def olive_preference_score(spin: dict) -> dict:
    """Sean Olive (AES 2004, Paper 6113) CTA-2034 Loudspeaker Preference Score.

    Score = 12.69 - 2.49*NBD_ON - 2.99*NBD_PIR - 4.31*LFX + 2.32*SM_PIR
    """
    f = np.asarray(spin["hz"], dtype=float)
    on = np.asarray(spin["on_axis_db"], dtype=float)
    lw = np.asarray(spin["listening_window_db"], dtype=float)
    sp = np.asarray(spin["sound_power_db"], dtype=float)
    pir = np.asarray(spin["predicted_in_room_db"], dtype=float)

    def _nbd(curve: np.ndarray) -> float:
        edges = np.geomspace(100.0, 12000.0, 15)
        devs = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (f >= lo) & (f <= hi) & np.isfinite(curve)
            if np.sum(m) >= 2:
                vals = curve[m]
                devs.append(float(np.mean(np.abs(vals - np.mean(vals)))))
        return float(np.mean(devs)) if devs else 0.0

    nbd_on = _nbd(on)
    nbd_pir = _nbd(pir)

    mid_mask = (f >= 300.0) & (f <= 10000.0) & np.isfinite(lw)
    ref_lw = float(np.mean(lw[mid_mask])) if np.any(mid_mask) else 0.0
    low_mask = (f >= 20.0) & (f <= 300.0) & np.isfinite(sp)
    f_low = f[low_mask]
    sp_low = sp[low_mask]
    below = np.flatnonzero(sp_low < ref_lw - 6.0)
    if len(below) == 0:
        f_lfx = float(f_low[0]) if len(f_low) else 20.0
    else:
        f_lfx = float(f_low[below[-1]])
    lfx = math.log10(max(f_lfx, 15.0))

    pir_mask = (f >= 100.0) & (f <= 16000.0) & np.isfinite(pir)
    x = np.log10(f[pir_mask])
    y = pir[pir_mask]
    if len(x) >= 3 and np.std(y) > 1e-9:
        r = float(np.corrcoef(x, y)[0, 1])
        sm_pir = float(r * r) if r <= 0.0 else max(0.0, float(1.0 - np.var(y)))
    else:
        sm_pir = 1.0

    score = 12.69 - 2.49 * nbd_on - 2.99 * nbd_pir - 4.31 * lfx + 2.32 * sm_pir
    return dict(
        preference_score=round(float(score), 3),
        nbd_on_db=round(nbd_on, 4),
        nbd_pir_db=round(nbd_pir, 4),
        lfx_hz=round(f_lfx, 2),
        lfx_log10=round(lfx, 4),
        sm_pir=round(sm_pir, 4),
    )
