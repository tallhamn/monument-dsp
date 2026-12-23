"""MIMO L+R multi-seat bass phase (2nd-order all-pass) + magnitude cut room optimizer.

Config-driven and sample-rate parameterized. Adds unity-magnitude 2nd-order all-pass
sections in the bass band to recover room-induced L+R coherent phase cancellation dips
without any boost or headroom loss, while strictly preserving stereo imaging above the
configured HF imaging boundary (default 300 Hz).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np
from scipy import ndimage, signal

from .config import MimoBassConfig

SIDES = ("left", "right")
SCENARIOS = ("left", "right", "independent", "half_correlated", "coherent", "earlier", "later")
WEIGHTS = np.array([0.15, 0.15, 0.10, 0.10, 0.30, 0.10, 0.10], dtype=float)
SHIFT_US = 150.0
SAFE = 1.0       # maximum added deficit or worsening of coherent cancellation in dB
MIN_GAIN = 0.05
REGRESSION = 0.25


def db(x: np.ndarray | float) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def _band_edges(band_hz: tuple[float, float]) -> np.ndarray:
    lo, hi = float(band_hz[0]), float(band_hz[1])
    if hi <= lo * 1.5:
        raise ValueError(f"MIMO bass band too narrow: {band_hz}")
    edge_hi = min(hi * 0.6, lo * 1.2)
    edge = np.linspace(lo, edge_hi, 4)
    return np.r_[edge[:-1], np.geomspace(edge_hi, hi, 38)]


@dataclass(frozen=True)
class Cut:
    """Minimum-phase RBJ peaking EQ section (cut-only in room optimization)."""

    frequency_hz: float
    gain_db: float
    q: float
    sample_rate: int = 48000

    def sos(self, fs: int | None = None) -> np.ndarray:
        sr = int(self.sample_rate if fs is None else fs)
        amplitude = 10.0 ** (self.gain_db / 40.0)
        omega = 2.0 * math.pi * self.frequency_hz / sr
        alpha = math.sin(omega) / (2.0 * self.q)
        middle = -2.0 * math.cos(omega)
        a0 = 1.0 + alpha / amplitude
        return np.array(
            [[
                1.0 + alpha * amplitude,
                middle,
                1.0 - alpha * amplitude,
                a0,
                middle,
                1.0 - alpha / amplitude,
            ]],
            dtype=float,
        ) / a0


def complex_eq(
    cuts: list[Cut] | tuple[Cut, ...],
    frequency: np.ndarray,
    *,
    sample_rate: int = 48000,
) -> np.ndarray:
    if not cuts:
        return np.ones_like(frequency, dtype=complex)
    sos = np.vstack([c.sos(fs=sample_rate) for c in cuts])
    _, h = signal.sosfreqz(sos, worN=frequency, fs=sample_rate)
    return h


class Field:
    """Multi-seat native complex bass pressure evaluator (7 correlation scenarios)."""

    def __init__(self, hz: np.ndarray, h: np.ndarray, *, band_hz: tuple[float, float] = (25.0, 250.0)):
        f = np.asarray(hz, dtype=float)
        h_arr = np.asarray(h, dtype=complex)
        if (
            f.ndim != 1
            or h_arr.ndim != 3
            or h_arr.shape[1] != 2
            or h_arr.shape[2] != len(f)
            or not np.isfinite(f).all()
            or not np.isfinite(h_arr).all()
            or not np.all(np.diff(f) > 0)
        ):
            raise ValueError("Expected finite paired pressure (N_seats, 2, N_f) at increasing frequencies")
        edges = _band_edges(band_hz)
        ix = np.searchsorted(f, edges)
        ix[-1] = np.searchsorted(f, edges[-1], side="right")
        self.n = np.diff(ix)
        if self.n.min() < 2 or f[0] > band_hz[0] + (f[1] - f[0]) or f[-1] < band_hz[1]:
            raise ValueError(f"Insufficient {band_hz[0]:g}-{band_hz[1]:g} Hz resolution for MIMO field")
        self.edges = edges
        self.idx = ix[:-1] - ix[0]
        s = slice(ix[0], ix[-1])
        self.f = f[s]
        self.center = np.sqrt(edges[1:] * edges[:-1])
        self.h = h_arr[:, :, s].copy()
        self.shift = np.exp(-2j * np.pi * self.f * SHIFT_US * 1e-6)
        self.original, self.loss = self.levels(np.ones((1, 2, len(self.f)), dtype=complex))
        self.target = self.original.copy()
        self.target[..., 3:] = ndimage.median_filter(
            self.original[..., 3:], size=(1, 1, 1, 13), mode="nearest"
        )
        # Anchor coherent scenarios from the dip-free independent power envelope (+3 dB)
        # so wide room cancellation dips never drag the target down and penalize AllPass recovery.
        indep_env = self.target[:, :, 2:3, 3:] + 3.0103
        self.target[:, :, 4:, 3:] = np.maximum(self.target[:, :, 4:, 3:], indep_env - 1.5)

    def levels(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        def mean(a: np.ndarray) -> np.ndarray:
            return np.add.reduceat(a, self.idx, axis=-1) / self.n

        left = self.h[None, :, 0] * z[:, None, 0]
        right = self.h[None, :, 1] * z[:, None, 1]
        a, b = mean(np.abs(left) ** 2), mean(np.abs(right) ** 2)
        m = a + b
        coherent = mean(np.abs(left + right) ** 2)
        earlier = mean(np.abs(left + right * self.shift.conj()) ** 2)
        later = mean(np.abs(left + right * self.shift) ** 2)
        power = np.stack((a, b, m, (m + coherent) / 2.0, coherent, earlier, later), axis=2)
        levels = db(np.sqrt(power))
        loss = db(np.sqrt(mean((np.abs(left) + np.abs(right)) ** 2)))[:, :, None] - levels[:, :, 4:]
        return levels, loss


@dataclass(frozen=True)
class AllPass:
    """2nd-order digital all-pass filter (exact 0.00 dB magnitude, 0 -> -360 deg phase sweep)."""

    frequency_hz: float
    q: float
    sample_rate: int = 48000

    def sos(self, fs: int | None = None) -> np.ndarray:
        sr = int(self.sample_rate if fs is None else fs)
        if not (20.0 <= self.frequency_hz <= 200.0 and 0.5 <= self.q <= 5.5):
            raise ValueError(f"AllPass out of safe bass bounds: {self}")
        w0 = 2.0 * math.pi * self.frequency_hz / sr
        alpha = math.sin(w0) / (2.0 * self.q)
        cos_w0 = math.cos(w0)
        b0 = 1.0 - alpha
        b1 = -2.0 * cos_w0
        b2 = 1.0 + alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
        return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=float)

    def response(self, f: np.ndarray, fs: int | None = None) -> np.ndarray:
        sr = int(self.sample_rate if fs is None else fs)
        _, h = signal.sosfreqz(self.sos(fs=sr), worN=f, fs=sr)
        return h

    def peak_group_delay_ms(self) -> float:
        return float(2.0 * self.q / (math.pi * self.frequency_hz) * 1000.0)


@dataclass(frozen=True)
class MimoSolution:
    cuts: dict[str, tuple[Cut, ...]]
    allpass: dict[str, tuple[AllPass, ...]]
    sample_rate: int = 48000

    def to_dict(self) -> dict:
        return dict(
            sample_rate=int(self.sample_rate),
            cuts={s: [asdict(c) for c in self.cuts[s]] for s in SIDES},
            allpass={s: [asdict(a) for a in self.allpass[s]] for s in SIDES},
        )


def mimo_response(sol: MimoSolution, f: np.ndarray, *, sample_rate: int | None = None) -> np.ndarray:
    """Evaluate 2 x len(f) complex frequency response [left, right] of a MimoSolution."""
    sr = int(sol.sample_rate if sample_rate is None else sample_rate)
    out = np.ones((2, len(f)), dtype=complex)
    for i, side in enumerate(SIDES):
        if sol.cuts[side]:
            out[i] *= complex_eq(list(sol.cuts[side]), f, sample_rate=sr)
        for ap in sol.allpass[side]:
            out[i] *= ap.response(f, fs=sr)
    return out


def validate_mimo(
    sol: MimoSolution,
    *,
    mimo_cfg: MimoBassConfig | None = None,
    sample_rate: int | None = None,
) -> dict:
    """Verify stability, zero-boost, max cut, bass group delay, and HF stereo phase preservation."""
    cfg = MimoBassConfig() if mimo_cfg is None else mimo_cfg
    sr = int(sol.sample_rate if sample_rate is None else sample_rate)
    lo_b, hi_b = cfg.band_hz
    gd_ms = {}
    for side in SIDES:
        if len(sol.cuts[side]) > cfg.max_cuts:
            raise ValueError(f"Too many cut sections on {side}: {len(sol.cuts[side])} > {cfg.max_cuts}")
        if len(sol.allpass[side]) > cfg.max_allpass:
            raise ValueError(f"Too many all-pass sections on {side}: {len(sol.allpass[side])} > {cfg.max_allpass}")
        for cut in sol.cuts[side]:
            if not (lo_b <= cut.frequency_hz <= hi_b and -cfg.max_cut_db <= cut.gain_db < 0.0 and 1.5 <= cut.q <= 8.0):
                raise ValueError(f"Out-of-bounds cut: {cut}")
            if np.max(np.abs(np.roots(cut.sos(fs=sr)[0, 3:]))) >= 1.0:
                raise ValueError(f"Unstable cut: {cut}")
        tot_gd = 0.0
        for ap in sol.allpass[side]:
            sos = ap.sos(fs=sr)
            if np.max(np.abs(np.roots(sos[0, 3:]))) >= 1.0:
                raise ValueError(f"Unstable all-pass: {ap}")
            tot_gd += ap.peak_group_delay_ms()
        if tot_gd > cfg.max_group_delay_ms:
            raise ValueError(f"Excessive bass group delay on {side}: {tot_gd:.1f} ms > {cfg.max_group_delay_ms} ms")
        gd_ms[side] = round(tot_gd, 2)

    f_check = np.unique(np.r_[0.0, np.geomspace(10.0, sr / 2.0, 4096), cfg.hf_image_hz])
    z = mimo_response(sol, f_check, sample_rate=sr)
    if not np.isfinite(z).all() or float(db(z).max()) > 1e-6 or float(db(z).min()) < -cfg.max_cut_db - 0.01:
        raise ValueError("MIMO filter violates zero-boost or max-cut bounds")

    hf_mask = f_check >= cfg.hf_image_hz
    hf_phase_deg = float(np.max(np.abs(np.angle(z[0, hf_mask] * np.conj(z[1, hf_mask]), deg=True))))
    if hf_phase_deg > cfg.hf_phase_limit_deg:
        raise ValueError(
            f"Stereo imaging phase deviation >= {cfg.hf_image_hz} Hz is {hf_phase_deg:.1f} deg > {cfg.hf_phase_limit_deg} deg"
        )

    return dict(
        valid=True,
        max_group_delay_ms=gd_ms,
        hf_stereo_phase_diff_deg=round(hf_phase_deg, 2),
        min_gain_db=round(float(db(z).min()), 3),
        max_gain_db=round(float(db(z).max()), 5),
    )


def _mimo_objective(
    field: Field,
    z_batch: np.ndarray,
    base_seat: np.ndarray,
    base_loss: np.ndarray,
) -> dict:
    """Evaluate batch of (B, 2, N_f) MIMO responses on multi-seat coherence, flatness & spread."""
    levels, loss = field.levels(z_batch)
    err = levels - field.target
    deeper = np.minimum(field.original - field.target, 0.0) - np.minimum(err, 0.0)

    errors = err[..., 3:]
    cost = errors ** 2 + 0.6 * np.minimum(errors, 0.0) ** 2
    seat = np.sqrt((cost.mean(-1) * WEIGHTS).sum(-1))
    spread = np.sqrt((levels[..., 3:].var(axis=1).mean(-1) * WEIGHTS).sum(-1))
    lo_c = max(float(field.edges[3]), 30.0)
    hi_c = min(float(field.edges[-1]), 200.0)
    low_band = (field.center >= lo_c) & (field.center <= hi_c)
    if not np.any(low_band):
        low_band = np.ones(len(field.center), dtype=bool)
    coh_loss_rms = np.sqrt(np.mean(loss[..., low_band] ** 2, axis=(1, 2, 3)))

    objective = 0.55 * seat.mean(-1) + 0.20 * seat.max(-1) + 0.10 * spread + 0.15 * coh_loss_rms
    return dict(
        score=objective,
        seat=seat,
        spread=spread,
        coh_loss_rms=coh_loss_rms,
        deficit=deeper.max((1, 2, 3)),
        loss_increase=(loss - base_loss).max((1, 2, 3)),
        edge_change=np.abs(err[..., :3]).max((1, 2, 3)),
        seat_regression=(seat - base_seat).max(-1),
    )


def mimo_fit(
    hz: np.ndarray,
    h_train: np.ndarray,
    *,
    mimo_cfg: MimoBassConfig | None = None,
    sample_rate: int = 48000,
    max_allpass: int | None = None,
    max_cuts: int | None = None,
) -> tuple[MimoSolution, dict]:
    """Fit coupled L+R bass all-pass phase sections + minimum-phase cuts across training seats."""
    cfg = MimoBassConfig() if mimo_cfg is None else mimo_cfg
    n_ap = cfg.max_allpass if max_allpass is None else int(max_allpass)
    n_cuts = cfg.max_cuts if max_cuts is None else int(max_cuts)
    max_cut_int = max(1, int(round(cfg.max_cut_db)))
    sr = int(sample_rate)

    field = Field(hz, h_train, band_hz=cfg.band_hz)
    f = field.f
    empty = MimoSolution(cuts={s: () for s in SIDES}, allpass={s: () for s in SIDES}, sample_rate=sr)
    z0 = mimo_response(empty, f, sample_rate=sr)[None]
    _, base_loss = field.levels(z0)
    base_m = _mimo_objective(field, z0, np.zeros(len(h_train)), base_loss)
    base_seat = base_m["seat"][0]
    base_m = _mimo_objective(field, z0, base_seat, base_loss)

    cur_cuts: dict[str, list[Cut]] = {s: [] for s in SIDES}
    cur_ap: dict[str, list[AllPass]] = {s: [] for s in SIDES}
    incumbent = float(base_m["score"][0])
    evaluated = 0

    def _current_sol() -> MimoSolution:
        return MimoSolution(
            cuts={s: tuple(cur_cuts[s]) for s in SIDES},
            allpass={s: tuple(cur_ap[s]) for s in SIDES},
            sample_rate=sr,
        )

    def _hf_ok(sol: MimoSolution) -> bool:
        try:
            validate_mimo(sol, mimo_cfg=cfg, sample_rate=sr)
            return True
        except ValueError:
            return False

    # Stage 1: Greedy 2nd-order bass all-pass search targeting worst coherent L+R cancellation.
    ap_lo, ap_hi = cfg.allpass_band_hz
    f_hf = np.geomspace(cfg.hf_image_hz, min(4000.0, 0.45 * sr), 64)
    for _ in range(n_ap):
        z_cur = mimo_response(_current_sol(), f, sample_rate=sr)
        _, cur_loss = field.levels(z_cur[None])
        loss_prof = cur_loss[0, :, 0, :].mean(axis=0)
        cand_mask = (field.center >= ap_lo) & (field.center <= ap_hi)
        cand_idx = np.flatnonzero(cand_mask)
        top_idx = cand_idx[np.argsort(loss_prof[cand_idx])[::-1][:8]]
        coarse = [float(x) for x in np.linspace(ap_lo + 5.0, ap_hi - 5.0, 5) if ap_lo <= x <= ap_hi]
        freqs = sorted({round(float(field.center[i]), 1) for i in top_idx} | {round(c, 1) for c in coarse})

        best_step = None
        for side_idx, side in enumerate(SIDES):
            if len(cur_ap[side]) >= n_ap:
                continue
            batch_props = []
            batch_z = []
            z_hf_cur = mimo_response(_current_sol(), f_hf, sample_rate=sr)
            for fc in freqs:
                for q in (0.75, 1.1, 1.6, 2.4, 3.5):
                    ap = AllPass(fc, q, sample_rate=sr)
                    if sum(a.peak_group_delay_ms() for a in cur_ap[side]) + ap.peak_group_delay_ms() > cfg.max_group_delay_ms:
                        continue
                    z_hf_try = z_hf_cur.copy()
                    z_hf_try[side_idx] *= ap.response(f_hf, fs=sr)
                    if float(np.max(np.abs(np.angle(z_hf_try[0] * np.conj(z_hf_try[1]), deg=True)))) > cfg.hf_phase_limit_deg:
                        continue
                    z_try = z_cur.copy()
                    z_try[side_idx] *= ap.response(f, fs=sr)
                    batch_props.append((side, ap))
                    batch_z.append(z_try)
            if not batch_z:
                continue
            m = _mimo_objective(field, np.stack(batch_z, axis=0), base_seat, base_loss)
            evaluated += len(batch_z)
            allowed = (
                (m["deficit"] <= SAFE)
                & (m["loss_increase"] <= SAFE)
                & (m["edge_change"] <= SAFE)
                & (m["seat_regression"] <= REGRESSION)
            )
            for k in np.argsort(m["score"]):
                if not allowed[k]:
                    continue
                sc = float(m["score"][k])
                if sc < incumbent - MIN_GAIN:
                    if best_step is None or sc < best_step[0]:
                        best_step = (sc, batch_props[k][0], batch_props[k][1])
                break
        if best_step is None:
            break
        incumbent, win_side, win_ap = best_step
        cur_ap[win_side].append(win_ap)

        # Local refinement of the newly added all-pass (fc, Q).
        for step_f, step_q in ((0.06, 0.25), (0.02, 0.1)):
            base_ap = cur_ap[win_side][-1]
            trials = []
            z_base_no_last = mimo_response(
                MimoSolution(
                    cuts={s: tuple(cur_cuts[s]) for s in SIDES},
                    allpass={s: tuple(cur_ap[s][:-1] if s == win_side else cur_ap[s]) for s in SIDES},
                    sample_rate=sr,
                ),
                f,
                sample_rate=sr,
            )
            win_idx = SIDES.index(win_side)
            for df in (-step_f, 0.0, step_f):
                for dq in (-step_q, 0.0, step_q):
                    if df == 0.0 and dq == 0.0:
                        continue
                    fc_n = round(float(np.clip(base_ap.frequency_hz * (1.0 + df), max(25.0, ap_lo - 3.0), min(180.0, ap_hi + 5.0))), 2)
                    q_n = round(float(np.clip(base_ap.q * (1.0 + dq), 0.65, 4.5)), 3)
                    cand = AllPass(fc_n, q_n, sample_rate=sr)
                    test_ap = {s: tuple(cur_ap[s][:-1] + [cand] if s == win_side else cur_ap[s]) for s in SIDES}
                    sol_try = MimoSolution(cuts={s: tuple(cur_cuts[s]) for s in SIDES}, allpass=test_ap, sample_rate=sr)
                    if not _hf_ok(sol_try):
                        continue
                    z_try = z_base_no_last.copy()
                    z_try[win_idx] *= cand.response(f, fs=sr)
                    trials.append((cand, z_try))
            if trials:
                m = _mimo_objective(field, np.stack([t[1] for t in trials], axis=0), base_seat, base_loss)
                evaluated += len(trials)
                allowed = (
                    (m["deficit"] <= SAFE)
                    & (m["loss_increase"] <= SAFE)
                    & (m["edge_change"] <= SAFE)
                    & (m["seat_regression"] <= REGRESSION)
                )
                for k in np.argsort(m["score"]):
                    if not allowed[k]:
                        continue
                    if float(m["score"][k]) < incumbent - 1e-4:
                        incumbent = float(m["score"][k])
                        cur_ap[win_side][-1] = trials[k][0]
                    break

    # Stage 2: Coupled minimum-phase parametric cuts on top of phase-aligned L+R response.
    for _ in range(n_cuts):
        z_cur = mimo_response(_current_sol(), f, sample_rate=sr)
        cur_lvls, _ = field.levels(z_cur[None])
        delta = cur_lvls[0] - field.target[0]
        profile = np.maximum(delta[:, :5], 0.0).mean(axis=0).max(axis=0)
        peaks = signal.find_peaks(profile, height=0.8, prominence=0.4, distance=2)[0]
        freqs = [
            float(field.center[i])
            for i in sorted(peaks, key=profile.__getitem__, reverse=True)
            if i >= 3
            and all(
                abs(math.log2(field.center[i] / c.frequency_hz)) >= 1.0 / 12.0
                for ways in cur_cuts.values()
                for c in ways
            )
        ][:6]
        if not freqs:
            break
        best_cut = None
        for fc in freqs:
            for q in (2.0, 4.0, 6.0):
                batch_opts = []
                batch_z = []
                side_eq = {
                    g: (complex_eq([Cut(fc, -float(g), q, sample_rate=sr)], f, sample_rate=sr) if g > 0 else np.ones_like(f))
                    for g in range(max_cut_int + 1)
                }
                for gl in range(max_cut_int + 1):
                    for gr in range(max_cut_int + 1):
                        if gl + gr == 0 or abs(gl - gr) > 3:
                            continue
                        if (gl > 0 and len(cur_cuts["left"]) >= n_cuts) or (gr > 0 and len(cur_cuts["right"]) >= n_cuts):
                            continue
                        z_try = z_cur.copy()
                        z_try[0] *= side_eq[gl]
                        z_try[1] *= side_eq[gr]
                        batch_opts.append((fc, q, gl, gr))
                        batch_z.append(z_try)
                if not batch_z:
                    continue
                zb = np.stack(batch_z, axis=0)
                m = _mimo_objective(field, zb, base_seat, base_loss)
                evaluated += len(batch_z)
                allowed = (
                    (m["deficit"] <= SAFE)
                    & (m["loss_increase"] <= SAFE)
                    & (m["edge_change"] <= SAFE)
                    & (m["seat_regression"] <= REGRESSION)
                    & (db(zb).min(axis=(1, 2)) >= -cfg.max_cut_db)
                )
                for k in np.argsort(m["score"]):
                    if not allowed[k]:
                        continue
                    sc = float(m["score"][k])
                    if sc >= incumbent - MIN_GAIN:
                        break
                    fc_c, q_c, gl_c, gr_c = batch_opts[k]
                    cand_c = {s: list(cur_cuts[s]) for s in SIDES}
                    if gl_c > 0:
                        cand_c["left"].append(Cut(fc_c, -float(gl_c), q_c, sample_rate=sr))
                    if gr_c > 0:
                        cand_c["right"].append(Cut(fc_c, -float(gr_c), q_c, sample_rate=sr))
                    sol_c = MimoSolution(
                        cuts={s: tuple(cand_c[s]) for s in SIDES},
                        allpass={s: tuple(cur_ap[s]) for s in SIDES},
                        sample_rate=sr,
                    )
                    if not _hf_ok(sol_c):
                        continue
                    if best_cut is None or sc < best_cut[0]:
                        best_cut = (sc, batch_opts[k])
                    break
        if best_cut is None:
            break
        sc_win, (fc_w, q_w, gl_w, gr_w) = best_cut
        cand_cuts = {s: list(cur_cuts[s]) for s in SIDES}
        if gl_w > 0:
            cand_cuts["left"].append(Cut(fc_w, -float(gl_w), q_w, sample_rate=sr))
        if gr_w > 0:
            cand_cuts["right"].append(Cut(fc_w, -float(gr_w), q_w, sample_rate=sr))
        cur_cuts = cand_cuts
        incumbent = sc_win

    final_sol = _current_sol()
    val_info = validate_mimo(final_sol, mimo_cfg=cfg, sample_rate=sr)
    z_fin = mimo_response(final_sol, f, sample_rate=sr)[None]
    fin_m = _mimo_objective(field, z_fin, base_seat, base_loss)

    summary = dict(
        baseline_score_db=round(float(base_m["score"][0]), 4),
        final_score_db=round(float(fin_m["score"][0]), 4),
        score_improvement_db=round(float(base_m["score"][0] - fin_m["score"][0]), 4),
        baseline_coh_cancellation_rms_db=round(float(base_m["coh_loss_rms"][0]), 4),
        final_coh_cancellation_rms_db=round(float(fin_m["coh_loss_rms"][0]), 4),
        baseline_spread_db=round(float(base_m["spread"][0]), 4),
        final_spread_db=round(float(fin_m["spread"][0]), 4),
        evaluated_candidates=evaluated,
        validation=val_info,
        solution=final_sol.to_dict(),
    )
    return final_sol, summary


def evaluate_mimo(
    sol: MimoSolution,
    hz: np.ndarray,
    h_eval: np.ndarray,
    *,
    mimo_cfg: MimoBassConfig | None = None,
    sample_rate: int | None = None,
) -> dict:
    """Evaluate a frozen MimoSolution on independent holdout seats."""
    cfg = MimoBassConfig() if mimo_cfg is None else mimo_cfg
    sr = int(sol.sample_rate if sample_rate is None else sample_rate)
    field = Field(hz, h_eval, band_hz=cfg.band_hz)
    f = field.f
    z0 = np.ones((1, 2, len(f)), dtype=complex)
    z1 = mimo_response(sol, f, sample_rate=sr)[None]
    _, base_loss = field.levels(z0)
    m0 = _mimo_objective(field, z0, np.zeros(len(h_eval)), base_loss)
    m1 = _mimo_objective(field, z1, m0["seat"][0], base_loss)
    return dict(
        baseline_score_db=round(float(m0["score"][0]), 4),
        final_score_db=round(float(m1["score"][0]), 4),
        score_improvement_db=round(float(m0["score"][0] - m1["score"][0]), 4),
        baseline_coh_cancellation_rms_db=round(float(m0["coh_loss_rms"][0]), 4),
        final_coh_cancellation_rms_db=round(float(m1["coh_loss_rms"][0]), 4),
        baseline_spread_db=round(float(m0["spread"][0]), 4),
        final_spread_db=round(float(m1["spread"][0]), 4),
        max_seat_regression_db=round(float(m1["seat_regression"][0]), 4),
        added_deficit_db=round(float(m1["deficit"][0]), 4),
    )


def export_camilla_biquads(sol: MimoSolution, *, sample_rate: int | None = None) -> dict:
    """Export MimoSolution as native CamillaDSP Biquad filter definitions (zero FIR latency)."""
    sr = int(sol.sample_rate if sample_rate is None else sample_rate)
    filters = {}
    for side in SIDES:
        for idx, ap in enumerate(sol.allpass[side], 1):
            s = ap.sos(fs=sr)[0]
            filters[f"{side}_mimo_ap{idx}"] = {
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
        for c_idx, cut in enumerate(sol.cuts[side], 1):
            filters[f"{side}_mimo_cut{c_idx}"] = {
                "type": "Biquad",
                "parameters": {
                    "type": "Peaking",
                    "freq": float(cut.frequency_hz),
                    "gain": float(cut.gain_db),
                    "q": float(cut.q),
                },
            }
    return filters
