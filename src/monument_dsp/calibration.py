"""Microphone and windscreen calibration loading, flat-edge-hold correction, and curve fusion."""
from __future__ import annotations

from pathlib import Path
import numpy as np


def load_calibration_curve(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a two-column frequency/dB calibration file (ARTA, REW, Earthworks, UMIK, etc.).

    Ignores blank lines and comment/header lines beginning with '"', '#', '*', or ';'.
    """
    p = Path(path)
    rows: list[tuple[float, float]] = []
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.lstrip()
        if not stripped or stripped.startswith(('"', "#", "*", ";")):
            continue
        columns = stripped.replace(",", " ").split()
        if len(columns) < 2:
            continue
        try:
            f, db = float(columns[0]), float(columns[1])
        except ValueError as exc:
            # Skip single text header lines (e.g. "Sens Factor = ...") only before data begins.
            if not rows:
                continue
            raise ValueError(f"{p}: invalid calibration row {line!r}") from exc
        rows.append((f, db))
    data = np.asarray(rows, dtype=float)
    if (
        len(data) < 2
        or not np.all(np.isfinite(data))
        or data[0, 0] <= 0.0
        or not np.all(np.diff(data[:, 0]) > 0.0)
    ):
        raise ValueError(f"{p}: calibration frequencies must be positive and strictly increasing")
    return data[:, 0], data[:, 1]


def apply_cal_curve(
    freq: np.ndarray,
    transfer: np.ndarray,
    cal_freq: np.ndarray,
    cal_db: np.ndarray,
) -> np.ndarray:
    """Correct complex transfer magnitude using `(cal_freq, cal_db)` with flat edge hold.

    Clamping `freq` to `[cal_freq[0], cal_freq[-1]]` prevents abrupt step discontinuities
    when a factory calibration file starts above 20 Hz with a non-zero offset (e.g., an
    unnormalized measurement mic whose flat LF band sits below the first tabulated point).
    Phase is preserved unchanged.
    """
    f = np.asarray(freq, dtype=float)
    corrected = np.array(transfer, copy=True)
    clamped = np.clip(f, float(cal_freq[0]), float(cal_freq[-1]))
    deviation_db = np.interp(np.log(clamped), np.log(cal_freq), cal_db)
    corrected *= 10.0 ** (-deviation_db / 20.0)
    return corrected


def apply_cal_file(freq: np.ndarray, transfer: np.ndarray, path: str | Path) -> np.ndarray:
    """Load calibration file and apply flat-edge-hold magnitude correction."""
    cal_freq, cal_db = load_calibration_curve(path)
    return apply_cal_curve(freq, transfer, cal_freq, cal_db)


def combine_cal_curves(
    base_cal: tuple[np.ndarray, np.ndarray],
    extra_cal: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Sum two `(freq_hz, dev_db)` calibration curves on their union grid with flat edge hold."""
    f1, d1 = np.asarray(base_cal[0], dtype=float), np.asarray(base_cal[1], dtype=float)
    f2, d2 = np.asarray(extra_cal[0], dtype=float), np.asarray(extra_cal[1], dtype=float)
    f_union = np.unique(np.concatenate([f1, f2]))
    c1 = np.interp(np.log(np.clip(f_union, float(f1[0]), float(f1[-1]))), np.log(f1), d1)
    c2 = np.interp(np.log(np.clip(f_union, float(f2[0]), float(f2[-1]))), np.log(f2), d2)
    return f_union, c1 + c2
