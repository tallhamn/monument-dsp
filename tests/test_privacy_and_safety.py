"""Automated privacy-hygiene, active-speaker safety disclaimer & zero-side-effect import checks."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]

# Build forbidden patterns dynamically so this test file itself never triggers plain-text scanners.
FORBIDDEN_PATTERNS = [
    ("personal_user_home", re.compile(r"/" + r"Users/", re.IGNORECASE)),
    ("linux_user_home", re.compile(r"/" + r"home/[a-zA-Z0-9._-]+", re.IGNORECASE)),
    ("personal_username", re.compile(r"\b" + "mar" + "cus\b", re.IGNORECASE)),
    ("serial_ufx", re.compile("2338" + "6848")),
    ("serial_m30", re.compile("816" + "4E", re.IGNORECASE)),
    ("room_code", re.compile(r"\b" + "A10" + "2E\b")),
    ("private_dropbox", re.compile("Old " + "Dropbox", re.IGNORECASE)),
    ("private_2014_bobkatz", re.compile("bob" + "katz", re.IGNORECASE)),
    ("private_2014_mttarget", re.compile("mtt" + "arget", re.IGNORECASE)),
    ("private_nuc_host", re.compile("NUC10" + "i7FNH", re.IGNORECASE)),
    ("email_address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
]

SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", "build", "dist"}


def _iter_repo_text_files():
    this_file = Path(__file__).resolve()
    for path in REPO_ROOT.rglob("*"):
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.resolve() == this_file:
            continue
        if path.suffix.lower() in {".png", ".wav", ".npy", ".pyc", ".f32"}:
            continue
        yield path


def test_zero_privacy_leaks_across_entire_repository():
    hits = []
    for path in _iter_repo_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(REPO_ROOT)
        for label, pat in FORBIDDEN_PATTERNS:
            m = pat.search(text)
            if m:
                hits.append(f"{rel}: matched {label} ({m.group(0)!r})")
    assert not hits, "Privacy leaks detected:\n" + "\n".join(hits)


def test_prominent_safety_disclaimers_present():
    required_docs = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "SAFETY.md",
        REPO_ROOT / "examples" / "monument-one" / "README.md",
        REPO_ROOT / "examples" / "2way-starter" / "README.md",
    ]
    for doc in required_docs:
        assert doc.is_file(), f"Missing required safety doc: {doc}"
        txt = doc.read_text(encoding="utf-8").lower()
        assert "safety" in txt and ("tweeter" in txt or "active" in txt)


def test_import_has_zero_audio_io_side_effects():
    # Importing monument_dsp and all submodules must never touch sounddevice or open streams.
    code = (
        "import sys; "
        "import monument_dsp; "
        "from monument_dsp import config, physics, calibration, sweeps, capture, commission, "
        "distortion, spinorama, crossover, optimize, outdoor, room_mimo, indoor, voicing, "
        "camilla, presets, switcher, bundler, report, cli; "
        "assert 'sounddevice' not in sys.modules, 'sounddevice imported eagerly!'"
    )
    import os
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
