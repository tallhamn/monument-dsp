"""Interactive 1-key live CamillaDSP preset switcher driven by `speaker.yaml`.

Starts SILENT by default until the operator explicitly presses a preset key (or passes `--start`).
Always cleans up child CamillaDSP processes on `[0]`, `[q]`, `SIGINT`, `SIGTERM`, or exit.
"""
from __future__ import annotations

from pathlib import Path
import signal
import subprocess
import sys
import termios
import time
import tty

from . import camilla
from .config import SpeakerConfig


def resolve_preset_configs(
    cfg: SpeakerConfig,
    source_name: str,
    *,
    build_root: Path,
) -> dict[str, tuple[str, str, Path]]:
    """Locate verified `live-playback.yml` files for every configured preset and source."""
    if source_name not in cfg.camilladsp.sources:
        raise ValueError(
            f"Unsupported source {source_name!r}; available: {list(cfg.camilladsp.sources.keys())}"
        )
    out: dict[str, tuple[str, str, Path]] = {}
    for item in cfg.camilladsp.presets.items:
        yml = (Path(build_root) / f"live-playback-{item.tag}-{source_name}" / "live-playback.yml").resolve()
        if not yml.is_file():
            raise FileNotFoundError(
                f"Missing live config {yml}. Build presets first with: monument-dsp -c speaker.yaml presets build"
            )
        out[item.key] = (item.tag, item.description, yml)
    return out


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2.0)


def _getch() -> str:
    if not sys.stdin.isatty():
        line = sys.stdin.readline()
        return line.strip()[:1] if line else "q"
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def run_switcher(
    cfg: SpeakerConfig,
    *,
    source_name: str | None = None,
    start_preset: str | None = None,
    build_root: Path = Path("build"),
    camilla_bin: Path | str | None = None,
    input_fn=None,
) -> int:
    """Interactive 1-key live CamillaDSP switcher. Starts SILENT unless `start_preset` is given."""
    eff_source = next(iter(cfg.camilladsp.sources.keys())) if source_name is None else source_name
    camilla_exe = camilla.resolve_camilla_binary(cfg, override=camilla_bin)
    if camilla_exe is None or not camilla_exe.is_file():
        print("ERROR: CamillaDSP binary not found (check camilladsp.binary or CAMILLADSP_BIN).", file=sys.stderr)
        return 1
    try:
        configs = resolve_preset_configs(cfg, eff_source, build_root=build_root)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    b_root = Path(build_root)
    b_root.mkdir(parents=True, exist_ok=True)
    log_path = (b_root / "camilladsp-live.log").resolve()
    keys = list(configs.keys())

    src_cfg = cfg.camilladsp.sources[eff_source]
    pb_cfg = cfg.camilladsp.playback
    print(f"\n{cfg.project.name} Live Switcher (source={eff_source}: {src_cfg.device} -> {pb_cfg.device})")
    print(
        f"SAFETY PREFLIGHT: Verify {cfg.hardware.interface.name} outputs are flat/linked, "
        f"reference level = {cfg.camilladsp.presets.safety_reference}, and volume knob starts LOW."
    )
    print("-" * 96)
    for key in keys:
        tag, desc, _ = configs[key]
        print(f"  [{key}] {tag:22s} — {desc}")
    print("  [0] SILENCE / stop CamillaDSP")
    print("  [q] Quit (stops CamillaDSP cleanly)")
    print("-" * 96)

    proc: subprocess.Popen | None = None
    active: str | None = None
    log_fh = None

    def _activate(key: str) -> None:
        nonlocal proc, active, log_fh
        tag, desc, yml = configs[key]
        if active == key and proc is not None and proc.poll() is None:
            return
        _stop_proc(proc)
        if log_fh is not None:
            log_fh.close()
        log_fh = log_path.open("wb")
        proc = subprocess.Popen(
            [str(camilla_exe), str(yml)],
            cwd=str(yml.parent),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        time.sleep(0.25)
        if proc.poll() is not None:
            log_fh.flush()
            tail = log_path.read_text(errors="replace").strip().splitlines()[-3:]
            active = None
            print(f"\r\033[KERROR: CamillaDSP exited immediately ({' | '.join(tail)})", end="", flush=True)
            return
        active = key
        print(f"\r\033[KState: [{key}] {tag.upper():22s} ACTIVE — {desc}", end="", flush=True)

    def _cleanup(*_a):
        _stop_proc(proc)
        if log_fh is not None:
            log_fh.close()
        print("\nStopped CamillaDSP cleanly.")
        raise SystemExit(0)

    old_sigint = signal.getsignal(signal.SIGINT)
    old_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    key_hint = f"[{'/'.join(keys)}]"
    if start_preset is not None:
        key_map = {k: k for k in configs}
        key_map.update({tag.lower(): k for k, (tag, _, _) in configs.items()})
        k0 = key_map.get(start_preset.lower())
        if k0:
            _activate(k0)
        else:
            print(f"WARNING: Unknown --start preset {start_preset!r}; starting silent.", file=sys.stderr)
            print(f"State: STOPPED (silent) — press {key_hint}, [0] Silence, [q] Quit ", end="", flush=True)
    else:
        print(f"State: STOPPED (silent) — press {key_hint}, [0] Silence, [q] Quit ", end="", flush=True)

    read_key = _getch if input_fn is None else input_fn
    try:
        while True:
            ch = str(read_key()).lower()
            if not ch or ch in ("q", "\x03"):
                break
            if ch in ("0", "m", " "):
                _stop_proc(proc)
                proc = None
                active = None
                print(f"\r\033[KState: STOPPED (silent) — press {key_hint}, [q] Quit", end="", flush=True)
                continue
            if ch in configs:
                _activate(ch)
    finally:
        _stop_proc(proc)
        if log_fh is not None:
            log_fh.close()
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
        print("\nStopped CamillaDSP cleanly.")
    return 0
