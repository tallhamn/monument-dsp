"""Standalone zero-venv listening release bundler (pure-stdlib Python 3.9+ `listen` runner).

Packages:
- `bin/camilladsp` (when a local binary is supplied/found)
- `presets/<tag>/*.wav` (deduplicated 2*N FIR WAVs, verified byte-identical across sources)
- `presets/<tag>/<source>.yml` (checked via `camilladsp --check` when binary is available)
- `release-manifest.json` (always `playback_authorized: false`)
- `listen` (executable pure-stdlib Python 3.9+ launcher; zero numpy/scipy/yaml needed)
- `README.txt` (with active-speaker safety disclaimer and operator preflight)
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

from . import camilla
from .config import SpeakerConfig
from .sweeps import sha256_file

STANDALONE_LISTEN_SCRIPT = '''#!/usr/bin/env python3
"""Standalone 1-key live CamillaDSP preset switcher (zero external Python dependencies).

Runs on stock system Python 3.9+ using only the Python standard library and the bundled
`presets/` + `bin/camilladsp` alongside this script. Safe to symlink onto PATH and launch
from any working directory. Starts SILENT by default until a preset key is pressed.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import termios
import time
import tty


RELEASE_DIR = Path(__file__).resolve().parent


def _load_manifest(release_dir):
    manifest_path = release_dir / "release-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Missing release manifest at {}".format(manifest_path))
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _resolve_camilla(release_dir):
    bundled = (release_dir / "bin" / "camilladsp").resolve()
    if bundled.is_file():
        return bundled
    found = shutil.which("camilladsp")
    if found:
        return Path(found).resolve()
    return None


def _stop_proc(proc):
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2.0)


def _getch():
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


def _resolve_log_path(slug):
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Logs"
    else:
        xdg = os.environ.get("XDG_STATE_HOME")
        base = Path(xdg) if xdg else (Path.home() / ".local" / "state")
    try:
        base.mkdir(parents=True, exist_ok=True)
        return base / "{}-listen.log".format(slug)
    except OSError:
        return Path(tempfile.gettempdir()) / "{}-listen.log".format(slug)


def _resolve_configs(manifest, release_dir, source):
    configs = {}
    keys = []
    for item in manifest.get("presets", []):
        rel_yml = item.get("sources", {}).get(source)
        if not rel_yml:
            continue
        yml = (release_dir / rel_yml).resolve()
        if not yml.is_file():
            raise FileNotFoundError("Missing preset config {}".format(yml))
        key = str(item["key"])
        configs[key] = (str(item["tag"]), str(item["desc"]), yml)
        keys.append(key)
    if not keys:
        raise FileNotFoundError("No presets available for source={!r} in {}".format(source, release_dir))
    return configs, keys


def main(argv=None):
    try:
        manifest = _load_manifest(RELEASE_DIR)
    except Exception as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 1

    sources = list(manifest.get("sources") or [])
    default_src = sources[0] if sources else "default"
    proj_name = manifest.get("project_name", "Active Speaker")
    proj_slug = manifest.get("project_slug", "speaker")

    ap = argparse.ArgumentParser(
        prog="listen",
        description="{} standalone 1-key CamillaDSP launcher (starts silent)".format(proj_name),
    )
    ap.add_argument(
        "--source",
        choices=sources if sources else None,
        default=default_src,
        help="Input source name (default: {})".format(default_src),
    )
    ap.add_argument("--start", default=None, help="Optionally start directly on a preset key or tag (default: silent)")
    ap.add_argument("--info", action="store_true", help="Print bundled release info and verify preset files, then exit")
    args = ap.parse_args(argv)

    camilla = _resolve_camilla(RELEASE_DIR)
    if camilla is None:
        print("ERROR: CamillaDSP binary not found in bin/camilladsp or on PATH.", file=sys.stderr)
        return 1

    try:
        configs, keys = _resolve_configs(manifest, RELEASE_DIR, args.source)
    except FileNotFoundError as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 1

    if args.info:
        print("{} Standalone Listening Release".format(proj_name))
        print("  Release dir : {}".format(RELEASE_DIR))
        print("  Built UTC   : {}".format(manifest.get("built_utc", "unknown")))
        print("  Git commit  : {}".format(manifest.get("git_commit", "unknown")))
        print("  CamillaDSP  : {} ({})".format(manifest.get("camilladsp_version", "unknown"), camilla))
        print("  Sources     : {}".format(", ".join(sources)))
        print("  Source      : {}".format(args.source))
        print("  Presets     : {}".format(len(keys)))
        for key in keys:
            tag, _desc, yml = configs[key]
            print("    [{}] {:22s} -> {}".format(key, tag, yml.relative_to(RELEASE_DIR)))
        return 0

    log_path = _resolve_log_path(proj_slug)
    print("\\n{} Live Switcher (standalone release, source={})".format(proj_name, args.source))
    for note in manifest.get("preflight_notes", []):
        print("  PREFLIGHT: {}".format(note))
    print("-" * 96)
    for key in keys:
        tag, desc, _ = configs[key]
        print("  [{}] {:22s} — {}".format(key, tag, desc))
    print("  [0] SILENCE / stop CamillaDSP")
    print("  [q] Quit (stops CamillaDSP cleanly)")
    print("-" * 96)

    proc = None
    active = None
    log_fh = None

    def _activate(key):
        nonlocal proc, active, log_fh
        tag, desc, yml = configs[key]
        if active == key and proc is not None and proc.poll() is None:
            return
        _stop_proc(proc)
        if log_fh is not None:
            log_fh.close()
        log_fh = log_path.open("wb")
        proc = subprocess.Popen(
            [str(camilla), str(yml)],
            cwd=str(yml.parent),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        time.sleep(0.25)
        if proc.poll() is not None:
            log_fh.flush()
            tail = log_path.read_text(errors="replace").strip().splitlines()[-3:]
            active = None
            print("\\r\\033[KERROR: CamillaDSP exited immediately ({})".format(" | ".join(tail)), end="", flush=True)
            return
        active = key
        print("\\r\\033[KState: [{}] {:22s} ACTIVE — {}".format(key, tag.upper(), desc), end="", flush=True)

    def _cleanup(*_a):
        _stop_proc(proc)
        if log_fh is not None:
            log_fh.close()
        print("\\nStopped CamillaDSP cleanly.")
        sys.exit(0)

    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    key_hint = "[{}]".format("/".join(keys))
    if args.start is not None:
        key_map = {k: k for k in configs}
        key_map.update({tag.lower(): k for k, (tag, _, _) in configs.items()})
        k0 = key_map.get(args.start.lower())
        if k0:
            _activate(k0)
        else:
            print("WARNING: Unknown --start preset {!r}; starting silent.".format(args.start), file=sys.stderr)
            print("State: STOPPED (silent) — press {} ... ".format(key_hint), end="", flush=True)
    else:
        print("State: STOPPED (silent) — press {} ... ".format(key_hint), end="", flush=True)

    try:
        while True:
            ch = _getch().lower()
            if not ch or ch in ("q", "\\x03"):
                break
            if ch in ("0", "m", " "):
                _stop_proc(proc)
                proc = None
                active = None
                print("\\r\\033[KState: STOPPED (silent) — press {}, [q] Quit".format(key_hint), end="", flush=True)
                continue
            if ch in configs:
                _activate(ch)
    finally:
        _stop_proc(proc)
        if log_fh is not None:
            log_fh.close()
        print("\\nStopped CamillaDSP cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _git_head_short(cwd: Path | None = None) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def build_standalone_release(
    cfg: SpeakerConfig,
    out_dir: Path,
    *,
    build_root: Path = Path("build"),
    camilla_bin: Path | str | None = None,
    install_symlink: Path | None = None,
    check_camilla: bool = True,
) -> dict:
    """Package a self-contained, zero-venv CamillaDSP listening release folder."""
    b_root = Path(build_root)
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    bin_dir = out / "bin"
    presets_dir = out / "presets"
    if presets_dir.exists():
        shutil.rmtree(presets_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)
    presets_dir.mkdir(parents=True, exist_ok=True)

    camilla_src = camilla.resolve_camilla_binary(cfg, override=camilla_bin) if camilla_bin is not False else None
    camilla_dst: Path | None = None
    camilla_sha: str | None = None
    camilla_ver = "unbundled (uses PATH)"
    if camilla_src is not None and camilla_src.is_file():
        camilla_dst = bin_dir / "camilladsp"
        shutil.copy2(camilla_src, camilla_dst)
        os.chmod(camilla_dst, 0o755)
        camilla_sha = sha256_file(camilla_dst)
        if check_camilla:
            vr = subprocess.run([str(camilla_dst), "--version"], capture_output=True, text=True, check=True)
            camilla_ver = (vr.stdout or vr.stderr).strip()

    wav_names = tuple(f"{side}_{w}.wav" for side in ("left", "right") for w in cfg.way_ids)
    all_sources = list(cfg.camilladsp.sources.keys())
    entries = []

    for item in cfg.camilladsp.presets.items:
        src_dirs = {
            src: (b_root / f"live-playback-{item.tag}-{src}").resolve()
            for src in all_sources
        }
        available = [src for src, d in src_dirs.items() if (d / "live-playback.yml").is_file()]
        if not available:
            raise FileNotFoundError(
                f"Missing live playback bundles for preset {item.tag!r} under {b_root}. "
                "Run `monument-dsp -c speaker.yaml presets build` first."
            )

        dst_preset = presets_dir / item.tag
        dst_preset.mkdir(parents=True, exist_ok=True)

        ref_src = available[0]
        wav_sha = {}
        for wn in wav_names:
            src_wav = src_dirs[ref_src] / wn
            if not src_wav.is_file():
                raise FileNotFoundError(f"Missing FIR WAV {src_wav}")
            dst_wav = dst_preset / wn
            shutil.copy2(src_wav, dst_wav)
            h0 = sha256_file(dst_wav)
            wav_sha[wn] = h0
            for other in available[1:]:
                other_wav = src_dirs[other] / wn
                if not other_wav.is_file() or sha256_file(other_wav) != h0:
                    raise RuntimeError(f"FIR WAV mismatch between {ref_src} and {other} for {item.tag}/{wn}")

        sources_rel = {}
        yml_sha = {}
        for src in available:
            src_yml = src_dirs[src] / "live-playback.yml"
            dst_yml = dst_preset / f"{src}.yml"
            shutil.copy2(src_yml, dst_yml)
            if check_camilla and camilla_dst is not None:
                chk = subprocess.run(
                    [str(camilla_dst), "--check", str(dst_yml)],
                    cwd=str(dst_preset),
                    capture_output=True,
                    text=True,
                )
                if chk.returncode != 0:
                    msg = (chk.stdout + chk.stderr).strip()
                    if not ("unknown variant" in msg.lower() and cfg.camilladsp.playback.backend.lower() in msg.lower()):
                        raise RuntimeError(f"CamillaDSP --check failed on {dst_yml}: {msg}")
            sources_rel[src] = f"presets/{item.tag}/{src}.yml"
            yml_sha[src] = sha256_file(dst_yml)

        entries.append(
            dict(
                key=item.key,
                tag=item.tag,
                desc=item.description,
                sources=sources_rel,
                yml_sha256=yml_sha,
                wav_sha256=wav_sha,
            )
        )

    preflight_notes = [
        f"Verify {cfg.hardware.interface.name} outputs match speaker.yaml and stay flat/linked.",
        f"Safety reference level: {cfg.camilladsp.presets.safety_reference} (<= {cfg.camilladsp.presets.max_l1_xmax_pct:g}% Xmax L1 bound).",
        "ACTIVE-SPEAKER SAFETY: Start volume LOW; never route unfiltered full-range audio directly to tweeters or midranges.",
    ]

    manifest = dict(
        version=1,
        project_name=cfg.project.name,
        project_slug=cfg.project.slug,
        playback_authorized=False,
        built_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit=_git_head_short(),
        camilladsp_version=camilla_ver,
        camilladsp_sha256=camilla_sha,
        sources=all_sources,
        preflight_notes=preflight_notes,
        presets=entries,
    )
    (out / "release-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    listen_path = out / "listen"
    listen_path.write_text(STANDALONE_LISTEN_SCRIPT, encoding="utf-8")
    os.chmod(listen_path, 0o755)

    default_src = all_sources[0]
    readme = (
        f"{cfg.project.name} — Standalone Listening Release\n"
        f"{'=' * (len(cfg.project.name) + 31)}\n\n"
        "ACTIVE-SPEAKER ELECTRICAL & ACOUSTIC SAFETY WARNING\n"
        "---------------------------------------------------\n"
        "Active multi-way loudspeakers connect power amplifiers directly to raw driver voice coils\n"
        "without passive protection capacitors. Misrouted channels, unfiltered full-range sweeps, or\n"
        "excessive DAC reference/gain settings can permanently destroy tweeters, midranges, or hearing.\n"
        "Always start with amplifiers OFF or volume muted, verify channel assignments with a multimeter\n"
        "and low-level pilot tones, and never bypass CamillaDSP while amplifiers are unmuted.\n\n"
        "Usage (zero external Python dependencies; runs on stock Python 3.9+):\n"
        f"  ./listen                       # Default source '{default_src}' (starts SILENT)\n"
        "  ./listen --source <name>       # Select configured input source\n"
        "  ./listen --info                # Print bundled version & verify preset files\n\n"
        f"Configured sources : {', '.join(all_sources)}\n"
        f"Playback backend   : {cfg.camilladsp.playback.backend} ({cfg.camilladsp.playback.device})\n"
        f"Built UTC          : {manifest['built_utc']}\n"
        f"CamillaDSP         : {manifest['camilladsp_version']}\n"
    )
    (out / "README.txt").write_text(readme, encoding="utf-8")

    symlink_installed = None
    if install_symlink is not None:
        sym = Path(install_symlink).expanduser()
        sym.parent.mkdir(parents=True, exist_ok=True)
        if sym.exists() or sym.is_symlink():
            if not sym.is_symlink():
                raise FileExistsError(f"Refusing to overwrite non-symlink file at {sym}")
            sym.unlink()
        sym.symlink_to(listen_path)
        symlink_installed = str(sym)

    manifest["release_dir"] = str(out)
    manifest["listen_script"] = str(listen_path)
    manifest["symlink_installed"] = symlink_installed
    return manifest
