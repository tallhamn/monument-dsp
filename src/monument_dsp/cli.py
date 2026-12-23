"""Unified command-line interface for `monument-dsp` (`python -m monument_dsp`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import (
    bundler,
    calibration,
    camilla,
    commission,
    config,
    indoor,
    outdoor,
    presets,
    report,
    switcher,
)


def _require_cfg(args: argparse.Namespace) -> config.SpeakerConfig:
    if not getattr(args, "config", None):
        raise SystemExit("ERROR: --config / -c <speaker.yaml> is required for this command.")
    return config.load_config(args.config)


def _cmd_validate(args: argparse.Namespace) -> int:
    cfg = _require_cfg(args)
    out = dict(
        valid=True,
        project=cfg.project.name,
        slug=cfg.project.slug,
        sample_rate=cfg.sample_rate,
        interface=cfg.hardware.interface.name,
        n_ways=cfg.n_ways,
        ways=[dict(id=w.id, role=w.role, enclosure=w.enclosure, L=w.output_left, R=w.output_right) for w in cfg.ways],
        phase_mode=cfg.crossover.phase_mode,
        taps=cfg.crossover.taps,
        seats=list(cfg.room.seats.all_seats),
        sources=list(cfg.camilladsp.sources.keys()),
        presets=[p.tag for p in cfg.camilladsp.presets.items],
    )
    print(json.dumps(out, indent=2))
    return 0


def _cmd_devices(_args: argparse.Namespace) -> int:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit("sounddevice is required for `devices`. Install with: pip install 'monument-dsp[live]'") from exc
    print(sd.query_devices())
    return 0


def _cmd_cal_info(args: argparse.Namespace) -> int:
    hz, db = calibration.load_calibration_curve(args.cal_file)
    print(
        json.dumps(
            dict(
                file=str(args.cal_file),
                points=int(len(hz)),
                min_hz=round(float(hz[0]), 2),
                max_hz=round(float(hz[-1]), 2),
                min_db=round(float(db.min()), 3),
                max_db=round(float(db.max()), 3),
            ),
            indent=2,
        )
    )
    return 0


def _cmd_commission(args: argparse.Namespace) -> int:
    cfg = _require_cfg(args)
    if args.comm_cmd == "loopback-check":
        res = commission.run_loopback_check(cfg, repeats=args.repeats, simulate=not args.live)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 2
    if args.comm_cmd == "voltmeter":
        if args.measured_vrms is not None:
            res = commission.infer_amp_gain_db(
                cfg, args.way, args.measured_vrms, main_db=args.main_db, tone_dbfs=args.tone_dbfs
            )
            print(json.dumps(res, indent=2))
            return 0
        wave = commission.voltmeter_tone(fs=cfg.sample_rate, freq_hz=args.freq_hz, peak_dbfs=args.tone_dbfs, seconds=args.seconds)
        out_ch = cfg.outputs_for_side(args.side)[args.way]
        commission.play_single_channel_live(cfg, wave, out_ch, confirmed=args.confirm)
        res = commission.expected_voltmeter_vrms(cfg, args.way, main_db=args.main_db, tone_dbfs=args.tone_dbfs)
        res["output_channel_1based"] = out_ch
        print(json.dumps(res, indent=2))
        return 0
    if args.comm_cmd == "cable-check":
        wave = commission.cable_pilot_wave(cfg, args.way, peak_dbfs=args.dbfs, seconds=args.seconds)
        out_ch = cfg.outputs_for_side(args.side)[args.way]
        commission.play_single_channel_live(cfg, wave, out_ch, confirmed=args.confirm)
        print(json.dumps(dict(played=True, side=args.side, way=args.way, output_channel_1based=out_ch), indent=2))
        return 0
    if args.comm_cmd == "spl-anchor":
        res = commission.run_spl_anchor(
            cfg,
            side=args.side,
            way_id=args.way,
            phone_spl_db=args.meter_spl_db,
            rms_dbfs=args.dbfs,
            seconds=args.seconds,
            live=args.confirm,
            out=args.out,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.comm_cmd == "build-fixed":
        res = commission.build_fixed_stage(cfg, args.out, taps=args.taps)
        print(json.dumps(res, indent=2))
        return 0
    raise SystemExit(f"Unknown commission command: {args.comm_cmd}")


def _cmd_outdoor(args: argparse.Namespace) -> int:
    cfg = _require_cfg(args)
    if args.out_cmd == "plan":
        route = outdoor.build_route(cfg)
        print(outdoor.format_plan(cfg, route))
        if args.route_svg:
            args.route_svg.parent.mkdir(parents=True, exist_ok=True)
            args.route_svg.write_text(report.generate_route_card_svg(cfg), encoding="utf-8")
            print(f"\nWrote route card SVG: {args.route_svg}")
        return 0
    if args.out_cmd == "simulate":
        res = outdoor.simulate_outdoor_pipeline(
            cfg, args.out, seed=args.seed, taps=args.taps, phase_mode=args.phase_mode
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.out_cmd == "live":
        sess = outdoor.run_outdoor_session(
            cfg,
            args.out,
            main_db=args.main_db,
            temperature_c=args.temp_c,
            only=args.only,
            confirm_scene=args.confirm,
            redo=args.redo,
            banks_dir=args.sum_banks,
        )
        print(json.dumps(dict(completed=len(sess["completed"]), mode=sess["mode"]), indent=2))
        return 0
    if args.out_cmd == "verify":
        res = outdoor.verify_outdoor_archive(cfg, args.session_dir, require_complete=not args.allow_partial)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 2
    if args.out_cmd == "design":
        res = outdoor.design_from_session(
            cfg,
            args.session_dir,
            args.out,
            listen_distance_m=args.listen_distance_m,
            listen_height_m=args.listen_height_m,
            phase_mode=args.phase_mode,
            taps=args.taps,
            subsonic_hz=args.subsonic_hz,
            subsonic_order=args.subsonic_order,
            cal_file=args.cal_file,
            windscreen_cal_file=args.windscreen_cal,
            allow_partial=args.allow_partial,
            ignore_distortion_limits=args.ignore_distortion_limits,
            camilla_bin=args.camilla,
        )
        print(json.dumps(dict(crossover=res["crossover"], olive=res["metrics"]["olive"], out=str(args.out)), indent=2))
        return 0
    if args.out_cmd == "report":
        res = report.generate_visual_report(
            cfg, args.session_dir, args.design_dir, listen_distance_m=args.listen_distance_m
        )
        print(json.dumps(res, indent=2))
        return 0
    raise SystemExit(f"Unknown outdoor command: {args.out_cmd}")


def _cmd_indoor(args: argparse.Namespace) -> int:
    cfg = _require_cfg(args)
    if args.in_cmd == "w-cal":
        res = indoor.run_windscreen_cal(
            cfg, args.out, stage=args.stage, repeats=args.repeats, main_db=args.main_db, confirm=args.confirm
        )
        print(json.dumps(res.get("fit") or dict(stages=list(res["stages"].keys())), indent=2))
        return 0
    if args.in_cmd == "center-ways":
        res = indoor.run_center_ways_check(
            cfg,
            args.out,
            side_mode=args.side,
            repeats=args.repeats,
            main_db=args.main_db,
            level_offset_db=args.level_offset_db,
            confirm=args.confirm,
        )
        print(json.dumps(dict(sides=res["sides"]), indent=2))
        return 0
    if args.in_cmd == "live":
        res = indoor.run_indoor_capture(
            cfg,
            args.out,
            args.banks,
            repeats=args.repeats,
            main_db=args.main_db,
            only_seat=args.only,
            confirm_seat=args.confirm,
            redo_seat=args.redo,
            side_mode=args.side,
        )
        print(json.dumps(dict(completed=list(res["completed"].keys())), indent=2))
        return 0
    if args.in_cmd == "verify-center":
        res = indoor.verify_assembled_center(
            cfg, args.center_ways, args.indoor_session, banks_dir=args.banks, seat=args.seat
        )
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 2
    if args.in_cmd == "room-eq":
        res = indoor.fit_room_from_session(
            cfg,
            args.session_dir,
            args.out,
            banks_dir=args.banks,
            include_boundary_eq=None if args.boundary_eq is None else args.boundary_eq,
            cal_file=args.cal_file,
            require_independent_test=args.require_independent_test,
        )
        print(
            json.dumps(
                dict(
                    independent_test_passed=res["independent_test_passed"],
                    independent_test_issues=res["independent_test_issues"],
                    out=str(args.out / "room-solution.json"),
                ),
                indent=2,
            )
        )
        return 0
    raise SystemExit(f"Unknown indoor command: {args.in_cmd}")


def _cmd_presets(args: argparse.Namespace) -> int:
    cfg = _require_cfg(args)
    if args.pre_cmd == "build":
        res = presets.build_presets(
            cfg,
            crossover_dir=args.crossover,
            build_root=args.build_root,
            outdoor_session=args.outdoor,
            indoor_dir=args.indoor,
            windscreen_cal=args.windscreen_cal,
            manifest_out=args.manifest_out,
            camilla_bin=args.camilla,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.pre_cmd == "export":
        res = camilla.export_live_playback(
            cfg,
            args.banks_dir,
            args.out,
            room_solution_path=args.room_solution,
            source_name=args.source,
            extra_trim_db=args.extra_trim_db,
            capture_samplerate=args.capture_samplerate,
            camilla_bin=args.camilla,
            allow_unvalidated_room_eq=args.allow_unvalidated_room_eq,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.pre_cmd == "release":
        res = bundler.build_standalone_release(
            cfg,
            args.out,
            build_root=args.build_root,
            camilla_bin=args.camilla,
            install_symlink=args.install_symlink,
            check_camilla=not args.no_check,
        )
        print(json.dumps(res, indent=2))
        return 0
    raise SystemExit(f"Unknown presets command: {args.pre_cmd}")


def _cmd_listen(args: argparse.Namespace) -> int:
    cfg = _require_cfg(args)
    return switcher.run_switcher(
        cfg,
        source_name=args.source,
        start_preset=args.start,
        build_root=args.build_root,
        camilla_bin=args.camilla,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="monument-dsp",
        description="MOM Studios — Config-driven N-way Speaker Spinorama, Crossover, Room EQ & CamillaDSP Pipeline",
    )
    p.add_argument("-c", "--config", type=Path, help="Path to validated speaker.yaml")
    subs = p.add_subparsers(dest="cmd", required=True)

    subs.add_parser("validate", help="Validate speaker.yaml and print summary")
    subs.add_parser("devices", help="List available PortAudio/sounddevice audio interfaces")

    ci = subs.add_parser("cal-info", help="Inspect a microphone or windscreen calibration file")
    ci.add_argument("cal_file", type=Path)

    # commission
    cm = subs.add_parser("commission", help="Electrical safety commissioning & hardware verification")
    cm_s = cm.add_subparsers(dest="comm_cmd", required=True)
    lb = cm_s.add_parser("loopback-check", help="Verify loopback latency stability and SNR")
    lb.add_argument("--repeats", type=int, default=3)
    lb.add_argument("--live", action="store_true", help="Run on live audio interface (default: simulation)")

    vm = cm_s.add_parser("voltmeter", help="Play voltmeter sine tone or infer amp gain from measured Vrms")
    vm.add_argument("--side", choices=("left", "right"), default="right")
    vm.add_argument("--way", default="W")
    vm.add_argument("--freq-hz", type=float, default=100.0)
    vm.add_argument("--tone-dbfs", type=float, default=-20.0)
    vm.add_argument("--seconds", type=float, default=4.0)
    vm.add_argument("--main-db", type=float, default=-24.0)
    vm.add_argument("--measured-vrms", type=float, default=None)
    vm.add_argument("--confirm", action="store_true")

    cc = cm_s.add_parser("cable-check", help="Play band-limited pilot burst on a single (side, way) channel")
    cc.add_argument("--side", choices=("left", "right"), required=True)
    cc.add_argument("--way", required=True)
    cc.add_argument("--dbfs", type=float, default=-30.0)
    cc.add_argument("--seconds", type=float, default=2.0)
    cc.add_argument("--confirm", action="store_true")

    sp = cm_s.add_parser("spl-anchor", help="Record calibrated band-limited pink noise SPL anchor")
    sp.add_argument("out", type=Path)
    sp.add_argument("--side", choices=("left", "right"), default="right")
    sp.add_argument("--way", required=True)
    sp.add_argument("--meter-spl-db", type=float, required=True)
    sp.add_argument("--dbfs", type=float, default=-24.0)
    sp.add_argument("--seconds", type=float, default=5.0)
    sp.add_argument("--confirm", action="store_true")

    bf = cm_s.add_parser("build-fixed", help="Build protective fixed-stage high-pass FIRs for safe hardware checks")
    bf.add_argument("out", type=Path)
    bf.add_argument("--taps", type=int, default=4097)

    # outdoor
    od = subs.add_parser("outdoor", help="Outdoor Spinorama capture, verification, crossover design & reporting")
    od_s = od.add_subparsers(dest="out_cmd", required=True)
    pl = od_s.add_parser("plan", help="Print outdoor route & time budget (and optional SVG route card)")
    pl.add_argument("--route-svg", type=Path, default=None)

    sm = od_s.add_parser("simulate", help="Run full offline synthetic outdoor capture + crossover design")
    sm.add_argument("out", type=Path)
    sm.add_argument("--seed", type=int, default=7)
    sm.add_argument("--taps", type=int, default=None)
    sm.add_argument("--phase-mode", choices=("mixed", "linear", "minimum"), default=None)

    lv = od_s.add_parser("live", help="Run resumable live outdoor Spinorama capture")
    lv.add_argument("out", type=Path)
    lv.add_argument("--main-db", type=float, default=None)
    lv.add_argument("--temp-c", type=float, default=None)
    lv.add_argument("--only", default=None)
    lv.add_argument("--confirm", default=None)
    lv.add_argument("--redo", default=None)
    lv.add_argument("--sum-banks", type=Path, default=None)

    vr = od_s.add_parser("verify", help="Verify outdoor session archive SHA-256 digests & completeness")
    vr.add_argument("session_dir", type=Path)
    vr.add_argument("--allow-partial", action="store_true")

    ds = od_s.add_parser("design", help="Optimize & export N-way crossover FIR bundle from outdoor session")
    ds.add_argument("session_dir", type=Path)
    ds.add_argument("out", type=Path)
    ds.add_argument("--listen-distance-m", type=float, default=None)
    ds.add_argument("--listen-height-m", type=float, default=None)
    ds.add_argument("--phase-mode", choices=("mixed", "linear", "minimum"), default=None)
    ds.add_argument("--taps", type=int, default=None)
    ds.add_argument("--subsonic-hz", type=float, default=None)
    ds.add_argument("--subsonic-order", type=int, default=None)
    ds.add_argument("--cal-file", type=Path, default=None)
    ds.add_argument("--windscreen-cal", type=Path, default=None)
    ds.add_argument("--allow-partial", action="store_true")
    ds.add_argument("--ignore-distortion-limits", action="store_true")
    ds.add_argument("--camilla", type=Path, default=None)

    rp = od_s.add_parser("report", help="Generate pure-SVG & HTML Spinorama + Directivity report")
    rp.add_argument("session_dir", type=Path)
    rp.add_argument("design_dir", type=Path)
    rp.add_argument("--listen-distance-m", type=float, default=None)

    # indoor
    ind = subs.add_parser("indoor", help="Indoor windscreen cal, center-ways, multi-seat capture & MIMO room EQ")
    ind_s = ind.add_subparsers(dest="in_cmd", required=True)
    wc = ind_s.add_parser("w-cal", help="Stationary 1 m foam windscreen ON vs OFF calibration")
    wc.add_argument("out", type=Path)
    wc.add_argument("--stage", choices=("on", "off", "both"), default="both")
    wc.add_argument("--main-db", type=float, default=None)
    wc.add_argument("--repeats", type=int, default=2)
    wc.add_argument("--confirm", action="store_true")

    cw = ind_s.add_parser("center-ways", help="Per-way indoor capture at primary listening seat")
    cw.add_argument("out", type=Path)
    cw.add_argument("--side", choices=("both", "left", "right"), default="both")
    cw.add_argument("--main-db", type=float, default=None)
    cw.add_argument("--level-offset-db", type=float, default=-6.0)
    cw.add_argument("--repeats", type=int, default=2)
    cw.add_argument("--confirm", action="store_true")

    il = ind_s.add_parser("live", help="Resumable multi-seat indoor capture through crossover FIRs")
    il.add_argument("out", type=Path)
    il.add_argument("--banks", type=Path, required=True)
    il.add_argument("--main-db", type=float, default=None)
    il.add_argument("--repeats", type=int, default=2)
    il.add_argument("--only", default=None)
    il.add_argument("--confirm", default=None)
    il.add_argument("--redo", default=None)
    il.add_argument("--side", choices=("both", "left", "right"), default="both")

    vc = ind_s.add_parser("verify-center", help="Verify assembled N-way response against per-way center capture")
    vc.add_argument("center_ways", type=Path)
    vc.add_argument("indoor_session", type=Path)
    vc.add_argument("--banks", type=Path, default=None)
    vc.add_argument("--seat", default=None)

    rq = ind_s.add_parser("room-eq", help="Fit MIMO bass all-pass + cuts & boundary cuts from indoor session")
    rq.add_argument("session_dir", type=Path)
    rq.add_argument("out", type=Path)
    rq.add_argument("--banks", type=Path, default=None)
    rq.add_argument("--cal-file", type=Path, default=None)
    rq.add_argument("--no-boundary-eq", dest="boundary_eq", action="store_false", default=None)
    rq.add_argument("--require-independent-test", action="store_true")

    # presets
    pr = subs.add_parser("presets", help="Build presets, export CamillaDSP configs & bundle standalone releases")
    pr_s = pr.add_subparsers(dest="pre_cmd", required=True)
    pb = pr_s.add_parser("build", help="Build all configured loudness-matched presets & live CamillaDSP bundles")
    pb.add_argument("--crossover", type=Path, required=True)
    pb.add_argument("--build-root", type=Path, default=Path("build"))
    pb.add_argument("--outdoor", type=Path, default=None)
    pb.add_argument("--indoor", type=Path, default=None)
    pb.add_argument("--windscreen-cal", type=Path, default=None)
    pb.add_argument("--manifest-out", type=Path, default=None)
    pb.add_argument("--camilla", type=Path, default=None)

    pe = pr_s.add_parser("export", help="Export a single verified CamillaDSP live playback bundle")
    pe.add_argument("banks_dir", type=Path)
    pe.add_argument("out", type=Path)
    pe.add_argument("--room-solution", type=Path, default=None)
    pe.add_argument("--source", default=None)
    pe.add_argument("--extra-trim-db", type=float, default=0.0)
    pe.add_argument("--capture-samplerate", type=int, default=None)
    pe.add_argument("--camilla", type=Path, default=None)
    pe.add_argument("--allow-unvalidated-room-eq", action="store_true")

    pl_r = pr_s.add_parser("release", help="Package a zero-venv standalone listening release directory")
    pl_r.add_argument("--out", type=Path, required=True)
    pl_r.add_argument("--build-root", type=Path, default=Path("build"))
    pl_r.add_argument("--camilla", type=Path, default=None)
    pl_r.add_argument("--install-symlink", type=Path, default=None)
    pl_r.add_argument("--no-check", action="store_true")

    # listen
    ls_p = subs.add_parser("listen", help="Interactive 1-key live CamillaDSP preset switcher (starts silent)")
    ls_p.add_argument("--source", default=None)
    ls_p.add_argument("--start", default=None)
    ls_p.add_argument("--build-root", type=Path, default=Path("build"))
    ls_p.add_argument("--camilla", type=Path, default=None)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "validate": _cmd_validate,
        "devices": _cmd_devices,
        "cal-info": _cmd_cal_info,
        "commission": _cmd_commission,
        "outdoor": _cmd_outdoor,
        "indoor": _cmd_indoor,
        "presets": _cmd_presets,
        "listen": _cmd_listen,
    }
    try:
        return dispatch[args.cmd](args)
    except (config.ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
