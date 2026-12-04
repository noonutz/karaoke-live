"""Command line entry point."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import __version__, audio_io, realtime
from . import transpose
from .engines import ENGINES, create_engine
from .engines.demucs_ml import require_demucs
from .errors import SetupProblem, UnreadableInput
from .keydetect import NOTE_NAMES, detect_key, transpose_key
from .prerender import kill_separations, run_demucs
from .range import Profile, estimate_range, fit_song, midi_to_name, name_to_midi
from .realtime import LiveRouter, format_devices, list_devices

DEFAULT_SR = 48000

#: A stop request repeated this long after the first one ends the process at once.
_FORCE_STOP_S = 5.0


@contextlib.contextmanager
def _stoppable() -> Iterator[None]:
    """Ctrl-C, SIGTERM and a closed terminal all stop a command the same way.

    The first one raises `KeyboardInterrupt`. Repeats are ignored, so they cannot
    cut the cleanup short or end in a traceback; only one sent `_FORCE_STOP_S`
    later forces the process out. A signal that is already ignored or handled
    (``nohup``, a background job) is left alone.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    first: list[float] = []

    def stop(_signum, _frame) -> None:
        if not first:
            first.append(time.monotonic())
            raise KeyboardInterrupt
        if time.monotonic() - first[0] >= _FORCE_STOP_S:
            kill_separations()
            os._exit(130)

    replaced = {}
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)  # Windows has no SIGHUP
        if number is not None and signal.getsignal(number) in (
                signal.SIG_DFL, signal.default_int_handler):
            replaced[number] = signal.signal(number, stop)
    try:
        yield
    finally:
        if not first:  # once stopping, stay deaf until the process is gone
            for number, handler in replaced.items():
                signal.signal(number, handler)


def _say(text: str, stream=None) -> None:
    """Print a closing message; the terminal may already be gone."""
    with contextlib.suppress(OSError):
        print(text, file=stream or sys.stdout, flush=True)


def _level(value: str) -> float:
    level = float(value)
    if level > 1.0:
        level /= 100.0
    if not 0.0 <= level <= 1.0:
        raise argparse.ArgumentTypeError("vocal level is 0-100 (%) or 0.0-1.0")
    return level


def _transpose_arg(value: str) -> int | str:
    """``--transpose``: a whole number of semitones, or ``auto``."""
    if value.strip().lower() == "auto":
        return "auto"
    try:
        return transpose.check_semitones(int(value))
    except ValueError:
        low, high = transpose.CLI_RANGE
        raise argparse.ArgumentTypeError(
            f"ต้องเป็นจำนวนเต็ม {low} ถึง +{high} หรือ auto (ได้ {value!r})")


def _saved_profile() -> Profile | None:
    """The range profile for ``--transpose auto``; explains when there is none."""
    profile = Profile.load()
    if profile is None:
        print('error: --transpose auto ต้องรู้ช่วงเสียงของคุณก่อน — '
              'ใช้ karaokelive range --set "A2:C5" '
              'หรือ karaokelive range --record 15', file=sys.stderr)
    return profile


def _key_change(key, semitones: int) -> str:
    """e.g. ``A minor → G minor (-2)`` for a `KeyResult`."""
    tonic, camelot = transpose_key(key.key, key.mode, semitones)
    return (f"{key.key} {key.mode} → {tonic} {key.mode} ({semitones:+d}, "
            f"Camelot {camelot})")


def _quote(text: str) -> str:
    """`text` quoted for the shell the user is likely to paste it into."""
    if os.name == "nt":
        return subprocess.list2cmdline([text])
    return shlex.quote(text)


def _auto_shift(data: np.ndarray, sample_rate: int,
                profile: Profile) -> int | None:
    """Shift advised for this audio, or `None` when no range can be measured."""
    try:
        song = estimate_range(data, sample_rate)
    except ValueError:
        return None
    fit = fit_song(song.low_midi, song.high_midi, profile)
    print(f"ช่วงเสียงเพลง: {song.notes} — {fit.message}")
    low, high = transpose.CLI_RANGE
    return max(low, min(high, int(fit.shift)))


def _engine(args, sample_rate: int):
    extra: dict = {}
    if args.engine == "center":
        extra = {"bass_hz": args.bass_hz, "mono_guard": not args.no_mono_guard}
    elif args.engine == "channel":
        extra = {"side": args.side}
    elif args.engine == "demucs":
        require_demucs()  # before any audio device or stream is opened
        extra = {"chunk_s": args.chunk_s, "overlap_s": args.overlap_s}
    return create_engine(args.engine, sample_rate, args.vocal_level, **extra)


def cmd_devices(_args) -> int:
    try:
        rows = list_devices()
    except Exception as exc:
        print(f"error: แสดงอุปกรณ์เสียงไม่ได้ — {exc}", file=sys.stderr)
        return 1
    print(format_devices(rows))
    return 0


def cmd_file(args) -> int:
    profile = None
    if args.transpose == "auto":
        profile = _saved_profile()
        if profile is None:
            return 2
    if (args.transpose != 0 and args.method == "rubberband"
            and not transpose.has_rubberband()):
        print("error: ffmpeg ตัวนี้ไม่มี filter rubberband — ใช้ --method hybrid",
              file=sys.stderr)
        return 2
    info = audio_io.probe(args.input)
    if info.channels == 1 and args.engine == "center":
        print("warning: the source is mono -- center removal needs stereo; "
              "use --engine channel or a stereo source", file=sys.stderr)
    sample_rate = args.samplerate or max(DEFAULT_SR, info.sample_rate or DEFAULT_SR)
    print(f"loading {args.input} ({info.duration_s:.1f}s, {info.sample_rate} Hz, "
          f"{info.channels} ch) -> {sample_rate} Hz stereo")
    data = audio_io.load(args.input, sample_rate)
    semitones = args.transpose
    if semitones == "auto":
        semitones = _auto_shift(data, sample_rate, profile)
        if semitones is None:
            print("error: ประเมินช่วงเสียงเพลงไม่ได้ (เสียงร้องน้อยเกินไป) — "
                  "ระบุเอง เช่น --transpose -2", file=sys.stderr)
            return 1
    engine = _engine(args, sample_rate)
    block = 8192
    chunks = []
    total = len(data)
    last_tenth = -1
    for start in range(0, total, block):
        chunks.append(engine.process(data[start:start + block]))
        done = min(start + block, total)
        tenth = int(done / max(1, total) * 10)
        if tenth != last_tenth:
            last_tenth = tenth
            print(f"\r{done / sample_rate:6.1f}s / {total / sample_rate:.1f}s",
                  end="", file=sys.stderr, flush=True)
    tail = engine.flush()
    print(file=sys.stderr)
    out = np.concatenate(chunks + ([tail] if len(tail) else []), axis=0)
    if engine.latency_frames:
        out = out[engine.latency_frames:engine.latency_frames + total]
    out = np.ascontiguousarray(out[:total] if len(out) >= total
                               else np.pad(out, ((0, total - len(out)), (0, 0))))
    if semitones:
        # Vocals are cut first: the engines work on the song as recorded.
        try:
            shifted = transpose.shift(out, sample_rate, semitones,
                                      method=args.method)
        except (ValueError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        out = shifted.samples
        print(f"เลื่อนคีย์: {_key_change(detect_key(data, sample_rate), semitones)}"
              f" วิธี {shifted.method}")
    elif args.transpose == "auto":
        print("ไม่ต้องเลื่อนคีย์")
    audio_io.save(args.output, out, sample_rate)
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    print(f"wrote {args.output}  ({total / sample_rate:.1f}s, peak {peak:.3f})")
    return 0


def cmd_live(args) -> int:
    sample_rate = args.samplerate or DEFAULT_SR
    engine = _engine(args, sample_rate)
    router = LiveRouter(engine, args.capture, args.output, sample_rate,
                        args.blocksize)
    print("Ctrl-C to stop")
    try:
        router.run(seconds=args.seconds)
    except Exception as exc:  # missing library, busy or unplugged device
        print(f"error: เล่นสดไม่ได้ — {exc}", file=sys.stderr)
        return 1
    return 0


def _chroma_bar(chroma: np.ndarray) -> str:
    """One-line chroma readout: 'C 12% ▏ D 3% ...' with a proportional block."""
    blocks = (" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█")
    parts = []
    peak = float(np.max(chroma)) if len(chroma) else 0.0
    for name, value in zip(NOTE_NAMES, chroma):
        level = int(round(8 * float(value) / peak)) if peak > 0 else 0
        parts.append(f"{name:>2} {float(value) * 100:3.0f}% {blocks[level]}")
    return "chroma: " + " ".join(parts)


def cmd_key(args) -> int:
    from .keydetect import KeyResult

    info = audio_io.probe(args.input)
    sample_rate = info.sample_rate or DEFAULT_SR
    data = audio_io.load(args.input, sample_rate)
    result: KeyResult = detect_key(data, sample_rate)
    if args.json:
        payload = asdict(result)
        payload["chroma"] = [float(v) for v in result.chroma]
        print(json.dumps(payload, indent=2))
        return 0
    print(f"เพลงนี้อยู่ key: {result.key} {result.mode}   "
          f"(Camelot {result.camelot})")
    print(f"ความมั่นใจ: {result.confidence * 100:.0f}%")
    alts = ", ".join(f"{label} (คะแนน {score:.2f})"
                     for label, score in result.alternatives)
    print(f"รองลงมา: {alts}")
    if result.confidence < 0.5:
        print("หมายเหตุ: ข้อมูลเสียงยังน้อย major/minor อาจสลับกันได้")
    print(_chroma_bar(result.chroma))
    profile = Profile.load()
    if profile is not None:
        try:
            song = estimate_range(data, sample_rate)
        except ValueError:
            print("ประเมินช่วงเสียงเพลงไม่ได้ (เสียงร้องน้อยเกินไป)")
        else:
            fit = fit_song(song.low_midi, song.high_midi, profile)
            print(f"ช่วงเสียงเพลง: {song.notes} "
                  f"(กว้าง {song.semitones():.1f} semitone) — {fit.message}")
            low, high = transpose.CLI_RANGE
            shift = max(low, min(high, int(fit.shift)))
            if shift:
                source = Path(args.input)
                target = source.with_name(f"{source.stem}_key{shift:+d}.wav")
                print(f"คีย์หลังเลื่อน: {_key_change(result, shift)}")
                print("ตัดเสียงร้องพร้อมเลื่อนคีย์: karaokelive file "
                      f"{_quote(str(source))} {_quote(str(target))} "
                      f"--transpose {shift}")
                print("หรือใส่คิว: karaokelive queue add "
                      f"{_quote(str(source))} --transpose {shift}")
    return 0


def _parse_range_arg(text: str) -> tuple[float, float]:
    """Parse ``LOW:HIGH`` note names (``A2:C5``) into MIDI, low first."""
    parts = str(text).split(":")
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise argparse.ArgumentTypeError(
            'รูปแบบช่วงเสียงต้องเป็น "LOW:HIGH" เช่น A2:C5')
    try:
        low = name_to_midi(parts[0].strip())
        high = name_to_midi(parts[1].strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return (min(low, high), max(low, high))


def cmd_range(args) -> int:
    """Manage the singer's vocal-range profile."""
    if args.set is not None:
        low, high = _parse_range_arg(args.set)
        Profile(low=low, high=high).save()
        print(f"บันทึกช่วงเสียง: {midi_to_name(low)}-{midi_to_name(high)} "
              f"(กว้าง {high - low:.0f} semitone)")
        return 0
    if args.show:
        profile = Profile.load()
        if profile is None:
            print("ยังไม่ได้ตั้งช่วงเสียง (karaokelive range --set \"A2:C5\")")
            return 0
        print(f"ช่วงเสียงของคุณ: {midi_to_name(profile.low)}-"
              f"{midi_to_name(profile.high)} "
              f"(กว้าง {profile.high - profile.low:.0f} semitone)")
        return 0
    if args.from_file is not None:
        info = audio_io.probe(args.from_file)
        sample_rate = info.sample_rate or DEFAULT_SR
        data = audio_io.load(args.from_file, sample_rate)
        try:
            song = estimate_range(data, sample_rate)
        except ValueError:
            print("ประเมินช่วงเสียงไม่ได้: เสียงร้องน้อยเกินไป "
                  "(voiced ต่ำกว่า 5%) — ลองไฟล์ที่มีเสียงร้องชัดกว่านี้",
                  file=sys.stderr)
            return 1
        Profile(low=song.low_midi, high=song.high_midi).save()
        print(f"บันทึกช่วงเสียง: {song.notes} "
              f"(กว้าง {song.semitones():.1f} semitone, "
              f"voiced {song.voiced_ratio * 100:.0f}%)")
        return 0
    if args.record is not None:
        seconds = float(args.record)
        if seconds <= 0:
            print("error: ระยะเวลาอัดเสียงต้องมากกว่า 0 วินาที",
                  file=sys.stderr)
            return 2
        try:
            sd = realtime._sd()
        except SetupProblem as exc:
            print(f"อัดเสียงไม่ได้: {exc}\n"
                  "หรือใช้ karaokelive range --from-file <audio> แทน",
                  file=sys.stderr)
            return 1
        try:
            frames = int(seconds * DEFAULT_SR)
            print(f"กำลังอัดเสียง {seconds:.0f} วินาที... ร้องได้เลย")
            rec = sd.rec(frames, samplerate=DEFAULT_SR, channels=1,
                         dtype="float32", blocking=True)
        except Exception:
            print("อัดเสียงไม่ได้: ไม่มีอุปกรณ์รับเสียง — "
                  "ใช้ karaokelive range --from-file <audio> แทน",
                  file=sys.stderr)
            return 1
        try:
            song = estimate_range(np.asarray(rec).reshape(-1), DEFAULT_SR)
        except ValueError:
            print("ประเมินช่วงเสียงไม่ได้: เสียงร้องน้อยเกินไป "
                  "(voiced ต่ำกว่า 5%) — ลองไฟล์ที่มีเสียงร้องชัดกว่านี้",
                  file=sys.stderr)
            return 1
        Profile(low=song.low_midi, high=song.high_midi).save()
        print(f"บันทึกช่วงเสียง: {song.notes} "
              f"(กว้าง {song.semitones():.1f} semitone, "
              f"voiced {song.voiced_ratio * 100:.0f}%)")
        return 0
    print('กรุณาระบุ --from-file <audio>, --set "A2:C5", --show '
          'หรือ --record <วินาที>')
    return 2


def cmd_prerender(args) -> int:
    """Offline separation with the demucs CLI; the best-quality option."""
    audio_io.probe(args.input)  # refuse a bad file before demucs does, loudly
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    cmd = [python, "-m", "demucs.separate", "--two-stems", "vocals",
           "-n", args.model, "-o", str(outdir), str(args.input)]
    print(" ".join(cmd), flush=True)
    done = run_demucs(cmd, capture=False)
    if done.returncode != 0:
        print(f"error: demucs แยกเสียงไม่สำเร็จ (exit {done.returncode}) "
              "ดูข้อความด้านบน", file=sys.stderr)
        return 1
    stems = sorted(outdir.rglob("no_vocals.*"))
    if stems:
        print(f"\ninstrumental: {stems[0]}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="karaokelive",
        description="Reduce lead vocals from any audio, live or offline.",
    )
    parser.add_argument("--version", action="version",
                        version=f"karaokelive {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("devices", help="list audio devices").set_defaults(func=cmd_devices)

    def add_engine_options(p):
        p.add_argument("--engine", choices=ENGINES, default="center",
                       help="center = phase cancel (no deps, no latency); "
                            "channel = take one channel (multiplex sources); "
                            "demucs = ML separation (needs torch)")
        p.add_argument("--vocal-level", type=_level, default=0.85,
                       help="how much vocal to remove: 0-100 (default 85)")
        p.add_argument("--samplerate", type=int, default=None)
        p.add_argument("--bass-hz", type=float, default=140.0,
                       help="centre content below this stays (center engine)")
        p.add_argument("--no-mono-guard", action="store_true",
                       help="allow 100%% removal, which cancels in mono downmix")
        p.add_argument("--side", choices=("left", "right"), default="right",
                       help="instrumental channel for --engine channel")
        p.add_argument("--chunk-s", type=float, default=2.5,
                       help="ML chunk length (demucs engine)")
        p.add_argument("--overlap-s", type=float, default=0.5,
                       help="ML latency / context (demucs engine)")

    p_file = sub.add_parser("file", help="process a file offline")
    p_file.add_argument("input")
    p_file.add_argument("output")
    add_engine_options(p_file)
    p_file.add_argument("--transpose", type=_transpose_arg, default=0,
                        metavar="N|auto",
                        help="shift the key by N semitones (-12..+12), or auto "
                             "to fit your saved vocal range")
    p_file.add_argument("--method", choices=transpose.METHODS,
                        default=transpose.DEFAULT_METHOD,
                        help="how to shift the key (default: hybrid; rubberband "
                             "needs an ffmpeg built with it)")
    p_file.set_defaults(func=cmd_file)

    p_live = sub.add_parser("live", help="process system audio in real time")
    p_live.add_argument("--capture", required=True,
                        help='capture device name, e.g. "BlackHole 2ch"')
    p_live.add_argument("--output", required=True,
                        help='playback device name, e.g. "MacBook Pro Speakers"')
    p_live.add_argument("--blocksize", type=int, default=512)
    p_live.add_argument("--seconds", type=float, default=None,
                        help="stop after N seconds (default: run until Ctrl-C)")
    add_engine_options(p_live)
    p_live.set_defaults(func=cmd_live)

    p_key = sub.add_parser("key", help="detect the musical key of a file")
    p_key.add_argument("input")
    p_key.add_argument("--json", action="store_true",
                       help="print the full result as JSON")
    p_key.set_defaults(func=cmd_key)

    p_range = sub.add_parser("range", help="manage your vocal-range profile")
    p_range.add_argument("--from-file", default=None, metavar="AUDIO",
                         help="estimate and save the profile from an audio file")
    p_range.add_argument("--set", default=None, metavar='"LOW:HIGH"',
                         help='save a manual profile, e.g. --set "A2:C5"')
    p_range.add_argument("--show", action="store_true",
                         help="print the saved profile")
    p_range.add_argument("--record", default=None, metavar="SECONDS", type=float,
                         help="record N seconds from the default input device")
    p_range.set_defaults(func=cmd_range)

    p_pre = sub.add_parser("prerender",
                           help="offline 2-stem separation with the demucs CLI")
    p_pre.add_argument("input")
    p_pre.add_argument("outdir", nargs="?", default="stems")
    p_pre.add_argument("--model", default="htdemucs")
    p_pre.set_defaults(func=cmd_prerender)

    p_ui = sub.add_parser("ui", help="serve the local web control panel")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--allow-host", action="append", default=[],
                      metavar="NAME",
                      help="with --host: also answer to this machine name, "
                           "such as studio.local (repeat for more)")
    p_ui.add_argument("--demo", action="store_true",
                      help="try the panel with made-up songs and signal; "
                           "needs no audio device and leaves your queue alone")
    p_ui.set_defaults(func=cmd_ui)

    p_doctor = sub.add_parser(
        "doctor", help="check this installation step by step and write a report")
    p_doctor.add_argument("--auto", action="store_true",
                          help="skip the steps that need a person")
    p_doctor.add_argument("--with-ml", action="store_true",
                          help="also separate a song with demucs (downloads weights)")
    p_doctor.add_argument("--out", default=".", metavar="DIR",
                          help="where to create the report folder (default: here)")
    p_doctor.set_defaults(func=cmd_doctor)

    p_queue = sub.add_parser("queue", help="pre-render queue of songs to separate")
    qsub = p_queue.add_subparsers(dest="queue_command", required=True)

    p_add = qsub.add_parser("add", help="add songs to the queue")
    p_add.add_argument("source", nargs="+")
    p_add.add_argument("--title", default=None)
    p_add.add_argument("--transpose", type=_transpose_arg, default=0,
                       metavar="N|auto",
                       help="key shift to render after separation "
                            "(-12..+12, or auto from your vocal range)")
    p_add.set_defaults(func=cmd_queue_add)

    qsub.add_parser("list", help="list queued songs").set_defaults(
        func=cmd_queue_list)

    p_remove = qsub.add_parser("remove", help="remove a song from the queue")
    p_remove.add_argument("id")
    p_remove.set_defaults(func=cmd_queue_remove)

    p_clear = qsub.add_parser("clear", help="drop queued songs")
    p_clear.add_argument("--status",
                         choices=("pending", "rendering", "ready", "failed"),
                         default=None,
                         help="clear only this status (default: everything)")
    p_clear.set_defaults(func=cmd_queue_clear)

    p_run = qsub.add_parser("run", help="separate everything queued")
    p_run.add_argument("--outdir", default=None)
    p_run.add_argument("--model", default="htdemucs")
    p_run.set_defaults(func=cmd_queue_run)
    return parser


def cmd_doctor(args) -> int:
    from .doctor import run_doctor

    try:
        return run_doctor(args.out, auto=args.auto, with_ml=args.with_ml)
    except KeyboardInterrupt:
        print("\nหยุดการตรวจแล้ว")
        return 130


def cmd_ui(args) -> int:
    from .ui import ControlPanel

    panel = ControlPanel(port=args.port, host=args.host, demo=args.demo,
                         allow_hosts=args.allow_host)
    print(f"เปิดแผงควบคุมที่ http://{args.host}:{args.port} "
          f"กด Ctrl-C เพื่อหยุด", flush=True)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        _say("เครื่องอื่นให้เปิดแผงด้วยเลข IP ของเครื่องนี้ "
             "ถ้าจะเปิดด้วยชื่อเครื่อง ให้เพิ่ม --allow-host ชื่อเครื่อง")
    if args.demo:
        _say("โหมดทดลอง: เพลงและสัญญาณเป็นของสมมติ ไม่แตะคิวจริงของคุณ")
    code = 0
    try:
        panel.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        _say(f"error: เปิดแผงควบคุมที่พอร์ต {args.port} ไม่ได้ — {exc}",
             sys.stderr)
        code = 1
    finally:
        _say("\nกำลังหยุดแผงควบคุม ...")
        if panel.rendering_shifts:
            # The demo queue is thrown away, so nothing is picked up later.
            later = "" if args.demo else " (จะทำต่อเมื่อเปิดแผงครั้งหน้า)"
            _say("ยกเลิกการเลื่อนคีย์ที่ยังไม่เสร็จ" + later)
        panel.shutdown()
    _say("หยุดแผงควบคุมแล้ว")
    return code


QUEUE_STATUS_TH = {
    "pending": "รอคิว",
    "rendering": "กำลังแยก",
    "ready": "พร้อม",
    "failed": "ผิดพลาด",
}


def _fmt_duration(seconds) -> str:
    if seconds is None:
        return "-"
    try:
        total = int(float(seconds))
    except (TypeError, ValueError):
        return "-"
    if total < 0:
        return "-"
    return f"{total // 60}:{total % 60:02d}"


def _wish(item) -> str:
    """The key wish of a queued item, for one-line listings."""
    if item.auto_fit:
        return (f" คีย์อัตโนมัติ ({item.transpose:+d})" if item.transpose
                else " คีย์อัตโนมัติ")
    return f" คีย์ {item.transpose:+d}" if item.transpose else ""


def cmd_queue_add(args) -> int:
    from .setlist import Setlist

    if args.title is not None and len(args.source) > 1:
        print("error: --title ใช้ได้เมื่อเพิ่มทีละไฟล์เท่านั้น",
              file=sys.stderr)
        return 2
    auto = args.transpose == "auto"
    if auto and _saved_profile() is None:
        return 2
    shift = 0 if auto else args.transpose
    sl = Setlist()
    failed = 0
    for source in args.source:
        title = args.title if len(args.source) == 1 else None
        try:
            item = sl.add(source, title=title, transpose=shift, auto_fit=auto)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            failed = 1
            continue
        print(f"เพิ่มเข้าคิว: {item.title} ({item.id}){_wish(item)}")
    return failed


def cmd_queue_list(_args) -> int:
    from .setlist import Setlist

    sl = Setlist()
    if sl.load_error is not None:
        print(sl.load_error)
    items = sl.items()
    if not items:
        print("คิวว่าง")
        return 0
    for item in items:
        status = QUEUE_STATUS_TH.get(item.status, item.status)
        duration = _fmt_duration(item.duration_s)
        name = f"{item.title} — {item.artist}" if item.artist else item.title
        print(f"[{status}] {name} ({item.id}) {duration}{_wish(item)}")
    return 0


def cmd_queue_remove(args) -> int:
    from .setlist import Setlist

    if Setlist().remove(args.id):
        print(f"ลบออกจากคิว: {args.id}")
        return 0
    print(f"error: ไม่พบ {args.id} ในคิว", file=sys.stderr)
    return 1


def cmd_queue_clear(args) -> int:
    from .setlist import Setlist

    count = Setlist().clear(status=args.status)
    print(f"ล้างคิวแล้ว ({count} รายการ)")
    return 0


def cmd_queue_run(args) -> int:
    import time

    from .prerender import PrerenderWorker, separate_file
    from .setlist import Setlist, default_state_dir

    sl = Setlist()
    waiting = [item for item in sl.items()
               if item.status in ("pending", "rendering")]
    if not waiting:
        print("คิวว่าง ไม่มีอะไรต้องแยก")
        return 0
    outdir = args.outdir or str(default_state_dir() / "stems")
    model = args.model
    worker = PrerenderWorker(
        sl, outdir,
        separator=lambda src, out: separate_file(src, out, model=model),
        poll_s=1.0,
    )
    print(f"เริ่มแยกเสียง {len(waiting)} รายการ กด Ctrl-C เพื่อหยุด")
    known = {item.id: item.status for item in sl.items()}
    worker.start()
    try:
        while worker.is_alive():
            time.sleep(0.5)
            for item in sl.items():
                if known.get(item.id) == item.status:
                    continue
                known[item.id] = item.status
                if item.status == "rendering":
                    print(f"กำลังแยก: {item.title} ({item.id})")
                elif item.status == "ready":
                    where = (Path(item.stems["vocals"]).parent if item.stems
                             else item.instrumental)
                    print(f"พร้อม: {item.title} -> {where}")
                elif item.status == "failed":
                    print(f"ผิดพลาด: {item.title} ({item.error})")
            # A ready item may still be having its key shifted.
            if not worker.busy and not any(
                    item.status in ("pending", "rendering")
                    for item in sl.items()):
                _report_shifts(sl, [item.id for item in waiting])
                print("เสร็จแล้ว")
                break
    except KeyboardInterrupt:
        # The interrupt lands on this thread only: stop the worker promptly
        # and leave the current item's status untouched (a "rendering" item
        # is picked up again on the next run, never marked failed by this).
        _say("\nกำลังหยุด ...")
        worker.stop(timeout=5)
        if any(_shift_missing(item) for item in sl.items()):
            _say("เพลงที่ยังเลื่อนคีย์ไม่เสร็จจะทำต่อเมื่อเปิด karaokelive ui")
        _say("หยุดแล้ว")
    finally:
        worker.stop(timeout=5)
    return 0


def _shift_missing(item) -> bool:
    """A separated song whose wanted key has not been rendered."""
    return bool(item.status == "ready" and item.stems and item.transpose
                and not transpose.shifted_stem_paths(item.stems, item.transpose))


def _report_shifts(setlist, ids: list[str]) -> None:
    """Say which of these songs got the key they asked for."""
    for item_id in ids:
        item = setlist.get(item_id)
        if (item is None or item.status != "ready" or not item.stems
                or not item.transpose):
            continue
        if transpose.shifted_stem_paths(item.stems, item.transpose) is None:
            print(f"เลื่อนคีย์ไม่สำเร็จ: {item.title} (ยังเล่นคีย์เดิมได้)")
            continue
        detail = f"{item.transpose:+d}"
        if item.key and item.mode:
            tonic, _camelot = transpose_key(item.key, item.mode, item.transpose)
            detail = f"{item.key} {item.mode} → {tonic} {item.mode} ({detail})"
        print(f"เลื่อนคีย์แล้ว: {item.title} {detail}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with _stoppable():
        try:
            return args.func(args)
        except KeyboardInterrupt:
            _say("\nยกเลิกแล้ว", sys.stderr)
            return 130
        except (SetupProblem, UnreadableInput) as exc:
            _say(f"error: {exc}", sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
