"""``karaokelive doctor``: check an installation step by step and write a report.

The steps follow ``docs/MAC-TEST.md``. What a program can check is checked
here; what needs ears, a microphone or a cable is asked about. Nothing is
installed (missing packages are reported with the command to run), nothing is
sent anywhere, and the steps that start the app point it at a throwaway state
folder so the saved queue and vocal range are left alone.

The report lands in ``karaoke-doctor-<date>-<time>/``: ``report.md`` plus one
log per step.
"""
from __future__ import annotations

import contextlib
import json
import os
import platform
import re
import shlex
import shutil
import site
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__, audio_io, transpose

#: Output lines kept with each step.
TAIL_LINES = 30
PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
_STATUS_TH = {PASS: "ผ่าน", FAIL: "ไม่ผ่าน", SKIP: "ข้าม"}
_CABLE = "BlackHole 2ch"
_SR = 48000

Ask = Callable[[str], str]


@dataclass(frozen=True)
class CommandResult:
    """What one external command did. `exit_code` is `None` if it never ended."""

    command: str
    exit_code: int | None
    output: str


@dataclass(frozen=True)
class Outcome:
    """The result of one step."""

    status: str  # PASS | FAIL | SKIP
    actual: str
    command: str = ""
    exit_code: int | None = None
    tail: str = ""


@dataclass(frozen=True)
class Check:
    id: str
    title: str
    expect: str
    run: Callable[["Context", Ask], Outcome]
    interactive: bool = False  # needs a person; skipped with --auto
    needs_ml: bool = False  # downloads ML weights; only with --with-ml


#: How long a command asked to stop gets before it is killed: long enough for
#: `karaokelive` to take its demucs down with it.
_STOP_WAIT_S = 8.0


def _stop(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=_STOP_WAIT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def tail(text: str, lines: int = TAIL_LINES) -> str:
    return "\n".join(text.rstrip().splitlines()[-lines:])


def run_command(argv: Sequence[str], timeout: float = 120.0,
                env: dict[str, str] | None = None,
                echo: bool = False) -> CommandResult:
    """Run `argv`, capturing stdout and stderr together. Never raises for the
    command's own sake: a missing tool or a timeout comes back as a result.
    """
    command = shlex.join(list(argv))
    try:
        process = subprocess.Popen(
            list(argv), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", env=env)
    except FileNotFoundError:
        return CommandResult(command, None, f"ไม่พบคำสั่ง {argv[0]}")
    except OSError as exc:
        return CommandResult(command, None, f"เรียก {argv[0]} ไม่ได้: {exc}")
    expired = threading.Event()

    def give_up() -> None:
        expired.set()
        _stop(process)

    timer = threading.Timer(timeout, give_up)
    timer.start()
    lines: list[str] = []
    try:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line)
            if echo:
                print("    " + line, end="", flush=True)
        process.wait()
    finally:
        timer.cancel()
        if process.poll() is None:
            _stop(process)
        if process.stdout is not None:
            process.stdout.close()
    output = "".join(lines)
    if expired.is_set():
        return CommandResult(command, None,
                             output + f"\nเกินเวลา {timeout:.0f} วินาที")
    return CommandResult(command, process.returncode, output)


@dataclass
class Context:
    """Where a run writes, what it may do, and how it runs commands."""

    out_dir: Path
    auto: bool = False
    with_ml: bool = False
    system: str = field(default_factory=platform.system)
    runner: Callable[..., CommandResult] = run_command
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def mac(self) -> bool:
        return self.system == "Darwin"

    def environment(self, isolated: bool = False) -> dict[str, str]:
        """Environment for a child ``karaokelive``; `isolated` gives it a
        throwaway home so it cannot touch the saved queue or vocal range.
        """
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        root = Path(__file__).resolve().parents[1]
        if "site-packages" not in root.parts:  # running from a source checkout
            env["PYTHONPATH"] = os.pathsep.join(
                p for p in (str(root), env.get("PYTHONPATH")) if p)
        if isolated:
            home = (self.out_dir / "state").resolve()
            home.mkdir(parents=True, exist_ok=True)
            # Keep model weights and per-user packages where they already are.
            env.setdefault("TORCH_HOME", str(Path.home() / ".cache" / "torch"))
            env.setdefault("PYTHONUSERBASE", site.getuserbase())
            env.update(HOME=str(home), USERPROFILE=str(home),
                       XDG_DATA_HOME=str(home / "share"),
                       APPDATA=str(home / "appdata"))
        return env

    def cli(self, *args: str, timeout: float = 120.0, isolated: bool = False,
            echo: bool = False) -> CommandResult:
        """Run ``karaokelive <args>`` with this interpreter."""
        result = self.runner([sys.executable, "-m", "karaokelive", *args],
                             timeout=timeout,
                             env=self.environment(isolated), echo=echo)
        return CommandResult(shlex.join(["karaokelive", *args]),
                             result.exit_code, result.output)


def _outcome(status: str, actual: str,
             result: CommandResult | None = None) -> Outcome:
    if result is None:
        return Outcome(status, actual)
    return Outcome(status, actual, result.command, result.exit_code,
                   tail(result.output))


def _confirm(ask: Ask, question: str,
             result: CommandResult | None = None) -> Outcome:
    """Ask for a verdict (y/n/s) and a short note."""
    answer = ""
    for _attempt in range(3):
        answer = ask(f"  {question} [y=ใช่ / n=ไม่ / s=ข้าม]: ").strip().lower()
        if answer in ("y", "n", "s"):
            break
    else:
        return _outcome(SKIP, "ไม่ได้คำตอบ y, n หรือ s", result)
    note = ask("  โน้ตสั้น ๆ (Enter = ไม่มี): ").strip()
    status, text = {"y": (PASS, "ผู้ทดสอบตอบว่าใช่"),
                    "n": (FAIL, "ผู้ทดสอบตอบว่าไม่"),
                    "s": (SKIP, "ผู้ทดสอบขอข้าม")}[answer]
    return _outcome(status, f"{text}: {note}" if note else text, result)


def _ready(ask: Ask, instructions: str) -> bool:
    print("  " + instructions)
    return ask("  กด Enter เมื่อพร้อม (s = ข้าม): ").strip().lower() != "s"


def _mac_only(ctx: Context) -> Outcome | None:
    if ctx.mac:
        return None
    return Outcome(SKIP, f"ขั้นนี้ต้องทดสอบบน macOS (เครื่องนี้คือ {ctx.system})")


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextlib.contextmanager
def _panel(ctx: Context, name: str,
           demo: bool = True) -> Iterator[tuple[str, subprocess.Popen, Path]]:
    """Run ``karaokelive ui`` on a free port; it is stopped on the way out."""
    port = _free_port()
    args = ["ui", "--port", str(port)] + (["--demo"] if demo else [])
    log = ctx.out_dir / f"{name}-server.log"
    with log.open("wb") as sink:
        server = subprocess.Popen(
            [sys.executable, "-m", "karaokelive", *args], stdin=subprocess.DEVNULL,
            stdout=sink, stderr=subprocess.STDOUT,
            env=ctx.environment(isolated=True))
        try:
            yield f"http://127.0.0.1:{port}", server, log
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def _panel_state(base: str) -> dict | None:
    """`/api/state` of a panel started here, or `None` if it does not answer."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base + "/api/state", timeout=5) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def _fetch(url: str, server: subprocess.Popen, seconds: float = 20.0) -> str:
    """HTTP status of `url` as text, waiting for the server to come up."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + seconds
    while True:
        try:
            with opener.open(url, timeout=5) as response:
                return str(response.status)
        except OSError as exc:
            if server.poll() is not None:
                return f"เซิร์ฟเวอร์ปิดตัวเอง (exit {server.returncode})"
            if time.monotonic() > deadline:
                return f"ไม่ตอบ ({exc})"
            time.sleep(0.2)


def _panel_outcome(status: str, actual: str, base: str, log: Path,
                   demo: bool = True) -> Outcome:
    """An outcome carrying the panel's command and the end of what it printed."""
    port = base.rsplit(":", 1)[1]
    command = f"karaokelive ui{' --demo' if demo else ''} --port {port}"
    return Outcome(status, actual, command, None,
                   tail(log.read_text(encoding="utf-8", errors="replace")))


# -- steps --------------------------------------------------------------------

def _check_environment(ctx: Context, _ask: Ask) -> Outcome:
    ffmpeg = shutil.which("ffmpeg")
    version = ctx.runner([ffmpeg or "ffmpeg", "-hide_banner", "-version"],
                         timeout=30)
    facts = [f"Python {platform.python_version()}"]
    if ctx.mac:
        mac = ctx.runner(["sw_vers"], timeout=30)
        facts.append(" ".join(mac.output.split()))
    if version.exit_code != 0:
        facts.append("ไม่พบ ffmpeg — ติดตั้งด้วย: brew install ffmpeg"
                     if ctx.mac else "ไม่พบ ffmpeg — ติดตั้ง ffmpeg ก่อน")
        return _outcome(FAIL, "; ".join(facts), version)
    facts.append((version.output.splitlines() or ["ffmpeg ?"])[0])
    facts.append("ffmpeg มี filter rubberband" if transpose.has_rubberband()
                 else "ffmpeg ไม่มี filter rubberband (ไม่จำเป็น: วิธี hybrid ไม่ใช้)")
    status = PASS if sys.version_info >= (3, 10) else FAIL
    return _outcome(status, "; ".join(facts), version)


def _check_homebrew(ctx: Context, _ask: Ask) -> Outcome:
    skipped = _mac_only(ctx)
    if skipped:
        return skipped
    results = {name: ctx.runner(["brew", "list", "--versions", name], timeout=60)
               for name in ("portaudio", "blackhole-2ch")}
    log = CommandResult(
        " && ".join(r.command for r in results.values()),
        max((r.exit_code for r in results.values() if r.exit_code is not None),
            default=None),
        "\n".join(r.output for r in results.values()))
    if any(r.exit_code is None for r in results.values()):
        return _outcome(FAIL, "เรียก brew ไม่ได้ — ติดตั้ง Homebrew จาก https://brew.sh",
                        log)
    missing = [n for n, r in results.items()
               if r.exit_code != 0 or not r.output.strip()]
    if missing:
        return _outcome(FAIL, f"ยังไม่ได้ติดตั้ง {', '.join(missing)} — รันเอง: "
                              f"brew install {' '.join(missing)}", log)
    return _outcome(PASS, "ติดตั้ง portaudio และ blackhole-2ch แล้ว", log)


def _check_devices(ctx: Context, _ask: Ask) -> Outcome:
    skipped = _mac_only(ctx)
    if skipped:
        return Outcome(SKIP, f"{_CABLE} มีเฉพาะ macOS (เครื่องนี้คือ {ctx.system})")
    result = ctx.cli("devices", timeout=60)
    if result.exit_code != 0:
        return _outcome(FAIL, "แสดงรายการอุปกรณ์ไม่ได้ (ดูท้าย log)", result)
    if _CABLE.lower() not in result.output.lower():
        return _outcome(FAIL, f"ไม่เห็น {_CABLE} — ติดตั้งด้วย brew install "
                              "blackhole-2ch แล้วรีสตาร์ตเครื่อง", result)
    return _outcome(PASS, f"เห็น {_CABLE} ในรายการอุปกรณ์", result)


def _live(ctx: Context, ask: Ask, seconds: int, instructions: str,
          question: str) -> Outcome:
    skipped = _mac_only(ctx)
    if skipped:
        return skipped
    if not _ready(ask, instructions):
        return Outcome(SKIP, "ผู้ทดสอบขอข้าม")
    output = ctx.notes.get("output") or ask(
        "  ชื่ออุปกรณ์ที่คุณฟังเสียง (เช่น MacBook Pro Speakers): ").strip()
    if not output:
        return Outcome(SKIP, "ไม่ได้ระบุอุปกรณ์เล่นเสียง")
    ctx.notes["output"] = output
    result = ctx.cli("live", "--capture", _CABLE, "--output", output,
                     "--seconds", str(seconds), timeout=seconds + 60, echo=True)
    if result.exit_code != 0:
        return _outcome(FAIL, "คำสั่ง live จบด้วยข้อผิดพลาด (ดูท้าย log)", result)
    return _confirm(ask, question, result)


def _check_live(ctx: Context, ask: Ask) -> Outcome:
    return _live(
        ctx, ask, 10,
        f"ตั้งเสียงออกของระบบเป็น {_CABLE} แล้วเปิดเพลงที่มีเสียงร้อง",
        "ได้ยินเพลงจากอุปกรณ์ของคุณ เสียงร้องเบาลง และ meter ขยับใช่ไหม")


def _check_latency(ctx: Context, ask: Ask) -> Outcome:
    return _live(
        ctx, ask, 20,
        f"เปิดเพลงจังหวะชัด (เสียงออกระบบยังเป็น {_CABLE}) แล้วร้องตาม 20 วินาที",
        "ร้องตามได้โดยไม่รู้สึกว่าเสียงสะท้อนช้ากว่าปากใช่ไหม")


def _check_panel(ctx: Context, _ask: Ask) -> Outcome:
    with _panel(ctx, "panel") as (base, server, log):
        answers = {path: _fetch(base + path, server) for path in ("/", "/overlay")}
    detail = ", ".join(f"{path} -> {status}" for path, status in answers.items())
    return _panel_outcome(PASS if set(answers.values()) == {"200"} else FAIL,
                          detail + " (ปิดเซิร์ฟเวอร์แล้ว)", base, log)


def _check_overlay(ctx: Context, ask: Ask) -> Outcome:
    with _panel(ctx, "overlay") as (base, server, log):
        reached = _fetch(base + "/overlay", server)
        if reached != "200":
            return _panel_outcome(FAIL, f"เปิดหน้า overlay ไม่ได้: {reached}",
                                  base, log)
        if not _ready(ask, f"ใน OBS เพิ่ม Browser Source ที่ {base}/overlay "
                           "กว้าง 1920 สูง 1080 (canvas แนวตั้ง: 1080 x 1920) "
                           f"แล้วเปิด {base} ในเบราว์เซอร์: เล่นเพลงในคิว กดหยุด "
                           "แล้วไปแท็บเสียงสด กดเริ่ม"):
            return Outcome(SKIP, "ผู้ทดสอบขอข้าม")
        return _confirm(ask, "ตอนเล่นเพลงเห็นป้ายคีย์ ชื่อเพลง และเพลงถัดไปทับภาพ"
                             "โดยพื้นหลังโปร่งใส ตอนหยุดไม่เหลืออะไรบนจอ "
                             "และตอนเสียงสดป้ายบอกคีย์ใช่ไหม")


def _check_range(ctx: Context, ask: Ask) -> Outcome:
    skipped = _mac_only(ctx)
    if skipped:
        return skipped
    if not _ready(ask, "จะอัดเสียง 15 วินาที: ร้องโน้ตต่ำสุดและสูงสุดที่ร้องสบาย "
                       "(ไม่ทับช่วงเสียงที่คุณบันทึกไว้)"):
        return Outcome(SKIP, "ผู้ทดสอบขอข้าม")
    result = ctx.cli("range", "--record", "15", timeout=90, isolated=True,
                     echo=True)
    if result.exit_code != 0:
        return _outcome(FAIL, "อัดหรือประเมินช่วงเสียงไม่ได้ (ดูท้าย log)", result)
    return _confirm(ask, "ช่วงเสียงที่รายงานสมเหตุสมผล (ไม่ใช่แค่หนึ่ง octave "
                         "หรือทั้งคีย์บอร์ด) ใช่ไหม", result)


def _sine(freq: float, seconds: float) -> np.ndarray:
    t = np.arange(int(_SR * seconds)) / _SR
    return np.sin(2 * np.pi * freq * t)


def _peak_hz(signal: np.ndarray, low: float, high: float) -> float:
    """Strongest frequency between `low` and `high` Hz."""
    middle = signal[len(signal) // 6:5 * len(signal) // 6].astype(np.float64)
    size = 1 << 20
    spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle)), size))
    first, last = int(low * size / _SR), int(high * size / _SR)
    k = first + int(np.argmax(spectrum[first:last]))
    a, b, c = np.log(spectrum[k - 1:k + 2] + 1e-12)
    return float((k + 0.5 * (a - c) / (a - 2 * b + c)) * _SR / size)


def _check_transpose(ctx: Context, _ask: Ask) -> Outcome:
    folder = ctx.out_dir / "transpose"
    folder.mkdir(parents=True, exist_ok=True)
    source, target = folder / "tone.wav", folder / "tone-2.wav"
    mono = (0.3 * _sine(440.0, 4.0) + 0.3 * _sine(55.0, 4.0)).astype(np.float32)
    audio_io.save(source, np.stack([mono, mono], axis=1), _SR, bits=16)
    # Vocal level 0 leaves the audio alone, so only the key change is measured.
    result = ctx.cli("file", str(source), str(target), "--vocal-level", "0",
                     "--transpose", "-2", timeout=180)
    if result.exit_code != 0 or not target.is_file():
        return _outcome(FAIL, "เลื่อนคีย์ไฟล์ทดสอบไม่สำเร็จ (ดูท้าย log)", result)
    shifted = audio_io.load(target, _SR)[:, 0]
    ratio = 2.0 ** (-2 / 12)
    parts, good = [], True
    for freq in (440.0, 55.0):
        want = freq * ratio
        got = _peak_hz(shifted, want * 0.9, want * 1.1)
        good = good and abs(got / want - 1.0) <= 0.005
        parts.append(f"{freq:g} Hz -> {got:.2f} Hz (ควรได้ {want:.2f})")
    return _outcome(PASS if good else FAIL, "; ".join(parts), result)


def _sample_song(path: Path) -> None:
    """Eight bars of synthetic bass, chords and drums to compare methods on."""
    rng = np.random.default_rng(5)
    beat = 0.5
    chords = ((220.0, 261.63, 329.63), (174.61, 220.0, 261.63),
              (196.0, 246.94, 293.66), (164.81, 196.0, 246.94))
    pieces = []
    t = np.arange(int(_SR * beat)) / _SR
    for bar in range(8):
        chord = chords[bar % len(chords)]
        for step in range(4):
            note = sum(np.sin(2 * np.pi * f * k * t) / k
                       for f in chord for k in (1, 2, 3)) * 0.05
            bass = 0.2 * np.sin(2 * np.pi * chord[0] / 4 * t) * np.exp(-t / 0.4)
            hit = rng.standard_normal(len(t)) * np.exp(-t / 0.03) * 0.15
            if step % 2 == 0:
                hit = hit * 0.4 + 0.5 * np.sin(2 * np.pi * 55 * t) * np.exp(-t / 0.09)
            pieces.append(note + bass + hit)
    mono = np.concatenate(pieces).astype(np.float32)
    mono *= 0.8 / max(1.0, float(np.abs(mono).max()))
    audio_io.save(path, np.stack([mono, mono], axis=1), _SR, bits=16)


def _ask_song(ask: Ask, question: str) -> str:
    """A path as typed or dragged into the terminal (quotes and escapes undone)."""
    text = ask(f"  {question}: ").strip()
    if os.name == "posix":
        with contextlib.suppress(ValueError):
            parts = shlex.split(text)
            if len(parts) == 1:
                return parts[0]
    return text.strip("'\"")


def _check_listening(ctx: Context, ask: Ask) -> Outcome:
    folder = ctx.out_dir / "listening"
    folder.mkdir(parents=True, exist_ok=True)
    chosen = _ask_song(ask, "ลากไฟล์เพลงที่คุ้นหูมาวาง (Enter = ใช้เสียงสังเคราะห์, "
                            "s = ข้าม)")
    if chosen.lower() == "s":
        return Outcome(SKIP, "ผู้ทดสอบขอข้าม")
    if chosen:
        source = Path(os.path.expanduser(chosen))
        if not source.is_file():
            return Outcome(FAIL, f"ไม่พบไฟล์ {source}")
    else:
        source = folder / "original.wav"
        _sample_song(source)
    result = None
    for method in ("hybrid", "resample"):
        print(f"  กำลังเลื่อนคีย์ -2 ด้วยวิธี {method} ...", flush=True)
        result = ctx.cli("file", str(source), str(folder / f"{method}.wav"),
                         "--vocal-level", "0", "--transpose", "-2",
                         "--method", method, timeout=600)
        if result.exit_code != 0:
            return _outcome(FAIL, f"เลื่อนคีย์ด้วยวิธี {method} ไม่สำเร็จ", result)
    print(f"  ฟังเทียบ 2 ไฟล์ใน {folder.resolve()}: hybrid.wav และ resample.wav")
    if ctx.mac:
        ctx.runner(["open", str(folder.resolve())], timeout=30)
    answer = ""
    for _attempt in range(3):
        answer = ask("  แบบไหนฟังดีกว่า [h=hybrid / r=resample / x=พอกัน / s=ข้าม]: "
                     ).strip().lower()
        if answer in ("h", "r", "x", "s"):
            break
    if answer not in ("h", "r", "x"):
        return _outcome(SKIP, "ไม่ได้เลือก", result)
    note = ask("  โน้ตสั้น ๆ (เช่น กลอง เบส เสียงสั่น): ").strip()
    verdict = {"h": "hybrid (ค่าเริ่มต้น) ดีกว่า", "r": "resample ดีกว่า",
               "x": "พอกัน"}[answer]
    return _outcome(PASS, f"ผู้ฟังเลือก: {verdict}" + (f": {note}" if note else ""),
                    result)


def _without_demucs(ctx: Context) -> Outcome | None:
    probe = ctx.runner(
        [sys.executable, "-c", "import importlib.util, sys; "
         "sys.exit(importlib.util.find_spec('demucs') is None)"],
        timeout=60, env=ctx.environment())
    if probe.exit_code == 0:
        return None
    return Outcome(FAIL, "ยังไม่ได้ติดตั้ง demucs — รันเอง: "
                         "pip install -e '.[ml]' (ดาวน์โหลดหลายร้อย MB)",
                   "python -c \"import demucs\"", probe.exit_code,
                   tail(probe.output))


def _separate(ctx: Context, source: Path) -> tuple[Outcome, str]:
    """Queue `source` in the throwaway state and separate it with demucs.

    Returns the outcome and the song's queue id ("" if it never got one).
    """
    added = ctx.cli("queue", "add", str(source.resolve()), isolated=True)
    if added.exit_code != 0:
        return _outcome(FAIL, "เพิ่มเพลงเข้าคิวไม่ได้", added), ""
    found = re.search(r".*\(([0-9a-f]+)\)", added.output)
    song = found.group(1) if found else ""
    print("  กำลังแยกเสียง (ครั้งแรกจะดาวน์โหลดโมเดล) ...", flush=True)
    done = ctx.cli("queue", "run", timeout=3600, isolated=True, echo=True)
    listed = ctx.cli("queue", "list", isolated=True)
    mine = [line for line in listed.output.splitlines() if f"({song})" in line
            ] if song else listed.output.splitlines()
    if done.exit_code != 0 or not any("[พร้อม]" in line for line in mine):
        return _outcome(FAIL, "แยก 4 สเต็มไม่สำเร็จ (ดูท้าย log)", done), song
    return _outcome(PASS, "เพลงในคิวขึ้นสถานะพร้อม", done), song


def _check_queue(ctx: Context, _ask: Ask) -> Outcome:
    missing = _without_demucs(ctx)
    if missing:
        return missing
    folder = ctx.out_dir / "queue"
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "doctor-sample.wav"
    _sample_song(source)
    return _separate(ctx, source)[0]


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def _check_own_song(ctx: Context, ask: Ask) -> Outcome:
    missing = _without_demucs(ctx)
    if missing:
        return missing
    chosen = _ask_song(ask, "ลากไฟล์เพลงของคุณเองที่มีเสียงร้องมาวาง (s = ข้าม)")
    if chosen.lower() in ("", "s"):
        return Outcome(SKIP, "ผู้ทดสอบขอข้าม")
    source = Path(os.path.expanduser(chosen))
    if not source.is_file():
        return Outcome(FAIL, f"ไม่พบไฟล์ {source}")
    length = _length(source)
    started = time.monotonic()
    separated, song = _separate(ctx, source)
    if separated.status != PASS:
        return separated
    took = time.monotonic() - started
    facts = f"แยกเพลงเสร็จใน {_clock(took)}"
    if length:
        facts = (f"แยกเพลงยาว {_clock(length)} เสร็จใน {_clock(took)} "
                 f"({took / length:.1f} เท่าของความยาวเพลง)")
    with _panel(ctx, "own-song", demo=False) as (base, server, log):
        reached = _fetch(base + "/", server)
        if reached != "200":
            return _panel_outcome(
                FAIL, f"{facts} แต่เปิดแผงควบคุมไม่ได้: {reached}",
                base, log, demo=False)
        rows = (_panel_state(base) or {}).get("queue") or []
        key = next((r.get("key_label") for r in rows if r.get("id") == song), None)
        facts += f" · คีย์ที่ตรวจได้: {key or 'ไม่ทราบ'}"
        if not _ready(ask, f"เปิด {base} แล้วเล่นเพลงของคุณจากคิว ลองคาราโอเกะ / "
                           "ร้องคู่ / ต้นฉบับ, ตัดกลอง, วน 4 ห้อง และปุ่ม - / + "
                           f"(คีย์ที่ตรวจได้: {key or 'ไม่ทราบ'})"):
            return replace(separated, status=SKIP,
                           actual=f"{facts} · ผู้ทดสอบขอข้ามการฟัง")
        verdict = _confirm(ask, "เสียงร้องเบาจนร้องทับได้ คีย์ตรงกับเพลง ปุ่มทำงาน "
                                "ลูปลงที่หัวห้อง และคีย์เปลี่ยนจริงใช่ไหม")
        return replace(separated, status=verdict.status,
                       actual=f"{facts} · {verdict.actual}")


def _length(source: Path) -> float:
    try:
        return float(audio_io.probe(source).duration_s or 0.0)
    except Exception:  # separation will say what is wrong with the file
        return 0.0


#: Run in the throwaway state: a song that is ready to play without demucs.
_ADD_READY_SONG = """
import sys
from karaokelive.setlist import Setlist
stems = dict(zip(("vocals", "drums", "bass", "other"), sys.argv[1:5]))
queue = Setlist()
item = queue.add(stems["vocals"], title="doctor-unplug")
queue.set_status(item.id, "ready", stems=stems, bpm=120.0, key="A", mode="minor")
"""


def _unplug_stems(folder: Path, seconds: float = 90.0) -> list[str]:
    """Four long, quiet synthetic stems, so there is time to pull the cable."""
    folder.mkdir(parents=True, exist_ok=True)
    beat = (np.arange(int(_SR * seconds)) % (_SR // 2)) / _SR
    paths = []
    for name, freq, decay in (("vocals", 440.0, 0.4), ("drums", 90.0, 0.05),
                              ("bass", 110.0, 0.3), ("other", 261.63, 1.0)):
        tone = 0.08 * np.sin(2 * np.pi * freq * np.arange(len(beat)) / _SR)
        mono = (tone * np.exp(-beat / decay)).astype(np.float32)
        paths.append(str((folder / f"{name}.wav").resolve()))
        audio_io.save(paths[-1], np.stack([mono, mono], axis=1), _SR, bits=16)
    return paths


def _after_unplugging(base: str, wait_s: float = 2.0) -> tuple[str, bool]:
    """What the panel says now, and whether it is stuck without saying so."""
    before = _panel_state(base)
    time.sleep(wait_s)
    after = _panel_state(base)
    if before is None or after is None:
        return "แผงไม่ตอบ", True
    error, playing = after.get("error"), after.get("now_playing")
    if error:
        return f"แผงแจ้ง: {error}", False
    if not playing:
        return "แผงหยุดเล่นโดยไม่มีข้อความ", False
    first = (before.get("now_playing") or {}).get("position_s")
    if playing.get("position_s") == first:
        return "แผงยังบอกว่ากำลังเล่น แต่ตำแหน่งไม่ขยับและไม่มีข้อความ", True
    return "แผงเล่นต่อ (ตำแหน่งยังขยับ) ไม่มีข้อความ", False


def _check_unplug(ctx: Context, ask: Ask) -> Outcome:
    skipped = _mac_only(ctx)
    if skipped:
        return skipped
    if not _ready(ask, "เสียบอุปกรณ์เสียงที่ถอดได้ (อินเทอร์เฟซ ลำโพง USB หรือหูฟัง) "
                       "แล้วตั้งเป็นเสียงออกของระบบ"):
        return Outcome(SKIP, "ผู้ทดสอบขอข้าม")
    folder = ctx.out_dir / "unplug"
    try:
        return _unplug(ctx, ask, _unplug_stems(folder))
    finally:  # tens of megabytes nobody needs in a report folder
        shutil.rmtree(folder, ignore_errors=True)


def _unplug(ctx: Context, ask: Ask, stems: list[str]) -> Outcome:
    added = ctx.runner([sys.executable, "-c", _ADD_READY_SONG, *stems],
                       timeout=60, env=ctx.environment(isolated=True))
    if added.exit_code != 0:
        return _outcome(FAIL, "สร้างเพลงทดสอบไม่ได้ (ดูท้าย log)", added)
    with _panel(ctx, "unplug", demo=False) as (base, server, log):
        reached = _fetch(base + "/", server)
        if reached != "200":
            return _panel_outcome(FAIL, f"เปิดแผงควบคุมไม่ได้: {reached}",
                                  base, log, demo=False)
        if not _ready(ask, f"เปิด {base} แล้วกดเล่นเพลง doctor-unplug (ยาว 90 วินาที) "
                           "จนได้ยินเสียง"):
            return Outcome(SKIP, "ผู้ทดสอบขอข้าม")
        state = _panel_state(base) or {}
        if not state.get("now_playing"):
            return _panel_outcome(
                FAIL, f"เพลงทดสอบไม่ได้กำลังเล่น: {state.get('error') or 'ไม่มีข้อความ'}",
                base, log, demo=False)
        if not _ready(ask, "ถอดอุปกรณ์ขณะเพลงเล่นอยู่ รอ 5 วินาที"):
            return Outcome(SKIP, "ผู้ทดสอบขอข้าม")
        seen, stuck = _after_unplugging(base)
        print(f"  {seen}", flush=True)
        if not _ready(ask, "เสียบกลับ แล้วในแผงกดหยุด (ถ้ายังเล่นอยู่) และเล่นใหม่"):
            return _panel_outcome(SKIP, f"{seen} · ผู้ทดสอบขอข้าม",
                                  base, log, demo=False)
        verdict = _confirm(ask, "ตอนถอดแผงบอกเป็นภาษาไทย (หรือเสียงย้ายไปอุปกรณ์อื่นเอง) "
                                "และเสียบกลับแล้วเล่นใหม่ได้ยินใช่ไหม")
        if "Traceback" in log.read_text(encoding="utf-8", errors="replace"):
            return _panel_outcome(FAIL, f"{seen} · แผงพิมพ์ traceback · "
                                        f"{verdict.actual}", base, log, demo=False)
        return _panel_outcome(FAIL if stuck else verdict.status,
                              f"{seen} · {verdict.actual}", base, log, demo=False)


def _check_hardware(ctx: Context, ask: Ask) -> Outcome:
    skipped = _mac_only(ctx)
    if skipped:
        return skipped
    if not _ready(ask, "เปิด karaokelive ui อีกหน้าต่าง แล้วระหว่างเล่น: "
                       "สลับเสียงออกของระบบ และปล่อยรัน 10 นาที (เครื่องยนต์ demucs "
                       "ถ้าติดตั้ง)"):
        return Outcome(SKIP, "ผู้ทดสอบขอข้าม")
    return _confirm(ask, "แผงขึ้นข้อความภาษาไทย (ไม่มี traceback) เริ่มใหม่ได้ "
                         "และเสียงไม่ค่อย ๆ เหลื่อมใช่ไหม")


CHECKS: tuple[Check, ...] = (
    Check("environment", "เครื่องและเครื่องมือ",
          "Python 3.10 ขึ้นไป และเรียก ffmpeg ได้", _check_environment),
    Check("homebrew", "แพ็กเกจ Homebrew",
          "ติดตั้ง portaudio และ blackhole-2ch แล้ว", _check_homebrew),
    Check("devices", "มองเห็นอุปกรณ์เสียง",
          f"karaokelive devices แสดง {_CABLE}", _check_devices),
    Check("live", "ตัดเสียงร้องสด", "ได้ยินเพลง เสียงร้องเบาลง ไม่มีข้อผิดพลาด",
          _check_live, interactive=True),
    Check("latency", "ความหน่วง", "ร้องตามได้ ไม่รู้สึกเสียงสะท้อน",
          _check_latency, interactive=True),
    Check("panel", "แผงควบคุมและ overlay เปิดได้",
          "ui --demo ตอบ 200 ที่ / และ /overlay", _check_panel),
    Check("obs", "overlay ใน OBS", "ควบคุมได้ overlay โปร่งใสและแสดงข้อมูล",
          _check_overlay, interactive=True),
    Check("range", "วัดช่วงเสียงจากไมค์", "ได้ช่วงเสียงที่สมเหตุสมผล",
          _check_range, interactive=True),
    Check("transpose", "เลื่อนคีย์ (เสียงทดสอบ)",
          "เลื่อน -2: 440 Hz เป็น 392.00 Hz และ 55 Hz เป็น 49.00 Hz (±0.5%)",
          _check_transpose),
    Check("listening", "ฟังเทียบวิธีเลื่อนคีย์",
          "เลือกได้ว่า hybrid หรือ resample ฟังดีกว่า", _check_listening,
          interactive=True),
    Check("queue", "แยก 4 สเต็ม (เสียงสังเคราะห์)", "เพลงในคิวขึ้นพร้อม",
          _check_queue, needs_ml=True),
    Check("own-song", "demucs กับเพลงของคุณ",
          "แยกได้ ร้องทับได้ คีย์ตรง ปุ่มทำงาน", _check_own_song,
          interactive=True, needs_ml=True),
    Check("unplug", "ถอดอุปกรณ์เสียงระหว่างเล่น",
          "แผงบอกเป็นภาษาไทยหรือย้ายอุปกรณ์เอง ไม่มี traceback เสียบกลับแล้วเล่นได้",
          _check_unplug, interactive=True),
    Check("hardware", "สลับอุปกรณ์และรันนาน",
          "สลับอุปกรณ์แล้วไม่พัง รันนานแล้วเสียงไม่เหลื่อม",
          _check_hardware, interactive=True),
)


# -- running and reporting ----------------------------------------------------

def run_checks(checks: Sequence[Check], ctx: Context, ask: Ask,
               on_result: Callable[[Check, Outcome], None] | None = None
               ) -> list[tuple[Check, Outcome]]:
    """Run every check and collect an outcome for each. Does not raise.

    Ctrl-C ends the run: the step in progress and the rest are marked skipped,
    so a report can still be written.
    """
    results: list[tuple[Check, Outcome]] = []
    stopped = False
    for check in checks:
        if stopped:
            outcome = Outcome(SKIP, "ผู้ทดสอบหยุดการตรวจ (Ctrl-C)")
        elif check.needs_ml and not ctx.with_ml:
            outcome = Outcome(SKIP, "รันเฉพาะเมื่อใส่ --with-ml (ต้องติดตั้ง .[ml] "
                                    "และดาวน์โหลดโมเดล)")
        elif check.interactive and ctx.auto:
            outcome = Outcome(SKIP, "ต้องใช้คนทดสอบ (ข้ามเพราะใส่ --auto)")
        else:
            print(f"- {check.title} ...", flush=True)
            try:
                outcome = check.run(ctx, ask)
            except KeyboardInterrupt:
                stopped = True
                outcome = Outcome(SKIP, "ผู้ทดสอบหยุดการตรวจ (Ctrl-C)")
            except EOFError:
                outcome = Outcome(SKIP, "อ่านคำตอบไม่ได้ (ไม่มีคีย์บอร์ด) — ใช้ --auto")
            except Exception as exc:  # one broken step must not lose the rest
                outcome = Outcome(FAIL, "ขั้นนี้ทำงานไม่สำเร็จ: "
                                        f"{type(exc).__name__}: {exc}")
        results.append((check, outcome))
        if on_result is not None:
            on_result(check, outcome)
    return results


def render_report(results: Sequence[tuple[Check, Outcome]],
                  env: dict[str, str]) -> str:
    """The Markdown report for a run."""
    counts = {s: sum(1 for _c, o in results if o.status == s)
              for s in (PASS, FAIL, SKIP)}
    lines = ["# รายงาน karaokelive doctor", ""]
    lines += [f"- {name}: {value}" for name, value in env.items()]
    lines += ["", "สรุป: " + " · ".join(f"{_STATUS_TH[s]} {n}"
                                       for s, n in counts.items()), "",
              "| # | ขั้น | ผล |", "|---|---|---|"]
    lines += [f"| {i} | {check.title} | {_STATUS_TH[outcome.status]} |"
              for i, (check, outcome) in enumerate(results, 1)]
    for index, (check, outcome) in enumerate(results, 1):
        lines += ["", f"## {index}. {check.title} — {_STATUS_TH[outcome.status]}", ""]
        lines += _details(check, outcome)
    return "\n".join(lines) + "\n"


def _details(check: Check, outcome: Outcome) -> list[str]:
    code = "-" if outcome.exit_code is None else str(outcome.exit_code)
    lines = [f"- ที่คาดหวัง: {check.expect}",
             f"- ผลจริง: {outcome.actual}",
             f"- คำสั่ง: {f'`{outcome.command}`' if outcome.command else '-'}",
             f"- exit code: {code}"]
    if outcome.tail:
        lines += ["", f"ผลลัพธ์ {TAIL_LINES} บรรทัดท้าย:", "", "~~~~text",
                  tail(outcome.tail), "~~~~"]
    return lines


def _environment_facts() -> dict[str, str]:
    return {"เวลา": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"),
            "karaokelive": __version__,
            "ระบบ": platform.platform(),
            "Python": platform.python_version()}


def _new_folder(parent: Path) -> Path:
    stem = f"karaoke-doctor-{datetime.now():%Y%m%d-%H%M%S}"
    for extra in range(100):
        folder = parent / (stem if not extra else f"{stem}-{extra + 1}")
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            continue
    raise FileExistsError(parent / stem)


def run_doctor(out: str | os.PathLike = ".", auto: bool = False,
               with_ml: bool = False, ask: Ask = input,
               checks: Sequence[Check] = CHECKS) -> int:
    """Run the checks, write the report folder, return 1 if anything failed."""
    try:
        folder = _new_folder(Path(out))
    except OSError as exc:
        print(f"error: สร้างโฟลเดอร์รายงานใน {out} ไม่ได้ ({exc.strerror or exc})",
              file=sys.stderr)
        return 2
    ctx = Context(out_dir=folder, auto=auto, with_ml=with_ml)
    number = {check.id: i for i, check in enumerate(checks, 1)}

    def record(check: Check, outcome: Outcome) -> None:
        print(f"  [{_STATUS_TH[outcome.status]}] {check.title}: {outcome.actual}",
              flush=True)
        log = folder / f"{number[check.id]:02d}-{check.id}.log"
        log.write_text("\n".join(_details(check, outcome)) + "\n",
                       encoding="utf-8")

    results = run_checks(checks, ctx, ask, record)
    report = folder / "report.md"
    report.write_text(render_report(results, _environment_facts()),
                      encoding="utf-8")
    failed = sum(1 for _c, o in results if o.status == FAIL)
    print(f"\nรายงาน: {report.resolve()}")
    print("มีขั้นที่ไม่ผ่าน — เปิดรายงานดูรายละเอียด" if failed
          else "ไม่มีขั้นที่ไม่ผ่าน")
    return 1 if failed else 0
