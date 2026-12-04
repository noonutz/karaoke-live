<h1 align="center">karaoke-live</h1>

<p align="center">
  <b>Take the lead vocal out of whatever your computer plays, see the song's key, and move it to fit your voice.</b>
</p>

<p align="center">
  <a href="https://github.com/noonutz/karaoke-live/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/noonutz/karaoke-live/actions/workflows/tests.yml/badge.svg"></a>
  <img alt="Python 3.10 or newer" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-22C55E">
  <img alt="tested in CI on Linux and macOS" src="https://img.shields.io/badge/CI-Linux%20%C2%B7%20macOS-475569">
  <img alt="the core needs only numpy and ffmpeg" src="https://img.shields.io/badge/core-numpy%20%2B%20ffmpeg-475569">
</p>

<p align="center"><b>English</b> · <a href="README.th.md">ไทย</a></p>

<p align="center">
  <img src="docs/control-panel.png" alt="The control panel: the setlist drawn as a line of stations, the playing song moved from A minor to G minor with its controls, and the next song under it; sample data" width="900">
</p>

## What it does

- **Live vocal removal** from any app, such as a browser or Spotify: no added latency with the `center` and `channel` engines, about 2.5 s with the ML engine, `demucs`.
- **Key, Camelot code, BPM and chord** from live sound in the control panel, and the key, chord and BPM on a transparent overlay for OBS.
- **A setlist** that splits queued songs into four stems in the background; name and reorder them, and while you sing, cut the drums, loop four bars or set the vocal level.
- **Key change to fit your range:** −12 to +12 semitones from the command line, −6 to +6 in the panel, even while the song plays.
- **`karaokelive doctor`** checks an installation step by step and writes a report.
- **Runs on your computer:** no cloud service, no audio uploaded. The panel listens on `127.0.0.1` unless you change `--host`, and refuses requests from other web pages; `demucs` downloads its model weights on first use.

## Quick start

### Requirements

| | macOS | Linux (Debian/Ubuntu) | Windows (never tested) |
|:--|:--|:--|:--|
| Python 3.10+ and ffmpeg | `brew install ffmpeg` | `sudo apt install ffmpeg` | ffmpeg on your `PATH` |
| PortAudio, for live audio | `brew install portaudio` | `sudo apt install libportaudio2` | comes with `sounddevice` |
| Virtual cable, for live audio | `brew install blackhole-2ch` | [PipeWire / PulseAudio](docs/GUIDE.md#routing-the-part-everyone-gets-wrong) | [VB-CABLE](https://vb-audio.com/Cable/) |

A virtual cable is a driver that hands the sound of one program to another.

### Install

```bash
git clone --branch v0.3.0 https://github.com/noonutz/karaoke-live
cd karaoke-live
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[live]"         # live audio
```

For the setlist and the `demucs` engine, also run `pip install -e ".[ml]"`: a large download
(PyTorch and Demucs).

Without a clone: `pip install "karaoke-live[live] @ git+https://github.com/noonutz/karaoke-live@v0.3.0"`.
Leave out `--branch v0.3.0` to follow `master`.

### First run

```bash
karaokelive ui --demo    # 1. try the panel with invented songs, no audio device needed
karaokelive doctor       # 2. check this installation and write a report
karaokelive ui           # 3. the real panel, at http://127.0.0.1:8765
```

Ctrl-C stops the panel. Inside it, the red **เงียบ** (silence) button stops all sound at once, and
so does `Esc` when no sheet is open. `Space` starts or stops, `−` `+` `0` change the key and `N`
plays the next song. The panel's labels are in Thai. `ui --demo` works in a temporary folder and
never reads or changes your own queue; its settings sheet can show an empty queue, a playback error
and missing devices.

## Recipes

### Sing along with any app

```bash
karaokelive devices
karaokelive live --capture "BlackHole 2ch" --output "Speakers" --vocal-level 85
```

Send your system sound to the virtual cable and use the device names that `devices` prints.
85 is the default and, for `center`, the ceiling that keeps the music audible on a mono speaker.

### Make a karaoke file from a song

```bash
karaokelive file song.mp3 karaoke.wav
karaokelive file song.mp3 karaoke-ml.wav --engine demucs
```

The first needs no model. The second separates the vocal with ML and needs the `ml` extra.

### Prepare a setlist before the stream

```bash
karaokelive queue add song1.mp3 song2.mp3
karaokelive queue run       # separate everything that is waiting
karaokelive ui              # on คิวเพลง (the setlist), press เล่น (play)
```

Needs the `ml` extra. Ready songs play without any separation delay. The playing song opens into
its controls: **เสียงนักร้องต้นฉบับ** (the original singer: 0 karaoke, 50 sing along, 100 original;
a song starts at 0 and the panel remembers your choice), **ตัดกลอง** (drum cut) and **วน 4 ห้อง**
(loop four bars).

A song's **⋯** button changes its title and artist (**แก้ชื่อเพลงและศิลปิน**) and moves it: **เล่นเป็นเพลงถัดไป**
(play next), **เลื่อนขึ้น** / **เลื่อนลง** (up / down).

### Sing in your key

```bash
karaokelive range --set "A2:C5"                      # once: your comfortable range
karaokelive key song.mp3                             # does it fit, and how far to move it
karaokelive file song.mp3 lower.wav --transpose -2   # cut the vocal and shift: -12..+12 or auto
karaokelive queue add song.mp3 --transpose auto      # shift to your range after separation
```

In the panel, a ready four-stem song has **−** / **+** (−6 to +6) and **ตามช่วงเสียง** (fit my range).
They work while the song plays: the new key is rendered in the background (about half a minute for
a four-minute song on a 2-core test machine) and playback carries on from the same spot.

### Show key and BPM on your stream

```bash
karaokelive ui     # open เสียงสด (live sound) and press เริ่ม (start)
```

The เสียงสด tab shows the key in large type, whether the song fits your range, and **ตัดเสียงร้อง**
(vocal cut), which can be changed while it runs.

<p align="center">
  <img src="docs/live-sound.png" alt="The live sound tab on the demo signal: the detected key in large type, a stop button, the vocal cut and the devices in use" width="900">
</p>

In OBS, add a Browser Source at `http://127.0.0.1:8765/overlay` with the size of your canvas,
1920×1080 or 1080×1920, above the camera. It shows one card in the top left corner, and nothing
while nothing is on. Append `?pos=bl` for another corner (`tl`, `tr`, `bl`, `br`), `?scale=1.2` to
enlarge the card, or `?simple=1` to leave out the artist, next song, position, BPM and chord.
[All options and how to move the card](docs/GUIDE.md#the-obs-overlay).

<p align="center">
  <img src="docs/overlay.png" alt="The overlay on a 1920×1080 canvas over a drawn camera picture: a card in the top left with the key Gm on yellow, two semitones down from Am, the song's title and artist, the next song and the position; sample data" width="780">
</p>

Above: a queued song moved down two semitones, over a drawing that stands in for the camera. With
live sound the card shows the current key, chord and BPM.

## How it works

| engine | what it does | added latency | needs |
|:--|:--|:--|:--|
| **center** *(default)* | Cancels what sits in the middle of the stereo image, keeps the bass through a 4th-order crossover and makes up the level. | **0 ms** | core |
| **channel** | Keeps one channel (`--side`), for multiplex sources with the guide vocal on the other. | **0 ms** | core |
| **demucs** | ML separation in overlapping chunks; it removes the separated vocal, so stereo and drums stay. | ~2.5 s | `ml` extra |

`demucs` is a whole chunk behind because the model cannot put anything out before it has heard
what comes after.

```mermaid
flowchart LR
    A(["browser · Spotify · any app"]) --> B["virtual cable"]
    B --> C{"engine"}
    C -->|"center · channel"| D["vocal cut<br/>no added latency"]
    C -->|"demucs"| E["ML separation<br/>~2.5 s"]
    D --> F["limiter<br/>−1 dBFS"]
    E --> F
    Q(["queued songs<br/>separated in advance"]) --> F
    F --> G(["your interface → OBS"])
    H(["your mic"]) --> G
```

The limiter is there because centre cancel can boost side-panned sound by up to +6 dB and stems
add up; without it a loud track clips in OBS. It treats both channels alike and does not look
ahead, so it adds no latency. While it works, the panel shows how much it takes off (`กันเสียงเกิน: ลดลง 3.2 dB`).

## Measured results

Measured on a Linux machine without audio hardware; method in the
[verification log](docs/GUIDE.md#verification-log).

| what | result |
|:--|:--|
| Centre removal on a real file | centred tone **−33.8 dB**, panned content moves < 0.1 dB |
| Key detection | **24/24** on synthesised progressions in all twelve major and minor keys |
| Tempo | 85–174 BPM within **1.5 BPM**; white noise scores 0.05 confidence |
| Vocal range | **6/6** melodies exact |
| Stem loop drift | blocks of 333 frames: **0.00 ms** off after 96,237 frames |
| Limiter | +12 dB over full scale comes out at **exactly 1.0**; ten 512-frame blocks are bit-identical to one of 5120 |
| Key change, pitch | tones 41–880 Hz within **0.3 cents** of the target (synthetic) |
| Key change, timing | 120 short hits: energy centre moves at most **2.7 ms** at −2 and **14.5 ms** at −12 (synthetic) |
| Test suite | **341 tests**, no internet and no audio device; numpy and ffmpeg only |

**Not verified yet:** real audio devices, the demucs weights, the microphone, the overlay inside
OBS, the panel on a real phone or in Safari and Firefox, and how the key change sounds on real
recordings. `karaokelive doctor` and the
[Mac test guide](docs/MAC-TEST.md) are for the machine that will prove those.

## Limits

- Live sound cannot change key in real time; only files and queued songs can be shifted.
- Shifts near an octave (±12) are lower quality.
- The quality figures come from synthetic signals; nobody has judged them by ear on real songs.
- `center` also thins other sounds in the middle, such as drums (bass below 140 Hz is added back).
  Removing 100% nearly cancels the music on a mono speaker, hence the 85% ceiling.
- Windows has never been run. CI covers Linux and macOS, without real audio devices.

## More documentation

- [Routing on macOS, Windows, Linux and OBS](docs/GUIDE.md#routing-the-part-everyone-gets-wrong)
- [Things worth knowing before you trust it](docs/GUIDE.md#things-worth-knowing-before-you-trust-it)
- [Changing the key: methods and measured timing](docs/GUIDE.md#changing-the-key)
- [Setlist and playback](docs/GUIDE.md#setlist-and-playback) · [Engines](docs/GUIDE.md#engines-in-detail) · [Key detection](docs/GUIDE.md#key-detection-in-detail) · [Vocal range](docs/GUIDE.md#vocal-range-fit)
- [Testing on a Mac](docs/MAC-TEST.md) · [Changelog](CHANGELOG.md)

## Licence and credits

MIT. Standing on [Demucs](https://github.com/facebookresearch/demucs) for the ML engine,
[Poise Voice Isolator](https://github.com/chabandou/poise-voice-isolator) for the shape of the
problem, and [BlackHole](https://github.com/ExistentialAudio/BlackHole) /
[VB-CABLE](https://vb-audio.com/Cable/) for the routing. Demucs' code is MIT but its pretrained
weights are not: this repo never ships weights, `demucs` downloads them.

<p align="center"><sub><b>English</b> · <a href="README.th.md">ไทย</a></sub></p>
