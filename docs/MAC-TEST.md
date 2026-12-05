# Testing on a Mac

Written before the machine arrived: these are the checks that cannot be done on the
headless Linux box the project was built on.

Setup once:

```bash
git clone https://github.com/noonutz/karaoke-live && cd karaoke-live
python3 -m venv .venv && .venv/bin/pip install -e '.[live,ml]'
brew install ffmpeg portaudio blackhole-2ch
```

## Start here: `karaokelive doctor`

```bash
karaokelive doctor              # walks through the checks, asks where it needs you
karaokelive doctor --auto       # only what needs no ears, microphone or cables
karaokelive doctor --with-ml    # also separates a song (downloads the demucs weights)
```

It writes `karaoke-doctor-<date>-<time>/report.md` and one log per step into the
current folder (`--out DIR` to change it): the command, what was expected, what
happened, the exit code and the last 30 lines. Send `report.md` back; it contains
folder paths from your machine, so read it first.

It never installs anything (it prints the `brew install` command), and the steps
that start the app use a throwaway state folder, so your queue and saved vocal range
stay as they are.

The sections below are the same checks by hand, and what to look at when one fails.
Run them in order — each one fails in a different place.

## 1. Devices are visible

```bash
karaokelive devices
```

Pass: your interface, the speakers and `BlackHole 2ch` are listed with the right channel
counts. Fail: empty list or only "default" — portaudio did not build against CoreAudio.

## 2. The zero-latency path makes sound

Set the system output to **BlackHole 2ch**, then:

```bash
karaokelive live --capture "BlackHole 2ch" --output "<your interface>" --seconds 10
```

Pass: you hear the music, the vocal is thinner, meters move, no traceback.
Fail: silence — check the system output actually moved to BlackHole (the browser must go
quiet), and that `--output` is the device you are listening to, not the cable.

## 3. Latency is what it claims

Play a track with a clear beat, sing along, and listen for the slap-back. Then compare
with `karaokelive ui`'s latency read-out. Anything around 10-20 ms is inaudible; 100 ms+
means the buffer is too small and the callback is missing deadlines.

## 4. The panel, and the overlay in OBS

```bash
karaokelive ui                    # http://127.0.0.1:8765
karaokelive ui --demo             # no audio device needed
```

In OBS: **Sources → + → Browser**, URL `http://127.0.0.1:8765/overlay`, width **1920**,
height **1080** (on a vertical canvas: 1080 × 1920). Put it above the camera.

| do this in the panel | OBS should show |
|:--|:--|
| nothing yet | nothing at all, the camera untouched |
| play a queued song | a card in the top left: the key on yellow, the song's name, the next song, the position |
| press − or + while it plays | `กำลังเปลี่ยนเป็น …` in blue, then the new key and the original one |
| stop the song | the card is gone |
| เสียงสด → เริ่ม on music | `เสียงสด`, the key, chord and BPM |
| quit `karaokelive ui` | the card is gone within about 3 seconds, and comes back when it runs again |

Also check: the text is readable on a phone watching the stream; the card does not sit under
your platform's own badges (move the source, or add `?pos=bl`, `?x=` / `?y=`).
Fail: a black or white box behind the card, or a card that stays after stopping. Say which OBS
version you have.

## 5. The microphone range profile

```bash
karaokelive range --record 15     # sing your lowest and highest comfortable notes
karaokelive range --show
karaokelive key some_song.mp3     # should end with a fit verdict
```

Pass: a plausible range (not one octave, not the full keyboard) and a verdict line.
Fail: `--record` falls back to a Thai hint — the input device is not resolvable by name.

## 6. demucs on a song of your own

Use a song you know well, with a singer. `karaokelive doctor --with-ml` first separates a
synthetic clip, then asks for your file.

```bash
karaokelive queue add song.mp3
karaokelive queue run             # first run downloads the demucs weights
karaokelive ui                    # press เล่น on the song
```

Pass: the item reaches พร้อม, playback works, and the three play-along controls enable
(ตัดกลอง / วน 4 ห้อง / เสียงนักร้องต้นฉบับ). The loop should land on a bar, not mid-word.
Note down: how long separation took against the song's length, whether the key shown is the
song's key, and how much of the singer is left in คาราโอเกะ.

## 7. Changing the key

```bash
karaokelive file some_song.mp3 lower.wav --transpose -2 --vocal-level 0
karaokelive file some_song.mp3 other.wav --transpose -2 --vocal-level 0 --method resample
```

Pass: `lower.wav` (the default `hybrid` method) is two semitones down, the drums stay
sharp and in time, and the bass is in tune. Listen for warbling on long notes and
smeared snare hits, and say which of the two files sounds better — `karaokelive doctor`
asks exactly this. In the panel, use − / + on a ready song,
also while it plays: it should carry on from the same spot a few seconds later.

## 8. Unplugging the audio device while it plays

`karaokelive doctor` does this with a synthetic song that needs no demucs. By hand:

1. Make a device you can pull out (interface, USB speaker, headphones) the system output.
2. Play a song in `karaokelive ui`.
3. Pull the device out, and wait five seconds.
4. Plug it back in, press หยุด if it still says it is playing, then เล่น.

Pass: after step 3 the panel says in Thai what happened, or the sound moves to another device
by itself; no traceback in the terminal; step 4 is heard again.
Fail: the panel still says it is playing while the position stands still. Do the same once
with live sound (เสียงสด) running.

## 9. The other things that can only break on hardware

- Switch the system output while playing: a Thai message or the sound follows, no traceback.
- Let it run 10 minutes with `demucs` selected: watch for growing CPU or a drift between
  the vocal and the backing.

Send back: the command, what you expected, what happened, and the last ~30 lines of
output. That is enough to fix almost anything quickly.
