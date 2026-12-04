# The long version

Everything that is true but too long for the front page.

- [Routing](#routing-the-part-everyone-gets-wrong)
- [Things worth knowing before you trust it](#things-worth-knowing-before-you-trust-it)
- [Key detection, in detail](#key-detection-in-detail)
- [Vocal range fit](#vocal-range-fit)
- [Changing the key](#changing-the-key)
- [Setlist and playback](#setlist-and-playback)
- [The control panel](#the-control-panel)
- [The OBS overlay](#the-obs-overlay)
- [Engines, in detail](#engines-in-detail)
- [Verification log](#verification-log)
- [Testing on hardware](MAC-TEST.md)

## Routing (the part everyone gets wrong)

**macOS.** Install [BlackHole](https://github.com/ExistentialAudio/BlackHole) 2ch
(`brew install blackhole-2ch`), set the system output to it, then point `--capture` at it.
Your browser goes silent because everything now flows through karaoke-live. To feed OBS at
the same time, create a **Multi-Output Device** in Audio MIDI Setup (BlackHole + your
interface), or let OBS capture the interface.

**Windows.** Install [VB-CABLE](https://vb-audio.com/Cable/), set *CABLE Input* as the default
playback device, and use `--capture "CABLE Output"`. Add VB-CABLE A+B
(`--capture "CABLE-A Output"`) if you need independent cables.

**Linux.** PipeWire or PulseAudio; `karaokelive devices` lists the sinks.

**OBS.** Add an *Audio Output Capture* on the cable you play into, or *Audio Input Capture*
if you route the processed audio back through an interface. Because the whole music path is
delayed identically, the singer and the backing stay in sync — what drifts is **video**, which
is never told about the delay. Cover the video, or delay it in OBS by the same amount.

## Things worth knowing before you trust it

- **Mono downmix is the trap.** With `center` at 100%, left and right are anti-phase and a mono
  sum cancels the music almost completely. Listeners on a phone speaker or a single Bluetooth
  speaker would hear almost nothing. The default caps removal at 85%
  (`--no-mono-guard` to override); on speakers or headphones it is fine.
- **Centre content goes too.** Kick, snare and bass sit in the middle like the vocal does. That
  is why the crossover exists (`--bass-hz`, default 140 Hz) — everything below it is added back.
- **Multiplex sources are free wins.** If the vocal is only on one channel, use
  `--engine channel` and skip the DSP entirely.
- **The singer hears more ghost than the audience.** On headphones the residual anti-phase
  vocal is obvious to you and invisible to anyone listening on speakers. If it bothers you,
  that is what `demucs` is for.
- **A one-pole crossover is not enough.** A first-order lowpass at 140 Hz only rejects a 440 Hz
  vocal by ~10 dB, which is plainly audible as a ghost. The engine cascades two RBJ biquads
  (4th-order Butterworth) to put it ~40 dB down.
- **Licence of the weights is not the licence of the code.** Demucs' code is MIT; its
  pretrained weights are not covered by that licence and part of its training data is
  undocumented. Fine for personal use, a question mark for redistribution. This repo never
  ships weights — `demucs` downloads them.

## Key detection, in detail

`karaokelive key` reports the tonic, the mode, a confidence, the Camelot code and the 12-bin
chroma. Method: chromagram (Hann STFT 4096/2048, 55 Hz–4 kHz, mapped to pitch classes with
`midi = 69 + 12*log2(f/440)`) correlated against the Krumhansl-Schmuckler major and minor
profiles, rotated over all 24 keys.

- Confidence blends the winning correlation with its margin over the runner-up, so a genuinely
  ambiguous track (a bare fifth with no third, a single held chord) reads low instead of
  guessing loudly. Below 50% the CLI says so in words.
- The runners-up line shows **correlation scores**, not confidence — a different scale,
  labelled as such so `0.70` next to `48%` cannot be misread as a winner.
- Verified 24/24 on synthesised progressions in all twelve major and all twelve minor keys.
  Real recordings are harder than a synthetic triad (drums, bass, distorted guitars,
  unresolved motion), so treat the confidence, not the key, as the signal.
- Live mode feeds the same detector from a 10 s rolling window, recomputed at most every 0.5 s
  so the audio callback never pays for it.

Tempo uses the same shape: positive spectral flux over a 1024/256 STFT, autocorrelated over
lags for 60–200 BPM, folded into 70–180 so an 8th-note hi-hat cannot double the answer.

## Vocal range fit

`karaokelive range --from-file` estimates your comfortable range with an autocorrelation pitch
track (2048/512 frames, 70–1200 Hz, parabolic peak refinement) and takes the 5th–95th
percentile of voiced frames, so a couple of wrong octaves cannot move it.

```bash
karaokelive range --record 15          # sing your lowest and highest comfortable notes
karaokelive range --set "A2:C5"        # or type it
karaokelive range --show
```

After that, `karaokelive key` and the panel report the song's measured range and
whether it fits, plus the smallest transposition that would make it fit. The shift is computed
on the song's range, not guessed from the key.

## Changing the key

```bash
karaokelive key song.mp3                              # fit verdict, target key, the command to run
karaokelive file song.mp3 lower.wav --transpose -2    # cut the vocal, then shift
karaokelive file song.mp3 lower.wav --transpose -2 --vocal-level 0   # shift only
karaokelive queue add song.mp3 --transpose auto       # shift to your range after separation
```

- `--transpose` takes −12 to +12 semitones, or `auto`, which needs a saved vocal range.
- In the panel a ready four-stem song has − / + (−6 to +6) and a fit button. If the song is
  playing, it keeps the old key until the new files are ready, then switches at the same
  position. If rendering fails, the original still plays and there is a retry button.
- Shifted stems are written next to the originals in `transpose_-2/` and the like, always
  rendered from the originals (never a shift of a shift). Folders that are no longer wanted are
  removed.
- All four stems move, drums included: a pitched kick or 808 left behind would clash.
- Stopping the panel (Ctrl-C, `kill`, closing the terminal) drops a render that is still
  under way; the next start does it again. After a hard kill or a power cut, the half-written
  folder is removed once it has been untouched for an hour.
- The **live engines cannot change key in real time**.

### Methods (`file --method`)

| method | how it works | notes |
|:--|:--|:--|
| `hybrid` *(default, also used by the queue)* | splits at 302 Hz; a phase vocoder stretches the low band, an overlap-add stretcher that holds on to attacks does the rest (both numpy); ffmpeg resamples | accurate bass, sharp drums |
| `resample` | ffmpeg `asetrate` + `atempo` | weak in the bass: for ±1 to ±4, up to 187 cents off at 41 Hz and 100 at 55 Hz (the note may not move at all), 9 cents at 82 Hz; on continuous music short hits can land up to about 28 ms late when lowering the key |
| `rubberband` | ffmpeg's `rubberband` filter | only if your ffmpeg has it (Homebrew's `ffmpeg` does not, `ffmpeg-full` does); on tones of 41–147 Hz up to 187 cents off, at 440 Hz up to 24 cents |

### What to expect from `hybrid`

Measured on **synthetic signals** with ffmpeg 8.0.1 on Linux. Nobody has judged it by ear on
real recordings yet; `karaokelive doctor` has a step that writes `hybrid` and `resample`
versions of a song of yours to compare.

- Pitch: single tones from 41 to 880 Hz, and a 55 Hz note with five harmonics, land within
  0.3 cents at all of −12, −6, −4, −2, −1, +1, +2, +3, +4, +6 and +12.
- Timing: 30 ms hits (noise, 70, 180, 1000 and 3000 Hz) at 120 random positions moved by:

| shift | energy centre, 95th percentile / worst | onset, 95th percentile / worst |
|:--|:--|:--|
| −12 | 13.7 / 14.5 ms | 21.5 / 22.6 ms |
| −6 | 7.5 / 9.0 ms | 7.5 / 8.5 ms |
| −2 | 2.2 / 2.7 ms | 1.6 / 2.1 ms |
| +3 | 2.9 / 3.5 ms | 3.0 / 3.4 ms |
| +6 | 5.3 / 6.4 ms | 4.5 / 5.1 ms |
| +12 | 8.6 / 9.8 ms | 5.6 / 6.2 ms |

  Much of the energy-centre figure is the hit itself getting longer (lower key) or shorter
  (higher key). The late onsets at −12 come from the low hits.
- **±12 is lower quality** — treat an octave as a special effect. At −2 and +3 every one of
  those hits stayed within 3.5 ms.
- A steady tone sitting exactly on the 302 Hz split (between D4 and D♯4, not a note in standard
  tuning) can fade for a moment. D4 and D♯4 themselves lose at most 1.1 dB.
- Cost on a 2-core Linux machine: a four-minute, four-stem song shifted by −2 took 31 s and
  peaked at about 430 MB of memory.

## Setlist and playback

Live ML separation costs a chunk of latency because the model needs the future. A setlist
sidesteps that: queue the songs before the stream, let `queue run` (or the panel's
*แยกเสียงเพลงที่รอ*) separate them in the background while you sing the current one, then play
the ready stems with zero separation latency.

- Queue state is JSON under the platform data dir (`$XDG_DATA_HOME`, `~/Library/Application
  Support`, `%APPDATA%`), written atomically, one lock around mutations.
- A failure (missing demucs, an unreadable file, a timeout) is recorded on the item with the
  real message instead of disappearing. A corrupt queue file is renamed to
  `<name>.corrupt-<timestamp>` rather than silently overwritten.
- Stopping karaoke-live (Ctrl-C, `kill`, closing the terminal) also stops the `demucs` it
  started, and the song is separated again next time. `kill -9` (Force Quit) cannot be caught:
  `demucs` then runs on until the song is done, unless you end it yourself
  (`pkill -f demucs.separate`).
- Each song's stems go in a folder of its own, `stems/<song id>/`, so two files with the same
  name never share one. Songs separated by 0.2.0 or older keep the paths recorded in the queue.
- A song's title can be changed and an artist added under its **⋯** button, แก้ชื่อเพลงและศิลปิน. An
  empty title goes back to the file's name. Each is one line of up to 200 characters.
- The same sheet moves a song: เล่นเป็นเพลงถัดไป (play next), เลื่อนขึ้น and เลื่อนลง. Waiting songs
  are separated in the order of the list.
- ลองแยกใหม่ (retry) sets a failed song waiting again where it is, with its name and wanted key.
- Playback of a ready item replaces the capture source, so the panel is playing the file
  rather than your system audio; stop it to go back.
- Stems stream from disk block by block with the stdlib `wave` module — nothing loads a whole
  song into RAM — and a loop carries the sub-block remainder so it cannot drift.
- While the panel separates a song it shows the percentage that `demucs` prints. When there is
  none to read (several models in a bag, or a first-run download), it shows the time spent.

## The control panel

- **คิวเพลง** (the setlist) is the first page. The playing song, or the one that would play next,
  opens into its controls. **เสียงสด** is live sound. Devices, engine, your saved range and the
  demo scenes are in the settings sheet.
- Keys: `Space` starts or stops what the page shows, `Esc` closes an open sheet and otherwise
  silences everything, `−` `+` `0` change the key and `N` plays the next song. They work on a
  Thai keyboard layout too, and not while you are typing in a field.
- `karaokelive ui --demo` never reads or changes your setlist: it builds an invented one in a
  temporary folder, removed when the panel stops.
- The page and the overlay load no file from the internet. The font is Anuphan (SIL Open Font
  License, `karaokelive/web/fonts/OFL.txt`).
- To control it from a phone on the same network, start it with `--host 0.0.0.0` and open
  `http://<computer-address>:8765`, with the address in numbers, such as
  `http://192.168.1.5:8765`. To open it by a machine name, such as `studio.local`, add
  `--allow-host studio.local` (repeat it for more names). There is no password: anyone on that
  network can control it.
- Other web pages open in your browser cannot command the panel or read it. A request must name
  the panel in `Host` (`localhost`, `127.0.0.1`, `[::1]`, a numeric address once `--host` faces
  the network, or an `--allow-host` name, with the panel's own port), an `Origin`, when sent,
  must be that same `http://` address, and no CORS headers are sent. So a tunnel or port
  forward has to keep the port number.
- A script or a Stream Deck button that sends a POST has to send JSON:

  ```bash
  curl -H "Content-Type: application/json" -d '{}' http://127.0.0.1:8765/api/panic
  ```

  The calls, including those that edit and reorder the queue, are listed at the top of
  `karaokelive/ui.py`.

## The OBS overlay

While the panel runs, add a **Browser** source in OBS with the URL `http://127.0.0.1:8765/overlay`,
set its size to your canvas, 1920×1080 or 1080×1920, and put it above the camera. One card is
drawn in a corner and the rest of the source stays transparent.

| what is on | the card shows |
|:--|:--|
| nothing, or no news from the panel for 3 s | nothing |
| a queued song | on yellow, the key it sounds in and the shift; title, artist, `จากต้นฉบับ …` (the original key) when shifted, `กำลังเปลี่ยนเป็น …` while a new key is being rendered, the next ready song, the position |
| live sound | the current key (a new one has to last 3 s), `เสียงสด`, chord and BPM |

The card grows with a 16:9 source at least 960 px wide and with a 9:16 one at least 480 px wide.
In other shapes, a landscape source of at least 1280×600 gets it at its 1920×1080 size, and a tall
one at least 960 px high gets the vertical card, narrowed to fit. Anything smaller, such as a
1000×200 strip made for 0.2, gets a compact card without the artist, the next song and the
position, shrunk to fit if need be.

Options go in the address, joined with `&`, as in `/overlay?pos=bl&y=420&next=0`:

| option | effect |
|:--|:--|
| `pos=tl` · `tr` · `bl` · `br` | the corner; `tl` (top left) is the default |
| `x=`, `y=` | distance from that corner, in pixels of the source (0–4000) |
| `scale=1.2` | size of the card, up to 4 |
| `label=` | a line of your own inside the card |
| `next=0`, `time=0` | no next song, no position bar |
| `bpm=0`, `chord=0` | no BPM, no chord on live sound |
| `simple=1` | all of artist, next song, position, BPM and chord left out |

**Moving the card.** Either use `pos`, `x` and `y`, or drag the whole source on the OBS canvas,
keeping its size; the transparent part may hang over the edge. On a vertical stream the phone app
that your viewers use may put your channel's name or its buttons over a corner: look at the stream
on a phone, then pick another corner or distance, for example `?pos=tl&y=360`.

## Engines, in detail

**`center`** — `out = gain * (mix − k * highpassed(mid))`. Subtracting only the high-passed
mid keeps the low end, and `gain = 1/(1 − k/2)` compensates the level the subtraction removes
from panned content, so turning the knob up does not make the backing quieter. No state beyond
one biquad, so it runs inside the audio callback at zero latency.

**`channel`** — take one channel and duplicate it. No phase tricks; for multiplex sources.

**`demucs`** — each chunk is `history + hop + lookahead` and only the middle hop is emitted;
consecutive hops are summed with complementary linear windows that add to exactly 1. A
non-causal model cannot emit anything before a whole chunk has arrived, so the stream latency
equals the chunk length — that is the number the performer feels, and why shorter chunks trade
quality for latency.

## Verification log

| what | how | result |
|:--|:--|:--|
| Centre removal | real file through the CLI | centred tone −33.8 dB, panned content < 0.1 dB |
| Block chaining | 512-frame blocks vs one shot | < 1e-6 |
| Key | 24 synthesised progressions | 24/24 |
| Tempo | 9 click tracks, 85–174 BPM | within 1.5 BPM; noise 0.05 confidence |
| Range | 6 melodies | exact, 0 misses |
| Stem loop | 333-frame blocksize | 0.00 ms drift over 96,237 frames |
| Limiter | +12 dB over full scale | exactly 1.0; 10×512 == 1×5120 bit-identical |
| Chunked ML plumbing | stub separator, lag search | best lag == `latency_frames`, error 3e-8 |
| Key change, pitch | tones 41.2–880 Hz, 11 shifts from −12 to +12 | within 0.3 cents |
| Key change, timing | 120 hits at random positions | energy centre ≤ 2.7 ms at −2, ≤ 14.5 ms at −12 |
| Key change, band split | split and recombined without shifting | −106 dB error |

**Not verified yet**, because the project was built on a headless Linux box: real audio
devices, the demucs weights, the microphone, the overlay inside OBS (tried in headless Chromium
only), and how the key change sounds on real recordings.
`karaokelive doctor` and [MAC-TEST.md](MAC-TEST.md) are for the machine that will prove those.
