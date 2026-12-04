# Changelog

The notable changes to karaoke-live. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [0.3.0] - 2026-12-04

### Changed

- **A new OBS overlay**: a card in a corner with the key on a yellow block, the song's name, the artist, the next song and the position. Nothing is drawn while nothing is on, or after the panel has been silent for 3 seconds. Make the Browser Source the size of your canvas, 1920×1080 or 1080×1920; a smaller source, such as the old 1000×200 strip, gets a compact card without the artist, the next song and the position.
- `?scale`, `?simple` and `?label` still work; the label is now a line inside the card. The Camelot code and the age of the last reading are no longer on the overlay (the panel and `karaokelive key` still report the Camelot code).
- Retrying a failed song keeps its place in the queue, its name and its wanted key; it used to be removed and added again at the end.
- `karaokelive doctor` separates the synthetic song without asking anything first.

### Added

- A song's title can be changed and an artist added, in the song's sheet under แก้ชื่อเพลงและศิลปิน. The artist shows in the panel, on the overlay and in `queue list`.
- A song can be played next, or moved up and down the list. Waiting songs are separated in the order of the list.
- Overlay options for the corner and distance (`?pos`, `?x`, `?y`) and for leaving things out (`?next=0`, `?time=0`, `?bpm=0`, `?chord=0`).
- `POST /api/queue/edit`, `/api/queue/move` and `/api/queue/retry`. The panel's state and event stream say what is on (`activity`) and what comes next (`next`), and, for a queued song, its artist, its original key and the key being prepared.
- `karaokelive doctor` steps for `demucs` on a song of your own and for unplugging the audio device while a song plays.

### Fixed

- On a short screen, such as a 375×667 phone or a 900×650 window, the controls of the song and the next one fit without scrolling.
- With a loop running, the loop button's label is no longer cut off in a window about 900 pixels wide.

### Known limitations

- The overlay passed its browser check in headless Chrome 127 (Chrome for Testing 127.0.6533.119, the major version OBS 32 uses) and Chrome 159 on Linux, but has not been tried inside OBS. The panel changes were not tried on a real phone, in Safari or in Firefox.
- The unplugging step of `doctor`, and `demucs` on a real song, have not been run on a Mac or with a real device; tests use stand-ins.
- On a 375×667 or 390×664 phone, while an error banner shows above the queue, the next song's row is partly hidden until you close the banner; the playing song's controls stay in view.
- Going back to 0.2.x keeps your queue, but the artists you typed are lost once 0.2.x saves it.
- The hardware items under 0.1.0 are still not verified.

## [0.2.1] - 2026-12-04

### Security

- Another web page open in the same browser could start, stop and reconfigure the panel, and, by pointing a domain name at your computer (DNS rebinding), read your queue with its file paths. The panel now answers only requests addressed to itself and refuses those that other pages make.

### Changed

- Scripts, Stream Deck buttons and other tools that send a POST to the panel must now send `Content-Type: application/json`; anything else gets 415.
- Opening the panel by a machine name, such as `studio.local`, now needs `ui --allow-host studio.local`. With `--host`, numeric addresses work as before.

### Fixed

- Two songs with the same file name in different folders no longer share, and overwrite, one set of stems. If two such songs were separated by an earlier version, remove both from the queue and add them again.
- Stopping karaoke-live also stops the `demucs` it started; a `kill` could leave it separating for up to an hour.
- A missing file, a folder or a file that is not audio, given to `file`, `key`, `range --from-file` or `prerender`, is reported in one line instead of a Python traceback, and so is a failed `prerender`.
- A browser that drops its connection no longer prints a traceback in the panel's terminal.
- Ctrl-C in `ui --demo` no longer says an unfinished key change will be done next time.

## [0.2.0] - 2026-12-04

### Changed

- **A new control panel.** The setlist is the front page, drawn as a line of stations: the song that is playing opens into its controls (old key → new key, − / + / fit my range, play and stop, the original singer's level, drum cut, four-bar loop) and the next song sits right under it, without scrolling at 1280×800 and on a 390×844 phone. Live sound has its own tab; devices, engine and range are in a settings sheet. Warm charcoal, cream and yellow, with status colours for playing, next, working and failed. Labels are in Thai only.
- A queued song now starts without the original singer; the level you choose is remembered by the browser. Pressing play on another song switches to it.
- `Esc` closes an open sheet, and otherwise silences everything. `−`, `+` and `0` change the key and `N` plays the next song, on a Thai keyboard layout too.
- The vocal cut of live sound can be changed while it is running, and the slider stops at what the engine can really do.
- The OBS overlay has the new colours and font; its address and `?scale`, `?simple` and `?label` are unchanged.
- `karaokelive ui --demo` opens an invented setlist in a temporary folder, with scenes for an empty queue, a playback error, no devices and no audio library. It no longer reads or changes your own queue.
- The Anuphan font (SIL OFL) ships inside the package, so the panel and overlay need no internet.

### Added

- Separation shows the percentage demucs reports, or the time spent when it reports none.
- A failed song says why in a few words; the full message and the file path are under รายละเอียด, with a retry button.

### Fixed

- The `ml` extra requires demucs 4.1, and an older demucs says how to upgrade instead of failing in the middle of a run.
- A queued song no longer shows the tempo and chord of the live sound that ran before it, or leaves its own behind.
- Starting live sound stops the queue, and playing a queued song no longer resets the live vocal setting.
- When the audio library is missing, the advice fits the operating system.
- The overlay's fade between two keys now happens.
- Leaving the panel and coming back several times in one browser tab no longer leaves its buttons waiting for a free connection.

### Known limitations

- The new panel and overlay were checked in headless Chromium on Linux only: not on a real phone, in Safari or Firefox, or inside OBS.
- The separation percentage was tested with a stand-in that prints the progress bar demucs 4.1.0 prints, not with a real separation.
- The hardware items under 0.1.0 are still not verified.

## [0.1.0] - 2026-12-04

The first tagged release.

### Added

- Three engines behind one interface: `center` (phase cancel with a 4th-order crossover, no added latency), `channel` (multiplex sources) and `demucs` (chunked ML separation).
- Command line: `devices`, `file`, `live`, `key`, `range`, `prerender`, `queue`, `ui` and `doctor`.
- Song key with confidence and Camelot code, tempo and chord detection.
- Local control panel, and a transparent OBS overlay at `/overlay`.
- Setlist that separates queued songs into four stems in the background, with a queue drawer, drum cut, four-bar loop, vocal-stem level and a panic key.
- Vocal range profile and a per-song verdict with the smallest transposition that makes the song fit.
- Output limiter at −1 dBFS with a gain-reduction read-out.
- **Key change** for files and queued songs: `file --transpose N|auto`, `queue add --transpose N|auto` (−12 to +12), and − / + plus "fit my range" in the queue drawer (−6 to +6), also while the song is playing. `key` prints the target key and the command to run.
- Pitch-shifting methods: `hybrid` (default), `resample`, and `rubberband` when ffmpeg is built with it.
- **`karaokelive doctor`** (`--auto`, `--with-ml`, `--out DIR`): checks an installation step by step, asks where ears or cables are needed, and writes a report folder. It installs nothing and sends nothing.
- CI on Ubuntu and macOS (Python 3.11 and 3.13). A push to `master` that passes the tests publishes a release for a version that has none yet.

### Fixed

- A four-stem queue item never got a song range, so the panel gave no key advice while playing from the queue.
- `devices` and `live` printed a traceback when audio support was missing.
- The panel header overflowed a phone screen.
- Ctrl-C ends a command with a short message instead of a traceback; `kill` and closing the terminal stop it the same way.
- A separation interrupted with Ctrl-C could be marked as failed instead of being redone on the next run.
- The panel could not be opened until a lookup of the computer's name had finished, about 35 seconds on macOS build servers.
- In demo mode the playback position fell behind the clock on a busy computer.

### Known limitations

- Not yet verified on hardware: real audio devices on macOS or Windows, the demucs weights, the microphone, and the overlay inside OBS. Run `karaokelive doctor` and see [docs/MAC-TEST.md](https://github.com/noonutz/karaoke-live/blob/v0.1.0/docs/MAC-TEST.md).
- Key change was measured on synthetic signals only; nobody has judged it by ear on real recordings.
- Shifts near an octave (±12) are lower quality: a short hit can move by up to about 15 ms (centre of energy) and sound processed. Figures are in [docs/GUIDE.md](https://github.com/noonutz/karaoke-live/blob/v0.1.0/docs/GUIDE.md#changing-the-key).
- The live engines cannot change key in real time; only files and queued songs can be shifted.

[0.3.0]: https://github.com/noonutz/karaoke-live/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/noonutz/karaoke-live/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/noonutz/karaoke-live/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/noonutz/karaoke-live/releases/tag/v0.1.0
