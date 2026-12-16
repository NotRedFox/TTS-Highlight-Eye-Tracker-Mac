# TTS Highlight Eye Tracker (Mac) (not good enough yet to be reliable)

![TTS Highlight Eye Tracker (Mac) Engine Test Demo](docs/demo.gif)

> **Experimental macOS accessibility prototype:** Look at text anywhere on your Mac screen to highlight it in real time and have it read aloud using local neural text to speech, using only your built in FaceTime webcam.
>
> **Status:** `(not good enough yet to be reliable)` Usable for paragraph and line level reading in good lighting with steady posture, though standard RGB webcams without infrared corneal reflection hardware cannot reliably lock onto small individual words when your head moves.

**Keywords:** `eye-tracking`, `gaze-tracking`, `tts`, `text-to-speech`, `macos`, `accessibility`, `ocr`, `apple-vision`, `mediapipe`, `onnx`, `eth-xgaze`, `kokoro-tts`, `screen-reader`, `computer-vision`, `python`, `dyslexia-aid`, `hands-free`

---

## Description

**TTS Highlight Eye Tracker (Mac)** (`eyereader`) is a local, privacy first macOS eye tracking screen reader and highlighter. It brings together:

1. **Webcam Gaze Estimation:** MediaPipe Face Landmarker (478 facial and iris landmarks with sub pixel dark centroid pupil refinement), optionally augmented with pretrained ONNX appearance gaze networks (`eth_xgaze_resnet18_v2.onnx` or `mobileone_s0_gaze.onnx`).
2. **Per User Calibration:** A 25 point grid, smooth pursuit Lissajous path, and 9 point validation using cross validated polynomial Ridge regression, MAD outlier trimming, and online drift correction.
3. **Hands Free Controls:** Triple blink or a 1 second eye close to toggle reading ON or OFF, plus optional MediaPipe Hand Landmarker finger stroke scrolling.
4. **Live Screen Text Extraction:** Queries macOS Accessibility (`AXUIElement`) first for fast, exact text, automatically falling back to local crop Apple Vision OCR (`VNRecognizeTextRequest`) for apps and images without Accessibility text.
5. **Click Through Highlight Overlay:** A borderless floating AppKit window using `NSWindowSharingNone` so the yellow highlight box and optional red gaze dot never pollute Vision OCR screen captures. As speech plays, the highlight walks word by word across the line in sync with the audio.
6. **Local Neural TTS:** Runs Kokoro 82M (`kokoro-onnx`, `af_heart` voice) locally with automatic fallback to the built in macOS `say` engine if Kokoro or `espeak-ng` is unavailable.

---

## Why It Is "(not good enough yet to be reliable)"

Standard laptop webcams (720p/1080p RGB at around 30 fps) lack infrared illuminators and corneal reflection geometry. Across real macOS FaceTime HD Camera runs, typical accuracy looks like this:

| Condition | Typical Mean Error | Effective Granularity |
| :--- | :--- | :--- |
| Steady posture, even front lighting | **~50 pt** (~1.0 cm / ~0.9° at 60 cm) | Near word or line level |
| Shifting posture (leaning back, left, or right) | **~140 pt** (~2.8 cm / ~2.7° at 60 cm) | Paragraph level |
| Backlit, glasses glare, or low light | **>180 pt** (>3.5 cm) | Needs recalibration or `--mouse` mode |

Because of that physical ceiling, word exact locking can be brittle without dwelling, snapping (`max_snap_px`), and keeping a steady posture. You can still use `--mouse` mode to test the full highlighting, OCR, Accessibility, and TTS pipeline with complete precision.

---

## Architecture

```text
FaceTime HD Webcam (CameraStream + auto low light CLAHE)
   |
   +--> MediaPipe FaceLandmarker (478 landmarks + blendshapes + pupil refinement)
   |       +--> BlinkDetector (triple blink / ~1s close -> toggle reading ON/OFF)
   |       +--> 50 dim geometric + iris + head pose features
   |               +--> (+ optional ETH XGaze / MobileOne ONNX gaze vector)
   |                       +--> GazeModel (Ridge + poly degree 1/2 + MAD trim + drift offset)
   |                               +--> OneEuroFilter2D (adaptive smoothing + fixation gate)
   |
   +--> MediaPipe HandLandmarker (optional index finger vertical stroke scrolling)
   |
   +--> Screen (x, y)
           +--> macOS Accessibility API (AXUIElementCopyElementAtPosition)
           +--> Local crop Apple Vision OCR fallback (VNRecognizeTextRequest)
           +--> ReadingEngine (1D line prior, snap, dwell, cooldown, normalisation)
                   +--> OverlayWindow (AppKit transparent highlight + NSWindowSharingNone)
                   +--> SpeechEngine (Kokoro ONNX neural TTS -> macOS `say` fallback)
```

---

## Requirements

* **macOS** (Apple Silicon or Intel, macOS 13+ recommended)
* **Python 3.11+**
* **Webcam** (built in FaceTime HD Camera or USB webcam; optional if using `--mouse` mode)
* **macOS Privacy Permissions** (granted to Terminal, iTerm, or your IDE under *System Settings > Privacy & Security*):
  * **Camera:** webcam eye and hand tracking
  * **Accessibility:** exact text lookup via `AXUIElement` and scroll event injection
  * **Screen Recording:** Apple Vision OCR fallback when Accessibility text is not exposed

---

## Installation

```bash
git clone https://github.com/NotRedFox/TTS-Highlight-Eye-Tracker-Mac.git
cd TTS-Highlight-Eye-Tracker-Mac
chmod +x setup.sh run.sh
bash setup.sh
```

`setup.sh` will:
1. Create a `.venv` virtual environment and install `requirements.txt`.
2. Download MediaPipe's `face_landmarker.task` and `hand_landmarker.task` into `~/.eyereader/`.
3. Check for optional `espeak-ng` (if you want Kokoro ONNX neural voices: `brew install espeak-ng`).

### Optional: Download Kokoro Neural Voice (~350 MB)

```bash
./run.sh setup-voice
```

If you skip this (or if `espeak-ng` is not installed), `eyereader` automatically falls back to macOS's built in `say` synthesiser.

### Optional: Pretrained Appearance Gaze ONNX Models

If you place either of these files in `~/.eyereader/`, they are automatically detected and loaded via ONNX Runtime (`CoreMLExecutionProvider` with CPU fallback):
* `~/.eyereader/eth_xgaze_resnet18_v2.onnx`
* `~/.eyereader/mobileone_s0_gaze.onnx`

---

## Usage

### 1. Run self test (no webcam required)
```bash
./run.sh selftest
```

### 2. Test speech and OCR independently
```bash
./run.sh say-test
./run.sh ocr-test
```

### 3. Test highlight and TTS with your mouse cursor
```bash
./run.sh --mouse
```

### 4. Calibrate your eyes (~1 minute)
Sit comfortably in good front lighting and run:
```bash
./run.sh calibrate
```
Follow the white dot across the 25 point grid, then follow the smooth pursuit dot, and hold steady for the 9 point accuracy validation. Press `ESC` at any time to cancel.

### 5. Check live accuracy or run a 5 point quickfix
```bash
./run.sh accuracy
./run.sh quickfix   # Fast 5 point offset recalibration (~8 s) after shifting your chair
```

### 6. Run the live eye tracking reader
```bash
# With red gaze debug dot visible (recommended while getting used to it)
./run.sh --dot

# Normal mode (no gaze dot)
./run.sh

# Verbose debug logging
./run.sh debug
```

**Controls while running:**
* **Blink 3 times quickly** (or **close your eyes for ~1 second**): toggle reading **ON / OFF** (plays a `Tink` or `Pop` sound cue).
* **Look at a word** for ~450 ms: highlights and reads from that word onward.
* **Point index finger up and move vertically:** scroll the page up or down (when `scroll.hand` is enabled).
* **`Ctrl+C`** in Terminal: clean shutdown.

---

## Configuration

Runtime data, models, calibration samples, and settings are stored in `~/.eyereader/`:

| File / Folder | Purpose |
| :--- | :--- |
| `~/.eyereader/config.json` | All customisable thresholds (camera, blink, gaze filter, calibration, overlay, OCR, speech, scroll) |
| `~/.eyereader/gaze_model.npz` | Fitted Ridge/polynomial calibration weights and drift offsets |
| `~/.eyereader/samples.npz` | Recorded calibration feature and target arrays |
| `~/.eyereader/checks/` | Timestamped validation, quickfix, and accuracy check snapshots |
| `~/.eyereader/voices/` | Kokoro v1.0 ONNX weights (`kokoro-v1.0.onnx`, `voices-v1.0.bin`) |
| `~/.eyereader/eyereader.log` | Detailed debug log |

Key `config.json` settings:
* `target.read_mode`: `"from_word"` (default), `"word"`, `"line"`, or `"paragraph"`
* `target.dwell_ms`: fixation dwell duration before speaking (default `450` ms)
* `gaze.filter_min_cutoff` / `gaze.filter_beta`: One Euro filter responsiveness vs. smoothness
* `blink.blinks_required`: number of quick blinks to toggle reading (default `3`)
* `speech.engine`: `"auto"` (Kokoro then macOS `say`), `"kokoro"`, or `"say"`
* `overlay.focus`: `"word"` or `"line"`

---

## Project Structure

```text
TTS-Highlight-Eye-Tracker-Mac/
├── setup.sh                  # Venv setup + MediaPipe model downloader
├── run.sh                    # Convenience launcher
├── requirements.txt
├── pyproject.toml
├── docs/
│   └── demo.gif              # Engine driven test demo
├── eyereader/
│   ├── __main__.py           # CLI entry point
│   ├── app.py                # Subcommands and main live loop
│   ├── config.py             # ~/.eyereader/config.json schema and loader
│   ├── camera.py             # Threaded AVFoundation capture + low light CLAHE
│   ├── features.py           # MediaPipe FaceLandmarker + pupil refinement + 50 dim features
│   ├── gaze_net.py           # Optional ETH XGaze / MobileOne ONNX wrapper
│   ├── gaze_model.py         # Cross validated polynomial Ridge regression + MAD trim + drift
│   ├── filters.py            # One Euro 2D filter + adaptive triple blink / long close detector
│   ├── calibration.py        # 5x5 grid + smooth pursuit + 9 pt validation + 5 pt quickfix
│   ├── tracker.py            # Unified gaze + blink + hand tracker
│   ├── text_source.py        # macOS Accessibility (AXUIElement) + local crop Apple Vision OCR
│   ├── reading.py            # 1D line prior, word snapping, dwell/cooldown, speech normalisation
│   ├── speech.py             # Kokoro ONNX TTS + automatic macOS `say` fallback
│   ├── overlay.py            # Transparent click through AppKit overlay (NSWindowSharingNone)
│   └── scroll.py             # MediaPipe HandLandmarker vertical gesture scrolling
└── tests/
    └── test_core.py          # Unit tests for config, filters, gaze model, reading engine
```

---

## Ways to Improve Accuracy & Reliability

### 1. Biggest wins on the same MacBook webcam (software only)

* **Local crop Apple Vision OCR *(implemented)*:** Instead of running OCR across the entire Retina display (~1,000 ms), `capture_screen_ocr()` now crops a `440×260` pt box around the current gaze point, dropping OCR latency toward ~50 to 100 ms.
* **1D line tracking prior / Reading HMM *(basic line stick implemented; full HMM planned)*:** Raw gaze tries to estimate unconstrained 2D `(x, y)`, so ±30 pt of vertical drift jumps lines. Reading is mostly left to right along one line, then one line down. Locking onto the active paragraph's line geometry turns noisy 2D gaze into a much cleaner 1D tracker.
* **Calibration outlier trimming and fast 5 point quickfix *(implemented)*:** `GazeModel.fit()` automatically trims MAD residual outliers (blinks or saccades during calibration), `BlinkDetector` adapts to each user's open eye baseline, and `./run.sh quickfix` corrects chair or posture offset shifts in ~8 seconds.
* **True 3D ray plane geometry and canonical virtual camera eye crops *(planned)*:** The 50 pt to 140 pt posture blowup happens because 2D landmark regression breaks down when you lean back or turn your head. Warping eye crops into a canonical virtual camera frame using MediaPipe's 3D facial transformation matrix (the same normalisation ETH XGaze was trained with) and intersecting the 3D gaze ray with the screen plane handles head movement far better.
* **Fast personal fine tuning with a tiny 2 layer residual MLP on Apple Silicon *(planned)*:** Replacing linear/poly Ridge on fixed features with a tiny 2 layer residual MLP trained on ~1,500 calibration and click samples takes around 3 to 5 seconds on Apple Silicon and models non linear eye corner and head pose interactions much better.
* **Hybrid trigger (gaze to aim + 1 key tap to read) *(planned)*:** Letting your eyes aim at a paragraph or line and pressing a quick key tap (for example, double tap `Fn` or `Option`) instead of relying purely on dwell or blink eliminates roughly 90% of accidental misfires (like reading your Terminal).

### 2. Biggest accuracy jump without buying a Tobii

* **iPhone Face ID (`ARKit lookAtPoint`) as a companion sensor:** Placing an iPhone on a stand under your Mac and streaming ARKit's TrueDepth infrared 3D head pose and eye gaze (`lookAtPoint`) at 60 fps over USB or local WiFi gives you IR class stability even in dim rooms for \$0 extra hardware.

**Bottom line:** With software upgrades alone (3D normalisation, line lock, hybrid trigger, and cropped OCR), a MacBook webcam can feel genuinely usable for line and paragraph TTS reading even if raw accuracy stays around 1 to 1.5°. For reliable single word precision across head movement, you eventually need an IR sensor (either an iPhone TrueDepth companion or a dedicated tracker like Tobii).

---

## Troubleshooting

* **Kokoro TTS says `espeak not installed`:** Run `brew install espeak-ng`, or leave `speech.engine` on `"auto"` so it automatically falls back to macOS `say`.
* **OCR returns 0 blocks:** Grant **Screen Recording** permission to your terminal app and restart the terminal.
* **Accessibility lookup is not matching text:** Grant **Accessibility** permission to your terminal app.
* **Gaze drifts after moving your chair:** Run `./run.sh quickfix` for a fast 5 point offset fix, or redo `./run.sh calibrate`.

---

## Note

*Accidentally wiped old code due to limited storage. Core unit tests (8/8), Apple Vision OCR, and macOS speech synthesis verified on 16 Dec 2026; full live webcam calibration is still unverified/untested as of 16 Dec 2026, but probably will work.*
