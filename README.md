# ClearFrame: Video Object Removal

A browser app that removes an unwanted object from a short video: click it, press Remove, download the result with the original audio. A college project with Shineson's Solutions.

## Features
- Click to select; add "Remove" or "Keep" clicks on any frame
- Object tracking with SAM 2, with an optional Fast tracking mode
- CPU Lite mode for PCs without an NVIDIA GPU; ProPainter filling on PCs with one
- Mask expansion, denoise, flicker reduction, grain matching, sharpening
- Original audio kept
- Honesty Map: an estimate of which filled pixels were seen in another frame (green) or invented (orange)
- Problem-frame finder: flags lost or jumping masks and flicker
- Animated interface with light and dark themes and a before/after slider

## Screenshots
The screenshots show the real interface and Lite-mode filling. To create them, ready-made masks from the sample dataset were used in place of live SAM 2 tracking.

### Upload (light)
![Upload (light)](screenshots/01-upload-light.png)

### Upload (dark)
![Upload (dark)](screenshots/02-upload-dark.png)

### Select the object (light)
![Select the object (light)](screenshots/03-select-light.png)

### Select the object (dark)
![Select the object (dark)](screenshots/04-select-dark.png)

### Processing
![Processing](screenshots/05-processing.png)

### Before and after
![Before and after](screenshots/06-result-compare.png)

### Honesty Map
![Honesty Map](screenshots/07-honesty-map.png)

### Result (dark)
![Result (dark)](screenshots/08-result-dark.png)

## How it works
1. FFmpeg splits the video into frames.
2. SAM 2 turns your clicks into a mask and follows the object. Fast mode runs it on every 3rd frame and uses optical flow for the rest.
3. Masks are widened to cover edges.
4. The hole is filled: ProPainter (Full mode), or pixels borrowed from other frames plus OpenCV inpainting (Lite mode).
5. Filled areas are deflickered, grain-matched and blended onto the original frames.
6. Frames are encoded to MP4 and the original audio is added.

| | Lite mode (CPU) | Full mode (NVIDIA GPU) |
|---|---|---|
| Tracking model | SAM 2.1 tiny | SAM 2.1 base plus |
| Filling | Background borrowing + OpenCV | ProPainter |
| Clip limit | 90 frames | 300 frames |

The mode is chosen automatically.

## Technology
Python, FastAPI, PyTorch, SAM 2, ProPainter, OpenCV, FFmpeg, HTML, CSS, JavaScript.

## Requirements
- Python 3.10, 3.11 or 3.12, 64-bit (tick "Add to PATH")
- Internet for first-time setup
- Lite mode: a normal PC, 8 GB RAM
- Full mode: NVIDIA GPU (6 GB video memory or more recommended), 16 GB RAM, about 15 GB free disk

## Run
**Windows:** double-click `SETUP.bat` once, then `RUN.bat`.

**Linux / WSL:** `sh setup.sh`, then `sh run.sh`.

The app opens at http://127.0.0.1:7860. Upload, click the object (and its shadow), press **Remove object**, then download. On another PC, run setup again.

## Project structure
```
app/
  server.py    web server and API
  engine.py    video pipeline
  fast.py      fast tracking
  lite.py      CPU background filling
  insight.py   Honesty Map and problem frames
  static/      user interface
screenshots/
setup.py, SETUP.bat, RUN.bat, setup.sh, run.sh
requirements.txt
```

## Testing status
- Interface and app flow tested with stand-ins for the AI models.
- Lite filling tested on two sample clips using ready-made masks.
- Full mode with ProPainter has not yet been run on a GPU.

## Limitations
- Short clips only; processing on a CPU is slow.
- Lite mode cannot recover background that is never visible, and can leave soft smudges, especially with a moving camera.
- Fast tracking may miss parts of very fast objects; untick it and retry.
- Single user, local use; not built for public hosting.

## Troubleshooting
- Setup stopped: run it again; if it still fails, delete the `venv` folder first.
- Slow laptop: plug in the charger, close other apps, use a shorter clip.

## Credits and licences
- [SAM 2](https://github.com/facebookresearch/sam2) by Meta, a pretrained model used as is.
- [ProPainter](https://github.com/sczhou/ProPainter) by S. Zhou et al., NTU S-Lab License 1.0, **non-commercial use only**.
- Sample footage in the screenshots comes from the ProPainter repository's examples; academic use only.

Models are downloaded during setup and are not part of this repository.

## Team
- Student name(s): _add here_
- College and department: _add here_
- Guide: _add here_
