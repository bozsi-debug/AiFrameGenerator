# Advanced Frame Generation results

Measured on 2026-12-06 on Windows 11 Pro, RTX 2080 SUPER 8 GB (driver 621.47) and a 3440 × 1440, 200 Hz display. The source was a synthetic 1080p clip with a nominal 24 FPS rate in a separate Chrome test profile. GPU and VRAM figures are board-wide and include other running applications.

## Measured

| Case | Duration | Displayed FPS | Inference | Scheduled delay | GPU | VRAM |
|---|---|---|---|---|---|---|
| Target 50, RIFE 4.6, Performance, mostly 3440 × 1440 fullscreen | 130 s | mean 49.9, minimum 48 | 5.9 ms | 60 ms | 33% | 3.7 GB |
| Automatic 2×, RIFE 4.6, Automatic profile, 1606 × 933 window | about 4 s of output | 47.5–50 | 6.0–6.7 ms | 64–75 ms | 35–37% | 2.8 GB |
| Target 120, RIFE 4.6, Automatic profile, 1606 × 933 window | about 4 s of output | 111–120 | 3.8–4.2 ms | 55–65 ms | 44–54% | 2.9 GB |

The 130 second run recorded 11 late frames, 1 stale frame and no misses. The last seconds of that run were windowed.

**Audio and picture.** Synchronized tone and flash markers put the picture 18.0 ms ahead of the sound without the overlay and 27.6 ms behind it with the overlay (medians of 4 and 5 markers), a shift of about 46 ms. Individual overlay readings ranged from −35.8 to +47.6 ms. The clip included speech and captions.

**Cleanup.** Closing the window and killing the launcher both ended the capture worker, and the test browser kept running. All 110 timing unit tests pass.

## Implemented without a live measurement

- Fixed targets other than 50 and 120, and the 3× and 4× multipliers. Scheduling has unit tests. The interface marks every target above 60 as experimental because none has a fullscreen measurement.
- Balanced and Quality profiles in this build, and RIFE 4.25 in this build. An [earlier build](window-capture.md) measured RIFE 4.25 at 25 to 50 FPS in a window.
- Fullscreen crop and automatic black-bar removal on live video.
- Playback in Comet and Jellyfin. Tests used Chrome with a local file.

The planned 30 minute stability test was cancelled because the PC was in use. The longest run is the one above.

## Unavailable or undecided

- **AI upscaling** reported itself unavailable in its only test, at 1606 × 933. The driver accepted the request and returned an unchanged picture. RTX Video Super Resolution may need to be enabled in the NVIDIA app. The supported input limit is about 2560 × 1440 pixels in total, so a 3440 × 1440 fullscreen capture is outside it.
- **TensorRT** has no timing result. See [the benchmark status](tensorrt-benchmark.md). DirectML remains the backend.
- **Multipliers above 4×** have no separate option. A fixed target can exceed 4× of the source rate.
