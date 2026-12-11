# Changelog

## 1.1.1

- Films on YouTube no longer stutter when **Ambient mode** is on. YouTube repaints a faint glow around the player about 15 times a second, and these redraws were taken for film frames: a 24 FPS film looked like 33 to 40 FPS of uneven frames, the frame pacing could not lock onto it and the delay kept growing. Such faint redraws are now skipped, also before the pacing has locked, as long as the film itself is moving. On a test pattern with the same glow the source is now detected as 24 FPS and locked, with no late frames (before: 33 to 40 FPS, unlocked).
- The test pattern tool has a `--glow` option that imitates ambient mode.

## 1.1.0

- **Benchmark button.** It opens a test window with a built-in 24 FPS test film and runs frame generation on it with fixed settings: first with the engine the app uses for playback (TensorRT on NVIDIA RTX cards when installed), then with DirectML for comparison. It takes about a minute. It shows the AI time per frame, the room left for more frames, the displayed FPS, late and dropped frames, GPU load and VRAM.
- **Share on GitHub.** The result opens as a filled-in GitHub issue in the browser. Nothing is sent by the app; you check it and submit it yourself. **Copy result** puts it on the clipboard for Reddit or forums.
- `--benchmark [dml|tensorrt]` runs the benchmark at start, for checks from the command line.

## 1.0.3

- Windows 10 support in beta. The app now starts on Windows 10 version 2004 or newer (22H2 recommended). It has not been tested on Windows 10 yet, so please report how it goes.
  - Windows 10 cannot hide the capture border, so a yellow frame may show around the captured window.
  - Everything else uses the same code as on Windows 11. Features that only Windows 11 has are skipped.

## 1.0.2

- Subtitles, player controls and the cursor no longer make the video stop and then rush ahead every few seconds. The browser redraws them between two film frames, and such a frame was taken for a film frame, which broke the frame pacing. In a 50 second test at 200 FPS with a subtitle change every 2 seconds, visible pacing errors fell from 112 to 13.
- After a hiccup the delay between sound and picture comes back down within about a minute at fixed output rates, instead of staying high for many minutes.

## 1.0.1

- TensorRT keeps the precision of every part of the model ("strongly typed"). Before, it could lower the warp to 16 bits, which turned the picture into moving black blocks on an RTX 5070 Ti once compilation finished. Networks also compile about three times faster.
- Every TensorRT network is checked on a test picture before use. One that computes wrong motion is discarded, and DirectML takes over with a message.
- `--record FILE` records the overlay from the command line.
- Networks compiled by 1.0.0 are compiled again on first use.

## 1.0.0

First public release, made with OpenAI Codex and Claude Code.

- Frame generation for any window with RIFE 4.6, 4.7, 4.9, 4.10, 4.22, 4.22 lite, 4.25, 4.25 lite and 4.26.
- TensorRT 10.14 on NVIDIA RTX cards and DirectML on every DirectX 12 card. The graphics card is detected and can be chosen.
- Automatic 2×, 3× and 4× output or a fixed rate from 48 to 200 FPS.
- Scene cut detection for dark and letterboxed films.
- Fullscreen crops, black-bar removal and optional RTX Video upscaling.
- System information, an About and licenses window, and a portable ZIP.
