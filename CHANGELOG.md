# Changelog

## 1.2.2

- **Films in a faster container (pulldown).** A film made at 24 or 25 FPS and uploaded at 30 (or 60) FPS repeats a picture every few frames, so its new pictures arrive unevenly, for example 33-33-33-33-67 ms. The frame pacing took that for 30 FPS with frames missing, or did not lock at all: the source jumped between 28.6 and 30 FPS and the motion stuttered (reported on a YouTube music video). The pacing now recognises the repeating pattern, locks onto the film's own rate and spaces its pictures evenly (inverse telecine), so the motion is smoother than in the browser itself. Replayed on 15 seconds of that video captured on a 200 Hz display, the pacing was locked for 8.3 seconds instead of 5.4, with evenly spaced pictures instead of 33-67 ms steps. A video that mixes two patterns (that one switches between 24 and 25 FPS in 30) stays on the container's rate in those parts, as before; the search for a pattern is given up after three tries until a lock holds, so it does not re-anchor the picture again and again.
- A repeated picture that arrives off the grid is dropped also when compression noise makes it change a larger part of a dark, grainy picture.
- **The window can be resized.** It used to be as tall as its content, which filled a 1080p screen. It now opens no taller than most of the screen (the rest scrolls), can be resized freely and remembers its size.
- `AIVideoFrameGeneration.exe` shows the app icon in Explorer and on the taskbar; it had the plain Windows program icon.

## 1.2.1

- **Windows 10.** Frame generation did not start on Windows 10: it stopped with "Unable to find an entry point named 'DCompositionWaitForCompositorClock' in DLL 'dcomp.dll'" ([issue #3](https://github.com/bozsi-debug/AiFrameGenerator/issues/3)). The app timed its frames with Windows' compositor clock, which only Windows 11 has. On Windows 10 it now waits for the refresh (vblank) of the display the video is on, and moves to the other display when the window does. Copy diagnostics names the clock in use. Tested on Windows 11 by forcing the Windows 10 path (`--vblank-clock` in the CLI): a 24 FPS test film at 100 FPS showed no missed frames, the same as with the compositor clock. It has not been tested on Windows 10 itself.

## 1.2.0

- **Match display.** The new default output cadence puts a frame on every refresh of the display the video is on: 120, 144, 165, 200, 240 Hz or any other rate. A film whose rate divides the display's rate (24 FPS on 144 or 240 Hz) gets exact in-between steps. Settings from earlier versions keep a chosen fixed rate; the former automatic multiplier becomes Match display and is still available as **Source × multiplier**. The fixed rates now include the display's own rate as well.
- When the graphics card cannot keep up with the display's rate, the output steps down to every second refresh (for example 144 → 72 FPS) instead of showing late frames, and says so. After a calm minute it tries the full rate again. In a test with a deliberately overloaded card on a 200 Hz display it stepped down to 100 FPS after 13 seconds and then showed 100 of 100 frames with no late ones.
- **HDR displays.** With Windows HDR on, the picture was about three times too bright and washed out, with clipped whites (reported on an RTX 5080). The app now detects HDR on the video's display, captures 16-bit frames and scales them back with Windows' "SDR content brightness", so the picture looks as it does in the browser. Switching HDR on or off while it runs is followed within two seconds. The System block shows HDR and the brightness level. Highlights of HDR videos above SDR white are clipped.
- **Why is the output below target?** The status block now names the most likely cause: TensorRT still being prepared, a display with variable refresh, the card at its limit, another application using the card, or Windows showing fewer frames than were handed over.
- **Copy diagnostics** puts the system details, the present status and the log of the run on the clipboard, to paste into a GitHub issue. It contains no window titles, file names or user names.
- **YouTube Shorts and other busy pages.** The progress bar under a Short and similar small redraws on the page were taken for video frames until the frame pacing had locked, so it hardly ever locked and the motion followed uneven arrival times. Small redraws are now recognised by how little they change compared with the video's own frames, also when one lands where a video frame was due. Replayed on 20 seconds of Shorts captured on a 200 Hz display, the pacing stayed locked for about 17 seconds instead of 1.3; it let go only while the page scrolled to the next Short.
- Shorts whose moving part covers only a small share of the window (11%) lost the lock every time the browser delivered a frame a refresh late, because such a frame was dropped as a redraw. A frame that changes as much as the video's own frames is now kept. A browser that presents one frame late and the next early no longer costs the lock unless it happens three times within 16 frames. On a second, 48-second Shorts recording the pacing stayed locked for 25 seconds instead of 19; what remains free are videos with uneven frame times and the moments between two Shorts.
- The trace (`--trace`) says why a lock was given up.
- **Scene cuts.** At a cut the old shot used to stand still for a whole source frame (33 ms at 30 FPS) in the middle of smooth motion. The switch to the new shot now comes halfway, so the pause is split between the two shots.
- **Actual FPS** counted only the newest frame each time it read Windows' statistics, so when two frames reached the screen between two readings one was missed and the displayed rate looked up to about 10% low.
- Fixed: when a video's timing shifted by half a frame (a hiccup in the player), the picture could stop updating until frame generation was switched off and on, because every following frame was taken for a redraw between frames.
- Command line: `--target-fps display` in the app and the CLI, `--max-pixels` and `--force-16bit` in the CLI.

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
