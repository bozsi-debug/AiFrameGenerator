# Changelog

## 1.5.0

- **Steady output where it used to drop for a moment.** With a film in a browser, 48 FPS fell to 45 now and then, 60 to 57 and 120 to 113 or 118, whatever rate was chosen. Reported by Igor4276 ([#13](https://github.com/bozsi-debug/AiFrameGenerator/issues/13)). Two causes were found, and both are fixed:
  - A browser shows some frames of a film a little late. Each time the program lost or found the film's rhythm because of that, it started its plan afresh, and the in-between pictures of a whole film frame were missing. It now goes from one plan to the next without a break. In a simulation of a 23.976 FPS film with late frames, the worst second had 46 of 48, 58 of 60 and 115 of 120 pictures before, and lacks at most one now. On an RTX 2080 SUPER with a shaky 25 FPS test source, the longest gap between two pictures went from 50 to 25 ms at 48 FPS and from 40 to 10 ms at 120 FPS.
  - A "24 FPS" film really has 23.976. With **Match display** or a multiplier on a 120 Hz display it falls behind the display by one refresh every eight seconds, which cost several late pictures each time. They are now spread over the longer stretch, and no refresh is left out.
- **The picture no longer falls behind the sound.** With a video a little faster than the display, such as 30 FPS at 59.94 or 119.88 Hz, **Match display** and the multiplier added more and more delay: 230 to 300 ms after four minutes in the simulation. The delay now stays where it belongs. A hole in the film (a fifth of a second without a new frame) was also taken for its rhythm once, which put the picture 220 ms behind.
- **No standing picture after the start.** When the rhythm was lost again in the first second, nothing new was shown for up to a second. And with some RIFE versions the program loaded a second network at once when the rhythm changed, which held the picture for up to a second; it now waits whether the change lasts.
- **Multipliers up to 10×.** 5×, 6×, 8× and 10× join 2×, 3× and 4×: a 24 FPS film becomes 144 FPS at 6×. The display's refresh rate is still the limit, and **Match display** already gives a picture for every refresh.
- **A new window with tabs.** Rendering, FSR and Info have a page each. The source window, the frame rates and the switch stay visible on all of them, and the window is much lower than before. Hold the mouse button on the tabs for a moment to take them to another side of the window; the menu of the right mouse button does the same.
- At a scene cut nothing can be made in between. With exact multiples the last picture is now shown again until the new shot begins, as with a fixed rate, so the FPS readout no longer dips at every cut.

A frame that the browser itself leaves out is still missed: there is nothing to make the in-between pictures from until the next one arrives.

## 1.4.3

- **Less work for frames that are not used.** A browser window delivers a picture on every refresh of the display, and most of them repeat the video frame before. The input of the AI was copied for every one of them, and is now copied only for the frames that are kept. By Harry-2546 ([#12](https://github.com/bozsi-debug/AiFrameGenerator/pull/12)), who measured 21 % less CPU use with a 4K window and 9 % less at 1280 × 720 on an RTX 5090, with the AI at 1280 × 704. On an RTX 2080 SUPER at 832 × 448 the check of an unused frame takes 0.33 ms instead of 0.47; the difference in the CPU use of the whole app was too small to measure there. The picture and the frame rate are the same.

## 1.4.2

- **A card too slow for frame generation steps aside.** On integrated graphics such as Intel UHD, one in-between frame took 50 ms, so the output fell to 22 FPS, below the 24 of the film itself (a shared benchmark). When the AI cannot make even one in-between frame per video frame and the output gains less than a fifth, the overlay now steps aside after four seconds, and the window shows itself at its own rate. The status block says why. Frame generation is tried again when the video's rate drops far enough, after switching it off and on, at another window size, and once a minute later in case the load came from another application. The benchmark still measures such a card.
- **A narrow race on resizing or stopping.** The overlay could still be using the pictures of a frame that the pipeline had just freed, when the window changed size or frame generation stopped. It was never seen to crash, and it is now closed: a frame is kept until the overlay is done with it. Found and fixed by Harry-2546 ([#10](https://github.com/bozsi-debug/AiFrameGenerator/pull/10)).
- **Nothing is left behind when frame generation cannot start.** When starting failed (for example because the diagnostics log could not be written), an overlay window and the graphics device stayed behind, one more with every try. Found and fixed by Harry-2546 ([#11](https://github.com/bozsi-debug/AiFrameGenerator/pull/11)).

## 1.4.1

- **Blacks in HDR video.** With frame generation on, the shadows of real HDR video (YouTube HDR, films) turned black and its highlights were clipped (reported on Reddit with an RTX 5070 Ti). The app brought every picture on an HDR display to 8 bits, which is right for SDR video but has nothing between black and 0.075 nits. HDR video is now recognised and keeps its brightness and colours from 0 nits up: frames are kept in HDR10's own format and the overlay shows them in 16 bits. SDR video on an HDR desktop is handled as before. The status block says which of the two it is. Recordings stay SDR, and RTX Video upscaling pauses during HDR video. [Measurements](docs/hdr-video.md).
- A quiet Support on Ko-fi link in About; hidden in Store builds.

## 1.4.0

- **FPS on the video.** "Show FPS on the video" draws a small readout into a corner of the picture: the source's rate and the rate that reaches the screen, such as 24 → 200 FPS. It is green on target and yellow or red below it. It can be switched and moved to another corner while frame generation runs, and is off by default. Recordings do not contain it. Suggested on Reddit.
- **The window opens with its title bar on the screen.** On a screen lower than the window's content (1080p displays, and most laptops with display scaling) the window opened with its title bar above the top edge. It could then be neither moved nor closed, except from the taskbar (reported on Reddit). It had been centred for the full height of its content before that height was limited to the screen. It is now placed afterwards, on the screen it opens on, and adapts when it is moved to a smaller screen or the displays change.
- **Actual FPS on a second display.** With displays of different refresh rates, Actual FPS was wrong for a window on the slower one. Windows reports the frames shown there only every few tenths of a second, 150 and more at once, and the app counted at most 16 of them: 40 to 150 FPS on a 165 Hz display next to a 200 Hz one, which shows 165. The target and the reason for a shortfall now go by that display's own rate as well; the app used to suspect G-Sync.
- **Two graphics cards of the same model.** Both can now be chosen, told apart by their PCI bus as in Task Manager. Only the first was listed, and the load, memory and temperature shown could be those of the other card (found in a [shared benchmark](https://github.com/bozsi-debug/AiFrameGenerator/issues/5)).
- **Benchmark.** DirectML now runs at the same inference size everywhere (768 × 448). It followed the captured test window, and on a display with high scaling the taller title bar made it 768 × 512. [The results](docs/benchmarks.md) now include an RTX 3060 and an RTX 5090, the latter being the first from Windows 10.
- A card's memory is shown as the size it is sold with. An RTX 5090 was listed with 31 GB.

## 1.3.1

- **Scene cuts in a browser window.** At the cuts of a video watched in a browser window (not fullscreen), the two shots were often morphed into each other: for a moment a distorted mix of both was shown, and the picture seemed to jump (reported on a YouTube music video at 200 FPS). The cut check compared the whole window, and the page around the player (title, recommendations, comments) stays the same at a cut, so two different shots looked alike. It now compares only the tiles that play the video: those that changed in at least 5% of the recent frames. A hover effect, the mouse pointer or a thumbnail that plays for a moment does not count.
- **Cuts between shots of one set.** Two shots of the same set (the same wall and table, other people, as in many music videos) correlate well even within the player. Such a cut is now also recognised by how suddenly most of the video changes at once: at least a fifth of it strongly, at least four times as much as between the frames just before, and not explained by a small shift (a pan) or a change of brightness (a flash, a light switched on).
- Measured on 47 seconds of a music video in a 3440×1392 browser window, with 24 cuts: the app found 1 of them before, now all 24, and no cut where there was none. On the screen, at 200 FPS, 40 seconds of the same video showed 21 morphed frames at 23 cuts before, and none at 17 cuts now.
- Command line: `--cut-trace FILE` in the app writes what the cut check sees, and `InterpolatIt.Cli cut-replay --file FILE` replays it through the current check.

## 1.3.0

- **FSR 1 sharpening.** AMD FidelityFX Super Resolution 1 sharpening (RCAS) of the picture the overlay shows, on any graphics card. It is off by default. A slider sets the strength from 0 to 100%, FSR's own range, and further up to 200% for videos that want more: there the change of FSR's strongest setting is enlarged, which adds halos and noise, and the window says so. Low, Medium and High set 25, 50 and 80%. It can be switched and adjusted while frame generation runs, takes effect from the next frame, and also works on its own with frame generation off. The status block shows the time it takes on the graphics card, measured with Direct3D timestamp queries. Measured on an RTX 2080 SUPER: 0.05 to 0.09 ms per frame. Suggested on Reddit.
- **FSR 1 crop upscaling.** "Enlarge the crop with FSR 1" enlarges a fullscreen crop or a picture freed of black bars with FSR 1 upscaling (EASU) instead of bilinear filtering.
- **Languages.** The interface is available in 25 European languages: English, Bulgarian, Croatian, Czech, Danish, Dutch, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Norwegian (Bokmål), Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish and Ukrainian. The choice is at the bottom of the window and applies at once. The translations were made with AI; corrections are welcome in an issue. Messages of the engine itself (errors, the reason for a shortfall, the crop status) and Copy diagnostics stay in English, so that they can be pasted into an issue.
- **Colour themes.** Green stays the default; blue, teal, violet, rose, crimson, amber, graphite and a light theme can be chosen next to the language, and switch at once.
- Command line: `--sharpen PERCENT`, `--fsr-zoom`, `--language CODE` and `--theme NAME` in the app.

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
