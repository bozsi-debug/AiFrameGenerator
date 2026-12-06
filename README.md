# AI Video Frame Generation

The first development milestone is a portable Windows x64 player for local videos. It embeds MPV with Direct3D 11 and NVIDIA hardware decoding where supported. The interface shows live playback and GPU readings, offers audio and subtitle track selection, and remembers where playback stopped.

## Run

1. Double-click `AIVideoFrameGeneration.exe` in the project root. `Start.bat` is the backup launcher.
2. Click **Setup / Repair** if MPV is missing or damaged. A successful setup shows **MPV is ready.** The current project folder already contains the verified runtime.
3. Click **Open video**. Use **Fit to screen** to preserve the original picture or **Fill / crop** to fill the video area while preserving proportions. Fill can crop subtitles that are part of the picture.
4. Click **Fullscreen** or press **F11**. Move the pointer to the bottom of the screen to show the playback controls.
5. Close the window with **X**. MPV saves the position on a normal close, and the launcher releases its Windows Job Object.

`runtime/mpv` contains the downloaded runtime. `data/positions` and `data/shaders` hold playback positions and MPV shader cache. Keep `assets/fonts` alongside the launcher for the bundled typeface. Playback works offline once MPV is present.

Setup uses the Windows copies of `curl.exe` and `tar.exe`. It verifies the pinned archive with SHA-256, extracts into a staging directory and then replaces the runtime. It can repair the project on a different Windows 11 x64 machine with a writable project folder, internet access and the built-in .NET Framework. Setup launches only the required tools and skips the bundled Windows registration scripts.

## Monitor

- **Source FPS** is the format-reported rate from MPV. Variable-rate material can have a different instantaneous cadence.
- **Filter output FPS** is MPV's estimate based on recent frame timestamps. **Frame interval** is the reciprocal of that rate. Both describe the video processing cadence.
- **Dropped frames** sums MPV's video output and decoder counters when available. **A/V sync** is MPV's latest reported audio/video timestamp difference, in milliseconds.
- NVML supplies board-wide readings for GPU usage, temperature and VRAM. A dash indicates missing data.

See the [Windows verification and remaining work](docs/checkpoint-01.md) and [component sources and licenses](docs/components.md).

## Build and test

Run the build from the project root. It uses the x64 .NET Framework compiler included with Windows.

```powershell
powershell.exe -NoProfile -File tools/Build.ps1
```

The smoke test needs a signed-in Windows desktop and a local FFmpeg executable. It creates a synthetic 1080p24 clip in `.work`, opens the built launcher and inspects MPV IPC and desktop controls. The optional switch also exercises the live Setup / Repair download.

```powershell
powershell.exe -NoProfile -File tools/Test-Player.ps1 -Ffmpeg C:/tools/ffmpeg.exe -Repair
```
