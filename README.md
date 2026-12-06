# AI Video Frame Generation

Select an application window and run RIFE frame generation on it from the outside. Windows Graphics Capture provides the window image, DirectML runs inference on the NVIDIA GPU, and Direct3D presents the result in a click-through overlay. The source application continues to handle playback, sound, subtitles and input.

## Run

1. Start playback in the browser or source application.
2. Double-click `AIVideoFrameGeneration.exe` or `Start.bat`.
3. Choose the **Source window** and click **Turn Frame Generation on**. Use **Refresh** if the window opened after the launcher.
4. Press **Ctrl+Alt+I** or use the same button to stop the session. Closing the window also releases capture, the model and the overlay.

The current build supports Windows 11 24H2 or newer and a supported NVIDIA DirectX 12 adapter. It preserves the captured window's aspect ratio and uses 2× as the requested multiplier. It chooses the closest evenly paced output for the display. For example, on a 200 Hz screen it spaces a 50 FPS output four refreshes apart.

**Source FPS** is estimated from accepted visual updates. **Generated FPS** counts interpolated frames rendered by RIFE. **Actual FPS** reflects the overlay presenter. The status panel also reports the inference time, scheduled video delay, scene cuts and board-wide NVML readings. The original sound stays on the source application's timeline, so it can lead the overlay by the scheduled video delay. Protected video and exclusive fullscreen surfaces may be unavailable to Windows capture.

See the [component sources and build preparation](docs/components.md) and [browser test results](docs/window-capture.md).

## Build and test

Keep the generated `runtime/FrameGeneration` directory alongside the launcher. Settings live in `data/capture`. The shipped runtime is self-contained.

After preparing the pinned SDK and models, run the build from the project root.

```powershell
pwsh -NoProfile -File tools/Build.ps1
```

The browser smoke test uses a separate Chrome test profile under `.work` and generates its own 1080p video using FFmpeg.

```powershell
pwsh -NoProfile -File tools/Test-BrowserCapture.ps1 -Ffmpeg K:/VideoAiFrameGeneration/.work/ffmpeg.exe
pwsh -NoProfile -File tools/Test-BrowserCapture.ps1 -Ffmpeg K:/VideoAiFrameGeneration/.work/ffmpeg.exe -Fullscreen -ForceLauncher
```
