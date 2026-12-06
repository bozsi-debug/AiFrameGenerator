# AI Video Frame Generation

Select an application window and run RIFE frame generation on it from the outside. Windows Graphics Capture provides the window image, DirectML runs inference on the NVIDIA GPU, and Direct3D presents the result in a click-through overlay. The source application continues to handle playback, sound, subtitles and input.

## Run

1. Start playback in the browser or source application.
2. Double-click `AIVideoFrameGeneration.exe` or `Start.bat`.
3. Check the **Source window** (a Jellyfin or Comet window is preselected when found) and click **Turn Frame Generation on**. Use **Refresh** if the window opened after the launcher.
4. Press **Ctrl+Alt+I** to switch frame generation. The main stop button releases the complete session. Closing the window also releases capture, the model and the overlay.

The current build supports Windows 11 24H2 or newer and a supported NVIDIA DirectX 12 adapter. Choose an automatic 2×, 3× or 4× cadence, or request 48, 50, 60, 72, 96, 100, 120, 144, 192 or 200 FPS. A fixed target that does not divide the measured refresh uses alternating refresh intervals. Targets above 60 FPS are marked experimental. The display caps the target, and the dashboard flags output that falls behind the target. For example, on a 200 Hz screen 50 FPS uses four refreshes per frame, while 48 FPS uses a mix of four and five.

**Performance**, **Balanced** and **Quality** set the upper resolution for RIFE motion estimation. **Automatic** starts with a smaller budget for high targets and lowers its budget when inference or missed frames indicate sustained load. Both RIFE models are selectable. The scheduler can use RIFE 4.6 for continuous timesteps when RIFE 4.25 is selected.

Scene-change detection and duplicate filtering are enabled by default and can be saved independently. Optional **AI upscaling** attempts NVIDIA RTX Video Super Resolution with or without RIFE. It verifies a real change in pixels before reporting upscaling as active. Its internal enlarged frame is resampled to the selected window bounds. The RTX driver setting controls availability.

The original aspect is the default. The fullscreen overlay offers 21:9, 2.35:1, 2.39:1 and automatic black-bar detection. Manual cropping can clip source content. Automatic removal requires stable borders and preserves the visible picture, so some borders can remain on a display with a different aspect ratio.

**Source FPS** is estimated from accepted visual updates. **Generated FPS** counts interpolated frames rendered by RIFE. **Actual FPS** counts distinct display confirmations from DXGI and is unavailable while confirmations are missing. The panel reports inference time, scheduled picture delay, scene cuts, frame counters and board-wide NVML readings. The original sound continues on the source application's timeline. Protected video and exclusive fullscreen surfaces may be unavailable to Windows capture.

See the [component sources and build preparation](docs/components.md), [baseline browser test](docs/window-capture.md), and [Advanced Frame Generation results](docs/advanced-frame-generation.md).

## Build and test

Keep the generated `runtime/FrameGeneration` directory alongside the launcher. Settings live in `data/capture`. The shipped runtime is self-contained.

After preparing the pinned SDK and models, run the build from the project root.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools/Build.ps1
```

The browser smoke test uses a separate Chrome test profile under `.work` and generates its own 1080p video using FFmpeg.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools/Test-BrowserCapture.ps1 -Ffmpeg K:/VideoAiFrameGeneration/.work/ffmpeg.exe
powershell -NoProfile -ExecutionPolicy Bypass -File tools/Test-BrowserCapture.ps1 -Ffmpeg K:/VideoAiFrameGeneration/.work/ffmpeg.exe -Fullscreen -ForceLauncher
powershell -NoProfile -ExecutionPolicy Bypass -File tools/Measure-AdvancedModes.ps1 -Ffmpeg K:/VideoAiFrameGeneration/.work/ffmpeg.exe
```
