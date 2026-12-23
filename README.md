# AI Frame Generator

AI frame generation for any window on Windows. Play a film in your browser, pick its window, and RIFE adds the in-between frames on your graphics card, up to 200 FPS. The browser keeps the sound, subtitles and controls. Everything runs locally.

## Two editions

Both are free, and both do the same frame generation. The second one can also turn a moment of a film into a 3D place that you walk through.

| | **Frame Generation** | **Frame Generation + Enter World** |
|---|---|---|
| Download | [`AIVideoFrameGeneration-portable.zip`](https://github.com/bozsi-debug/AiFrameGenerator/releases/latest) | [`AIVideoFrameGeneration-EnterWorld-portable.zip`](https://github.com/bozsi-debug/AiFrameGenerator/releases/latest) |
| What it does | Smooth video up to your display's refresh rate, sharpening, HDR, crops | The same, and [Enter World](#enter-world): walk around in a film scene |
| Who it is for | **Everybody who wants smooth video.** If in doubt, take this one. | People with a strong NVIDIA card and patience who want to step into a film |
| Graphics card | Any DirectX 12 card. NVIDIA RTX is fastest. | NVIDIA RTX with 8 GB or more. Not for AMD, Intel or GTX cards. |
| Memory | 8 GB | 16 GB, better 32 GB |
| Disk | About 1 GB with TensorRT | About 25 GB: the program downloads 14 GB once, when you ask for it |
| Waiting | None | 8 to 18 minutes per scene on an RTX 2080 SUPER |

[**Download the latest release**](https://github.com/bozsi-debug/AiFrameGenerator/releases/latest) · [Two editions](#two-editions) · [Quick start](#quick-start) · [Enter World](#enter-world) · [Benchmark](docs/benchmarks.md) · [Build from source](#build-from-source) · [Results](docs/advanced-frame-generation.md) · [Support](#support) · [License](LICENSE)

> **New in 1.5:** a second edition with **Enter World**. Choose a moment of a film and walk around in it in 3D. The normal edition stays as small and as fast as it was.
>
> **Since 1.4.3:** less CPU work for the repeated pictures a browser delivers. Since 1.4.2 the window shows its own frames on a card too slow for frame generation, such as integrated graphics. Since 1.4.1 real **HDR video** keeps its blacks, highlights and wide colours: [how it was measured](docs/hdr-video.md).
>
> **Since 1.4:** an optional **FPS readout** in a corner of the video shows the source's rate and the rate that reaches the screen, such as 24 → 200 FPS. And on 1080p displays and laptops the window no longer opens with its title bar above the screen.
>
> **Since 1.3:** **FSR 1 sharpening** on any graphics card, with a 0–200% slider and Low / Medium / High presets, and FSR 1 upscaling for the fullscreen crop. The interface speaks **25 European languages** and comes in **9 colour themes**; both switch at once, also while a video plays. Scene cuts are recognised in a browser window as well, also between two shots of one set, so a music video no longer shows morphed in-between frames at its cuts.
>
> **Since 1.2:** the output matches your display's refresh rate by default (144, 165, 240 Hz or any other), HDR displays show the right brightness, and the app tells you why the output is below target. The **Benchmark** button measures your card in about a minute: [results so far](docs/benchmarks.md).

![The main window while a film plays at 200 FPS, with FSR 1 sharpening and the FPS readout on](docs/images/main-window.png)

![The FPS readout in a corner of the video, here the built-in test film: 24 → 200 FPS](docs/images/fps-readout.png)

![The same window in four of the nine themes and in German, Hungarian, French and Russian](docs/images/themes-languages.png)

## Features

- **Any window.** Windows Graphics Capture reads the selected window, and a click-through overlay shows the result in the same place, also in fullscreen. Nothing is installed into the browser or the player.
- **RIFE 4.6 to 4.26.** Nine versions to choose from, including two lite ones. RIFE 4.6 is the default.
- **TensorRT or DirectML.** NVIDIA RTX cards run the network with TensorRT after a one-click download from NVIDIA. Every other DirectX 12 card uses DirectML.
- **Output rates.** By default a frame on every refresh of your display, whatever its rate. Or 2×, 3× or 4× the source, or a fixed rate from 48 FPS up to the display's own. When the card cannot keep up, the output steps down to every second refresh instead of stuttering.
- **HDR displays.** With Windows HDR on, the picture has the same brightness as in the browser. HDR video is recognised and shown in HDR, with its shadows, highlights and wide colours: [how it was measured](docs/hdr-video.md).
- **Clean cuts.** Scene changes are detected, also in dark and letterboxed films, so different shots are never blended.
- **Picture.** Optional 21:9, 2.35:1 and 2.39:1 crops and automatic black-bar removal for wide screens. Optional AMD FSR 1 sharpening with a strength slider, and FSR 1 upscaling of a crop, on any graphics card. Optional NVIDIA RTX Video upscaling.
- **25 languages and 9 colour themes.** The interface speaks English, Bulgarian, Croatian, Czech, Danish, Dutch, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Norwegian, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish and Ukrainian, and comes in green (the default), blue, teal, violet, rose, crimson, amber, graphite or light. Both switch at once, also while a video runs.
- **Benchmark.** One button plays a built-in test film and measures the AI time per frame, the displayed FPS and dropped frames with every engine the card can run. The result can be shared as a GitHub issue, so cards can be compared.
- **Honest numbers.** Source, generated and displayed FPS come from capture and display counters, and an optional readout shows them in a corner of the video. GPU load, VRAM, clocks and temperature come from the NVIDIA driver. When the output is below target, the status block says why, and **Copy diagnostics** copies the details for a bug report.
- **Leaves no trace.** It does not run in the background and does not start with Windows. Closing the window ends every process it started.

## Quick start

1. Download one of the [two editions](#two-editions), for most people `AIVideoFrameGeneration-portable.zip`, from the [releases](https://github.com/bozsi-debug/AiFrameGenerator/releases/latest) and extract the whole file to a normal folder.
2. Start a video in your browser.
3. Double-click `AIVideoFrameGeneration.exe`. The program is not signed, so Windows may warn about an unknown publisher. Click **More info**, then **Run anyway**.
4. Choose the browser window under **Source window** and click **Turn Frame Generation on**. **Ctrl+Alt+I** switches it on and off.
5. On an NVIDIA RTX card, click **Download TensorRT from NVIDIA** once for about twice the speed.

6. Optional: click **Benchmark** to measure your card, and **Share on GitHub…** to help others see what to expect from it.

The first time a model and picture size are used with TensorRT, the network is compiled for your card. This takes one to two minutes in the background, and the video keeps playing with DirectML meanwhile.

## Enter World

Only in the edition `AIVideoFrameGeneration-EnterWorld-portable.zip`.

Play a film in any window: a browser, VLC, anything. At the moment you want to walk into, press **Ctrl+Alt+W**. The program takes that picture together with the ten before and the ten after it, and rebuilds the scene on your own graphics card: the room or the street, the people and the things in it, also the sides the film never showed. Then you walk in it with W A S D and the mouse.

- **You need not pause the film.** The pictures around the moment show what is behind people who move, and what is beside the picture when the camera turns. Only what no picture shows is painted by a neural network, so it is a plausible place, not the real set.
- **Finished worlds stay.** They are kept in the program's folder, and you can enter them again at any time.
- **Everything is made on your PC.** Nothing is uploaded.
- **What it costs.** A 14 GB download once, 25 GB on the disk, and 8 to 18 minutes per scene on an RTX 2080 SUPER, with the whole graphics card at work.
- **What it cannot do.** Extreme close-ups give a plain, mostly invented room. Pictures that are half indoors and half outdoors are refused. Houses far away have ragged edges when you walk up to them.

First use: open the **Enter World** section of the window, click **Download the files for Enter World**, and wait for the 14 GB. A stopped download goes on where it was. [How it works, what it is made of, and its limits](docs/enter-world.md).

## Requirements

These are for frame generation. Enter World needs [more](#two-editions).

| | |
|---|---|
| Windows | Windows 11 24H2 or newer, 64-bit. Windows 10 is in beta: it is not tested here, but a [shared benchmark](https://github.com/bozsi-debug/AiFrameGenerator/issues/9) from Windows 10 21H2 showed 71.6 and 72 of 72 FPS, with no frame dropped. Windows 10 may keep the yellow capture border around the video window. |
| Graphics | A DirectX 12 graphics card. TensorRT needs an NVIDIA RTX card of the 20, 30, 40 or 50 series. Integrated graphics such as Intel UHD are too slow: see [the benchmark results](docs/benchmarks.md). |
| Disk | 400 MB, plus about 600 MB for TensorRT |

## Measured results

On an RTX 2080 SUPER with a 3440 × 1440, 200 Hz display, RIFE 4.6 and TensorRT:

| Output | Displayed FPS | Inference | GPU load |
|---|---|---|---|
| 2× from 24 FPS | 50 | 3.0 ms | 20–25% |
| 120 FPS | 119–121 | 2.5 ms | 33–40% |
| 200 FPS | 199–200 | 2.4 ms | 50–55% |

A film in a browser ran at 200 FPS for three minutes with an average of 199. See [the measurements](docs/advanced-frame-generation.md), [TensorRT against DirectML](docs/tensorrt-benchmark.md) and [the model comparison](docs/store-readiness.md#models).

Results from other graphics cards are collected with the Benchmark button. With TensorRT an in-between frame takes 1.4 ms on an RTX 5090 and an RTX 5080, 3.0 ms on an RTX 2080 SUPER, 4.0 ms on an RTX 3060 and 5.2 ms on an RTX 3050 laptop: see [the benchmark results](docs/benchmarks.md) and the [shared results](https://github.com/bozsi-debug/AiFrameGenerator/issues?q=label%3Abenchmark).

## Known limits

- At a fixed output rate RIFE 4.6 or 4.7 runs in place of most other versions, because they place motion more evenly. The window says when this happens.
- DRM-protected video and exclusive fullscreen games may not be capturable.
- On a card too slow for frame generation, such as integrated graphics, the overlay steps aside and the window shows its own frames. The status block says so.
- **Filter duplicate frames** is meant for game streams that send each picture twice. Leave it off for films.
- With displays of different refresh rates, Windows draws all of them at the rate of the fastest. On a slower one the output follows that rate too, and the display shows as many of the frames as it can.
- HDR video is recognised by its highlights or wide-gamut colours. Until the first of them appears it is shown as SDR, with shadows in 8 bits. Recordings of HDR video are SDR, and RTX Video upscaling pauses during it. [Details](docs/hdr-video.md#limits).
- FSR 1 sharpening and upscaling apply to the picture the overlay shows, so they need frame generation or another picture option to be running. FSR 1 upscaling has something to enlarge only when a crop or the black-bar removal zooms the picture: the overlay is as large as the window, and the browser has already scaled the video to it.
- AI upscaling depends on the RTX Video setting of the NVIDIA driver and supports pictures up to about 2560 × 1440.

## Build from source

You need Windows 11 and PowerShell. The .NET 10 SDK is used from a portable folder, nothing is installed. Downloads and their checksums are listed in [docs/components.md](docs/components.md).

```powershell
git clone https://github.com/bozsi-debug/AiFrameGenerator.git
cd AiFrameGenerator
powershell -NoProfile -ExecutionPolicy Bypass -File tools/Build.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File tools/Package.ps1
```

One build gives both editions. `tools/Package.ps1` leaves the folder `runtime/FrameGeneration/world` out of the normal one, and the program shows Enter World only when that folder came with it.

`engine/` contains the capture, inference and presentation engine, with unit tests in `engine/tests`. `src/` contains the launcher, which keeps the engine in a Windows job object so that it always ends with the window. `world/` contains the builder and the viewer of Enter World. `tools/` contains the build, packaging, test and model conversion scripts.

## How it was made

bozsi-debug directed the project and tested it on real films. The code was written with AI coding agents: [OpenAI Codex](https://openai.com/codex) built the first versions, and [Claude Code](https://claude.com/claude-code) by Anthropic added TensorRT, the model list and most later features. The author of each commit shows which one wrote it.

## Credits

- [Interpolate-it](https://github.com/Erik84/Interpolate-it) by Erik Robberts, the engine this application is based on. MIT.
- [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) by hzwer, the RIFE networks and weights. MIT.
- [vs-rife](https://github.com/HolyWu/vs-rife) by HolyWu, network definitions and the weight mirror. MIT.
- [AMD FidelityFX Super Resolution 1](https://github.com/GPUOpen-Effects/FidelityFX-FSR) (1.0.2), the sharpening and crop upscaling. MIT.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime), Windows ML, DirectML, .NET and [Vortice.Windows](https://github.com/amerkoleci/Vortice.Windows).

The full list with all license texts is in [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt). TensorRT is NVIDIA's proprietary software and is not part of this repository or the download. The program fetches it from NVIDIA only when you ask for it.

## Support

AI Frame Generator is free and open source. If you like it, you can support its development on Ko-fi: **[ko-fi.com/keksz](https://ko-fi.com/keksz)**. Never required.

Sharing a [benchmark result](docs/benchmarks.md) or reporting a problem in an [issue](https://github.com/bozsi-debug/AiFrameGenerator/issues) helps just as much.

## License

[MIT](LICENSE). Not affiliated with NVIDIA, Microsoft or the makers of any player or browser.
