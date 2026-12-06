# Component sources and compatibility

## Used in this milestone

| Component | Source and license | Use |
|---|---|---|
| MPV for Windows x64 | [Shinchiro release 20261204](https://github.com/shinchiro/mpv-winbuild-cmake/releases/tag/20261204), [MPV source at the packaged commit](https://github.com/mpv-player/mpv/tree/97f1d50712), [MPV copyright and license terms](https://github.com/mpv-player/mpv/blob/97f1d50712/Copyright) | The upstream binary is downloaded unchanged. MPV defaults to GPL-2.0-or-later with LGPL build options and separate notices for incorporated dependencies. |
| Source Sans 3 | [Adobe Source Sans 3.052R](https://github.com/adobe-fonts/source-sans/tree/3.052R), [bundled SIL Open Font License 1.1](../assets/fonts/SourceSans3-LICENSE.md) | The upstream Regular and Bold TTF files load privately into the launcher process. |
| NVML | [NVIDIA Management Library](https://developer.nvidia.com/management-library-nvml) | Uses the library already provided by the installed NVIDIA driver. |
| FFmpeg | [Shinchiro release 20261204](https://github.com/shinchiro/mpv-winbuild-cmake/releases/tag/20261204), [FFmpeg license information](https://ffmpeg.org/legal.html) | Used only by the smoke test to synthesize its own video and audio. The standalone FFmpeg executable is optional and is outside the runtime. |

The runtime asset is `mpv-x86_64-20261204-git-97f1d50712.7z`, pinned to SHA-256 `6c80424a11a5efd1f08b2a444af4111eec2d480ee5eef0992c2103d5058a9325`. The test used `ffmpeg-x86_64-git-2c28a8c9a.7z`, verified as SHA-256 `278030494ce1a7d95ad7858f11f67fe7297a3a80b888c8efd5c13a8e9cc9bfac`.

## References for the next milestone

| Reference | Findings |
|---|---|
| [Cryspia/windows-jellyfin-mpv-rife](https://github.com/Cryspia/windows-jellyfin-mpv-rife) | Useful as a reference for player and filter configuration. The turnkey package specifies RTX 30-series or later, so it was skipped for this RTX 2080 SUPER. No repository license was identified. |
| [jellyfin/jellyfin-mpv-shim](https://github.com/jellyfin/jellyfin-mpv-shim) | Candidate for browser Play To and playback sessions. The combined project is [GPLv3](https://github.com/jellyfin/jellyfin-mpv-shim/blob/master/LICENSE.md). |
| [We0M/realtime-RIFE-portable](https://github.com/We0M/realtime-RIFE-portable) | Reference for a portable MPV, VapourSynth, Python and vs-mlrt stack. Its published performance measurements use an RTX 3070. No repository license was identified. |
| [AmusementClub/vs-mlrt](https://github.com/AmusementClub/vs-mlrt) | GPL-3.0. Candidate with the standard TensorRT backend. Pin the Windows package after checking its CUDA and TensorRT versions, GPU support, exact model artifacts and redistribution terms. |
| [HolyWu/vs-rife](https://github.com/HolyWu/vs-rife) | MIT-licensed alternative using PyTorch and VapourSynth with optional TensorRT dependencies. Its PyTorch and CUDA wheel requirements also need verification on Turing. |

The current [TensorRT hardware support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html) includes SM 7.5. Validate the selected release and Windows CUDA libraries separately, then build and run a real model on this GPU before publishing supported targets. NVIDIA lists RTX Video support for the RTX 20 series, and MPV exposes NVIDIA scaling through `d3d11vpp`. Driver activation and output scaling need a playback check on this device. [NVIDIA RTX Video FAQ](https://nvidia.custhelp.com/app/answers/detail/a_id/5448/) · [MPV video filters](https://mpv.io/manual/master/#video-filters)
