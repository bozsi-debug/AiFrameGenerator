# Checkpoint 1 — Portable local playback

## Host

Verified on Windows 11 x64 on 2026-12-06.

- AMD Ryzen 5 5600X
- NVIDIA GeForce RTX 2080 SUPER, 8,192 MiB VRAM, CUDA compute capability 7.5
- NVIDIA display driver 621.47
- Active NVIDIA display mode 3440 × 1440 at 200 Hz
- MPV v0.42.0-248-g97f1d5071, Windows x64

## Playback and lifecycle

A 45-second synthetic H.264 Matroska clip contained 1920 × 1080 video at 24 FPS, two AAC audio tracks and a subtitle track. With playback running, MPV reported 24 FPS at the input and filter output, D3D11VA decode, zero video-output and decoder drops, and an instantaneous A/V offset under 0.1 ms in the smoke samples. The corresponding nominal frame interval is 41.67 ms. The smoke samples represent ordinary playback.

The desktop smoke test verified the GUI download and repair path, video output, live GPU temperature and video resolution in the UI, audio and subtitle selection, fit and crop, Pause and Play, fullscreen and returning to windowed mode, Stop, and reopening at the saved 16-second position. The title-bar close request shut down MPV. Forcibly terminating the launcher also shut down its MPV child via the Job Object. The fallback `Start.bat` opened the desktop GUI and accepted a normal close request.

## Remaining work

1. Validate a pinned, project-local RIFE backend and model on SM 7.5. Implement frame-generation controls, model profiles, cut handling, fallback and durable engine cache only after measuring the real filter output and playback behavior.
2. Verify RTX Video Super Resolution activation, usable target sizes, and the independent AI on/off paths. Implement the supported aspect-ratio and subtitle-aware black-bar tools.
3. Integrate Jellyfin login, secure session storage, device registration and Play To. Verify stream playback, tracks and resume against the user's Jellyfin instance.
4. Measure AI playback at 1080p24 → 48, 60, 96 and 120 FPS, plus 1440p and 4K. Record sustained output cadence, frame drops, A/V sync and VRAM. Use the results to label supported targets and tune automatic fallback.

This checkpoint contains no AI runtime, frame generation, upscaling or Jellyfin client. It has no AI benchmark results or Jellyfin connection steps yet.
