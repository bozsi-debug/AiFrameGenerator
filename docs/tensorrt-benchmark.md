# Standard TensorRT RIFE comparison

The local benchmark is set up to use the repository's published RIFE 4.6 and 4.25 FP16 ONNX files, at 640×384 and 832×448. Each case uses the same fixed input shapes and deterministic frame pair at timestep 0.5. The synchronized host timings cover TensorRT enqueue and execution with device-resident bindings. They exclude CUDA context startup, engine build, uploads, downloads, capture, synthesis and presentation. The result is a standalone TensorRT inference diagnostic.

The host reported a GeForce RTX 2080 SUPER, compute capability 7.5 and driver 621.47. The TensorRT 10.x support matrix covers SM 7.5, and the 10.14.1 CUDA 12 build requires an NVIDIA Windows driver of at least the R537 branch. The runtime package contains a dedicated `nvinfer_builder_resource_sm75_10.dll`. Python 3.10.11 x64 was already available. See [TensorRT 10.x support matrix](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/support-matrix.html) and [10.14.1 release notes](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/release-notes-10/10.14.1.html).

| Wheel | Source | SHA-256 |
|---|---|---|
| `tensorrt_cu12_libs-10.14.1.48-py2.py3-none-win_amd64.whl` | [NVIDIA package index](https://pypi.nvidia.com/tensorrt-cu12-libs/) | `4585a3e8ff288ab63699f40566d9931dae663e3baa242c6c5b2e0b2262f1d777` |
| `tensorrt_cu12_bindings-10.14.1.48-cp310-none-win_amd64.whl` | [NVIDIA package index](https://pypi.nvidia.com/tensorrt-cu12-bindings/) | `6a9ab65ab15992b6806ce411f87bf8a4bebdb506a2b92dd2098b1db32e8ebc99` |
| `nvidia_cuda_runtime_cu12-12.9.79-py3-none-win_amd64.whl` | [NVIDIA release on PyPI](https://pypi.org/project/nvidia-cuda-runtime-cu12/12.9.79/) | `8e018af8fa02363876860388bd10ccb89eb9ab8fb0aa749aaf58430a9f7c4891` |

TensorRT and CUDA wheel metadata identify the binary distributions as proprietary NVIDIA software. Their license text travels with the extracted wheel metadata. The CUDA wheel matches the runtime component of [CUDA Toolkit 12.9 Update 1](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html). Only the PTX and SM 7.5 builder resources were extracted from the TensorRT native libraries wheel. The wheels, extracted directories, CUDA JIT cache, engines and results stay under this ignored benchmark directory.

Run from the repository root with the existing CPython 3.10 x64 executable.

```powershell
py -3.10 -I tools/Benchmark-TensorRT.py
```

## Status

No timings exist. On 2026-12-06 the runtime loaded and accepted the models, but all four cases stopped before engine creation with `TensorRT refused shape` for `img0`. The benchmark script needs a fix before it can compare the backends. It was not repeated because the PC was in use. The application uses DirectML, which met the 50 FPS fullscreen target at about 33% board load.
