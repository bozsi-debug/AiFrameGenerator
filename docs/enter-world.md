# Enter World

Pause a film, press **Build a 3D world from the paused scene** (Ctrl+Alt+W), and walk through a 3D version of the paused shot: WASD to walk, Shift to run, Space to jump, the mouse to look around, Esc to leave. Everything is made on the user's own graphics card. Nothing is sent anywhere.

The option is off by default. While it is on, the application captures the selected window, and only that window, a few times a second and remembers the pictures of the current shot. The memory starts again at every cut. The more the camera moved during the shot, the more of the real place is known. What the film did not show is painted by a neural network, so it is a plausible place, not the real set.

## Requirements

- NVIDIA RTX card with at least 8 GB, 16 GB of memory. While a scene is made, the builder uses up to about 25 GB of memory where there is that much, so other large programs should be closed. The option does not appear on weaker cards.
- The painter and the shape network need CUDA. AMD cards cannot run them yet, so the option does not appear there either.
- About 20 GB in `data/world`.
- The Edge WebView2 runtime, which is part of Windows 11, shows the finished scene.

The application asks the builder how long a scene will take on the card at hand and shows that before the start. The builder picks its picture size, weights and number of tries by the free video memory (`world/scripts/gpu.py`).

Measured on an RTX 2080 SUPER (8 GB): rooms 8 to 10 minutes, open-air scenes 10 to 18 minutes. Faster cards need less, and cards with more free video memory also work with finer pictures.

## What it can and cannot do

- Rooms and open-air scenes with a view of the ground come out best. In a close-up that shows no floor, the people give the room its size, and the room around them is mostly invented and plain.
- A picture that is half indoors and half outdoors, such as a terrace seen from the living room, has no closed room in it. The builder notices that after about a minute and a half and says so instead of making a bad scene. Pausing at a wider picture helps.
- Houses farther away than about 12 metres look right from the film's side. Walking up to them shows ragged edges.
- Films that are very dark are shown a little brighter while walking. The paused picture itself stays as it is.
- Cars become closed bodies, also when the edge of the picture cuts them off; the missing end is painted. Tents and booths do when they stand free and are whole in the picture. Houses, walls, trees and fences are built from the film's own depth and continued around the walker.
- The ground is level apart from what the film shows of its height, so a street that climbs far away becomes flatter.
- Animals and people who are cut by the side of the picture, or are very small in it, are left out.

## How it is built

| Part | Where |
|---|---|
| Shot memory, cut detection | `engine/src/InterpolatIt.Core/World/` |
| Panel, builder process, viewer window | `engine/src/InterpolatIt.App/MainWindow.World.cs`, `WorldMaker.cs`, `WorldWindow.cs` |
| Builder (Python) | `world/scripts/`, started as `world.py make NAME` |
| Viewer (WebGL 2) | `world/viewer/index.html` |
| Python, networks, finished scenes | `data/world/`, not part of the repository |

The builder runs in the launcher's job object, so it ends with the application. The application copies the builder's own files from `world/` into `data/world` whenever they changed. The film's pictures are deleted as soon as a scene is finished or stopped; only the scene itself is kept, until the user deletes it from the list. If the application was ended by force in the middle of a scene, its next start removes what was left.

Real people keep the pixels of the film. The painter adds only what the film did not show of them, such as a back or legs below the picture's edge. Faces that were not seen stay neutral, and children are never completed.

## Components

| Part | Source, pinned | License |
|---|---|---|
| Python 3.12.10 | [python-build-standalone](https://github.com/astral-sh/python-build-standalone), installed with `uv python install 3.12.10 --install-dir python --no-registry --no-bin` | PSF-2.0 |
| Python packages | `world/requirements.txt`; PyTorch 2.11.0 for CUDA 12.8 from `https://download.pytorch.org/whl/cu128`, checked on compute capability 7.5 (RTX 2080 SUPER) | see each package; PyTorch BSD-3-Clause |
| FLUX.2 klein 4B | [black-forest-labs](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) e7b7dc27f91deacad38e78976d1f2b499d76a294 (VAE, text encoder, configs), [unsloth](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF) Q4_K_M and Q5_K_M a09d5bb51ac4000ccd9643d10e9db3ed14200508 | Apache-2.0 |
| TripoSG | [code](https://github.com/VAST-AI-Research/TripoSG) fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c, weights 2c1c516d22d58db486a058d98d31bb6177344e06 | MIT |
| Depth Anything 3 Base | [code](https://github.com/ByteDance-Seed/Depth-Anything-3) 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4, weights f4a6c9b3c95e41c82048423d3493a81ec3fa810e | Apache-2.0 |
| SAM 2.1 small | facebook/sam2.1-hiera-small ee5bba1d82bb8749febdf90f45e84b687142ba03 | Apache-2.0 |
| EoMT-L ADE20K 512 | tue-mps/ade20k_semantic_eomt_large_512 aeb262f5a0bc609236d27f1277c3173ce57aeb27, SHA-256 `715f374b2bc9f2329caa99c9c3d425dcb072f2d0751a960534b4bfd35fe5930c` | MIT |
| Mask R-CNN v2, Keypoint R-CNN | torchvision `maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth`; `keypointrcnn_resnet50_fpn_coco-fc266e95.pth`, SHA-256 `fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926` | BSD-3-Clause |
| SigLIP2 base patch16-256 | google/siglip2-base-patch16-256 3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab, SHA-256 `6125cacc01fa93bdc98a0c5101cefcd69b2ed1f8ab4f38d86f4ad5984f5dc863` | Apache-2.0 |
| LaMa | Sanster/models `add_big_lama`, MD5 `e3aa4aaa15225a33ec84f9f4bc47e500` | Apache-2.0 |
| Real-ESRGAN x2plus | xinntao/Real-ESRGAN v0.2.1, SHA-256 `49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb` | BSD-3-Clause |

TripoSG's own helpers `diso` and RMBG-1.4 are for non-commercial use only and are not used. `world/scripts/shape.py` replaces them with scikit-image marching cubes and our own masks.

Four files are made from these weights on the first use or with the commands below, and are kept, because they load faster or replace a much larger file:

- `models/klein/prompts.pt`: the fixed prompts after the text encoder. The text encoder is not needed afterwards.
- `models/klein-hf/eight_Q5_K_M.safetensors`: the painter's weights in a form that is ready to run.
- `models/triposg/*/half.safetensors`: the shape network in half precision.
- `models/siglip2/age.pt`, `car.pt` and `room.pt`: the picture half of SigLIP2 with the finished sentences (`ages.py make`, `cars.py make`, `rooms.py make`).

## Prepare `data/world`

1. Prepare a workshop folder with `python/`, `venv/`, `models/`, `da3-src/` and `triposg-src/` from the sources above.
2. Run `python tools/assemble_world.py WORKSHOP`. It links or copies what is needed into `data/world` and names what is missing.
3. Start the application. The panel **Enter World** appears in its window.
