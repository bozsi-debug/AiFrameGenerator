# Enter World

Play a film, press **Build a 3D world from this moment** (Ctrl+Alt+W) at the moment you want to walk into, and walk through a 3D version of that shot: WASD to walk, Shift to run, Space to jump, the mouse to look around, Esc to leave. Everything is made on the user's own graphics card. Nothing is sent anywhere.

Enter World is part of the edition `AIVideoFrameGeneration-EnterWorld-portable.zip`. The normal edition does not contain it.

The option is off by default. While it is on, the application captures the selected window, and only that window, and keeps the sharpest picture of every 0.2 seconds in memory for 8 seconds, and of every 0.4 seconds for 30 seconds.

## The pictures around the moment

The film need not be paused. When the button is pressed, the application takes the sharpest picture of the last third of a second, the ten pictures before it (and up to three earlier ones of the same shot), and then waits for the next ten. It stops at a cut. The pictures are 0.4 seconds apart, so they cover about four seconds on both sides. In a short shot they are 0.2 seconds apart, so two seconds on a side still give ten; a shot that is cut sooner gives fewer.

- If the film is paused, a player that offers its play button to Windows (browsers do) is asked to play on for these seconds and is then paused again. With other players the user can do it; otherwise only the pictures before are used.
- Who reaches for the pause button calls up the player's controls. A chosen picture with a progress bar that the others do not have is replaced by its nearest neighbour without one, and other pictures with such a bar are left out. What the player draws over a paused film is known exactly, because the film itself stands still: pictures that still show it after the film goes on are left out too.
- `world/scripts/around.py` finds how every picture lies in the chosen one. What people hide in the chosen picture is taken from pictures in which they stand elsewhere. When the camera turned, all pictures are joined into one wide one, and the place is built from that. Cars that drive are left out, so that they do not appear twice.
- What none of the pictures shows is painted by a neural network, so it is a plausible place, not the real set.

## Requirements

- NVIDIA RTX card with at least 8 GB, 16 GB of memory. While a scene is made, the builder uses up to about 25 GB of memory where there is that much, so other large programs should be closed. On weaker cards the application says so and keeps the feature off.
- The painter and the shape network need CUDA. AMD cards cannot run them yet.
- About 25 GB of free space. The finished folder `data/world` has about 20 GB.
- The Edge WebView2 runtime, which is part of Windows 11, shows the finished scene.

## The download

The application fetches the builder's own Python, its packages and the networks from the addresses in `world/files.json`: 113 files, 14.4 GB. Most of them come from their original places. The files that this project converted (the fixed prompts after the text encoder, the shape network in half precision, the picture half of SigLIP2) come from the release `enter-world-files-1` of this repository. Every file gets its name only after its SHA-256 was found right. Everything goes into the application's folder; nothing is installed in Windows.

## Time

The application asks the builder how long a scene will take on the card at hand and shows that before the start. The builder picks its picture size, weights and number of tries by the free video memory (`world/scripts/gpu.py`).

Measured on an RTX 2080 SUPER (8 GB): rooms 8 to 10 minutes, open-air scenes 10 to 18 minutes. Faster cards need less, and cards with more free video memory also work with finer pictures.

## What it can and cannot do

- Rooms and open-air scenes with a view of the ground come out best. In a close-up that shows no floor, the people give the room its size, and the room around them is mostly invented and plain.
- A picture that is half indoors and half outdoors, such as a terrace seen from the living room, has no closed room in it. The builder notices that after about a minute and a half and says so instead of making a bad scene. Choosing a wider picture helps.
- Houses farther away than about 12 metres look right from the film's side. Walking up to them shows ragged edges.
- Films that are very dark are shown a little brighter while walking. The chosen picture itself stays as it is.
- Cars become closed bodies, also when the edge of the picture cuts them off; the missing end comes from the other pictures of the shot or is painted. Tents and booths do when they stand free and are whole in the picture. Houses, walls, trees and fences are built from the film's own depth and continued around the walker.
- The ground is level apart from what the film shows of its height, so a street that climbs far away becomes flatter.
- Animals and people who are cut by the side of the picture, or are very small in it, are left out.

## How it is built

| Part | Where |
|---|---|
| Shot memory, cut detection, download | `engine/src/InterpolatIt.Core/World/` |
| List of the downloads | `world/files.json`, made by `tools/world_files.py` |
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
| TripoSG, weights only | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) 2c1c516d22d58db486a058d98d31bb6177344e06 | MIT |
| Depth Anything 3 Base | [code](https://github.com/ByteDance-Seed/Depth-Anything-3) 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4, weights f4a6c9b3c95e41c82048423d3493a81ec3fa810e | Apache-2.0 |
| SAM 2.1 small | facebook/sam2.1-hiera-small ee5bba1d82bb8749febdf90f45e84b687142ba03 | Apache-2.0 |
| EoMT-L ADE20K 512 | tue-mps/ade20k_semantic_eomt_large_512 aeb262f5a0bc609236d27f1277c3173ce57aeb27, SHA-256 `715f374b2bc9f2329caa99c9c3d425dcb072f2d0751a960534b4bfd35fe5930c` | MIT |
| Mask R-CNN v2, Keypoint R-CNN | torchvision `maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth`; `keypointrcnn_resnet50_fpn_coco-fc266e95.pth`, SHA-256 `fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926` | BSD-3-Clause |
| SigLIP2 base patch16-256 | google/siglip2-base-patch16-256 3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab, SHA-256 `6125cacc01fa93bdc98a0c5101cefcd69b2ed1f8ab4f38d86f4ad5984f5dc863` | Apache-2.0 |
| LaMa | Sanster/models `add_big_lama`, MD5 `e3aa4aaa15225a33ec84f9f4bc47e500` | Apache-2.0 |
| Real-ESRGAN x2plus | xinntao/Real-ESRGAN v0.2.1, SHA-256 `49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb` | BSD-3-Clause |

The program that TripoSG was published with is not used, because it contains parts under licenses that do not apply in the European Union, the United Kingdom and South Korea (Tencent HunyuanDiT, FlashVDM) or that are for non-commercial use only (`diso`, RMBG-1.4). `world/scripts/solid.py` is our own code for the published weights; on the same input it gives the same numbers as the original. `world/scripts/shape.py` searches the surface with scikit-image marching cubes.

Four files are made from these weights on the first use or with the commands below, and are kept, because they load faster or replace a much larger file:

- `models/klein/prompts.pt`: the fixed prompts after the text encoder. The text encoder is not needed afterwards.
- `models/klein-hf/eight_Q5_K_M.safetensors`: the painter's weights in a form that is ready to run.
- `models/triposg/*/half.safetensors`: the shape network in half precision.
- `models/siglip2/age.pt`, `car.pt` and `room.pt`: the picture half of SigLIP2 with the finished sentences (`ages.py make`, `cars.py make`, `rooms.py make`).

## Prepare `data/world` by hand

Only needed to work on the builder itself; the application downloads the finished files.

1. Prepare a workshop folder with `python/`, `venv/`, `models/`, and `da3-src/` from the sources above.
2. Run `python tools/assemble_world.py WORKSHOP`. It links or copies what is needed into `data/world` and names what is missing.
3. After a change of the networks or packages, run `python tools/world_files.py` (see its first lines) and upload the files it writes.
