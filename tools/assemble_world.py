"""Puts together the folder that Enter World needs beside the program (data/world).

    python tools/assemble_world.py WORKSHOP [TARGET] [--builder=FOLDER]

WORKSHOP  a folder where the builder was prepared as docs/components.md describes: python/, venv/, models/, da3-src/, triposg-src/
TARGET    default data/world of this project
--builder the builder's own files, default world/ of this project

Large files are linked, not copied, when both folders are on the same drive. Nothing in WORKSHOP is changed.
"""
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
MODELS = """
da3-base/config.json da3-base/model.safetensors
eomt/config.json eomt/preprocessor_config.json eomt/model.safetensors
esrgan/x2plus.pth
keypoint/keypointrcnn_resnet50_fpn_coco-fc266e95.pth
klein/flux-2-klein-4b-Q4_K_M.gguf klein/flux-2-klein-4b-Q5_K_M.gguf klein/prompts.pt klein/vae.safetensors
klein-hf/model_index.json klein-hf/scheduler/scheduler_config.json klein-hf/transformer/config.json klein-hf/vae/config.json klein-hf/eight_Q5_K_M.safetensors
lama/big-lama.pt
maskrcnn/v2.pth
sam2/config.json sam2/model.safetensors sam2/preprocessor_config.json sam2/processor_config.json
siglip2/age.pt siglip2/car.pt siglip2/room.pt
triposg/model_index.json triposg/feature_extractor_dinov2/* triposg/scheduler/*
triposg/image_encoder_dinov2/config.json triposg/image_encoder_dinov2/model.safetensors
triposg/transformer/config.json triposg/transformer/half.safetensors triposg/vae/config.json triposg/vae/half.safetensors
""".split()
OPTIONAL = {"klein-hf/eight_Q5_K_M.safetensors"}            # made from the packed weights when it is missing
SKIP = {"__pycache__", ".git", "assets", "examples", "docs", "notebooks"}


def put(source: Path, target: Path) -> int:
    """Links or copies one file; returns the bytes that it needs in the finished folder."""
    size = source.stat().st_size
    if target.exists():
        if os.path.samefile(source, target):
            return size
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    return size


def tree(source: Path, target: Path, skip=SKIP) -> int:
    total = 0
    for folder, folders, files in os.walk(source):
        folders[:] = [f for f in folders if f not in skip]
        for name in files:
            if not name.endswith((".pyc", ".pdb")):
                path = Path(folder) / name
                total += put(path, target / path.relative_to(source))
    return total


def main() -> int:
    given = [a for a in sys.argv[1:] if not a.startswith("--")]
    options = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    if not given:
        print(__doc__)
        return 2
    workshop = Path(given[0]).resolve()
    target = Path(given[1]).resolve() if len(given) > 1 else HERE / "data" / "world"
    builder = Path(options.get("builder", HERE / "world")).resolve()

    home = next((line.split("=", 1)[1].strip() for line in (workshop / "venv/pyvenv.cfg").read_text("utf-8").splitlines()
                 if line.startswith("home")), None)
    missing = [m for m in MODELS if m not in OPTIONAL and not list((workshop / "models").glob(m))]
    if home is None or not Path(home, "python.exe").exists() or missing:
        print("missing:", ", ".join(missing) or "python")
        return 1

    sizes = {"python": tree(Path(home), target / "python", {"__pycache__"})}
    sizes["packages"] = tree(workshop / "venv/Lib/site-packages", target / "python/Lib/site-packages", {"__pycache__"})
    for name in ("da3-src", "triposg-src"):
        sizes[name] = tree(workshop / name, target / name)
    sizes["models"] = sum(put(f, target / f.relative_to(workshop)) for m in MODELS for f in (workshop / "models").glob(m) if f.is_file())
    for part in ("scripts", "viewer"):                       # the builder's own files are always copied: they change
        for file in (builder / part).rglob("*"):
            if file.is_file() and file.suffix in (".py", ".html") and "levels" not in file.parts:
                goal = target / file.relative_to(builder)
                goal.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file, goal)
    (target / "viewer/levels").mkdir(parents=True, exist_ok=True)
    print(f"{target}: " + ", ".join(f"{k} {v / 2**30:.1f} GB" for k, v in sizes.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
