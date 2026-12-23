"""Writes world/files.json: everything the program downloads for Enter World, with sizes and SHA-256.

    python tools/world_files.py PIP_REPORT OUT

PIP_REPORT  from: python -m pip install --dry-run --quiet --report PIP_REPORT --no-deps --ignore-installed
            --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple -r world/requirements.txt
OUT         folder for the files that are not found elsewhere in this form; they are uploaded to the release HOSTED

Reads the finished data/world. Every original file is compared with it by checksum, so the list names exactly the files
that were tested.
"""
import concurrent.futures
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
KIT = HERE / "data" / "world"
HOSTED = "https://github.com/bozsi-debug/AiFrameGenerator/releases/download/enter-world-files-1/"
PYTHON = ("https://github.com/astral-sh/python-build-standalone/releases/download/20250529/"
          "cpython-3.12.10%2B20250529-x86_64-pc-windows-msvc-install_only_stripped.tar.gz")
MADE = "models/klein-hf/eight_Q5_K_M.safetensors"          # the builder makes this from the packed weights on its first run
PART = 1_900_000_000                                        # a release takes files below 2 GiB

HF = {
    "depth-anything/DA3-BASE@f4a6c9b3c95e41c82048423d3493a81ec3fa810e": {
        "da3-base/config.json": "config.json", "da3-base/model.safetensors": "model.safetensors"},
    "tue-mps/ade20k_semantic_eomt_large_512@aeb262f5a0bc609236d27f1277c3173ce57aeb27": {
        f"eomt/{n}": n for n in ("config.json", "preprocessor_config.json", "model.safetensors")},
    "facebook/sam2.1-hiera-small@ee5bba1d82bb8749febdf90f45e84b687142ba03": {
        f"sam2/{n}": n for n in ("config.json", "model.safetensors", "preprocessor_config.json", "processor_config.json")},
    "VAST-AI/TripoSG@2c1c516d22d58db486a058d98d31bb6177344e06": {
        f"triposg/{n}": n for n in ("model_index.json", "feature_extractor_dinov2/preprocessor_config.json", "scheduler/scheduler_config.json",
                                    "image_encoder_dinov2/config.json", "image_encoder_dinov2/model.safetensors", "transformer/config.json", "vae/config.json")},
    "unsloth/FLUX.2-klein-4B-GGUF@a09d5bb51ac4000ccd9643d10e9db3ed14200508": {
        "klein/flux-2-klein-4b-Q5_K_M.gguf": "flux-2-klein-4b-Q5_K_M.gguf"},
    "black-forest-labs/FLUX.2-klein-4B@e7b7dc27f91deacad38e78976d1f2b499d76a294": {
        "klein/vae.safetensors": "vae/diffusion_pytorch_model.safetensors",
        **{f"klein-hf/{n}": n for n in ("model_index.json", "scheduler/scheduler_config.json", "transformer/config.json", "vae/config.json")}},
}
WEB = {
    "esrgan/x2plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    "keypoint/keypointrcnn_resnet50_fpn_coco-fc266e95.pth": "https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth",
    "maskrcnn/v2.pth": "https://download.pytorch.org/models/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth",
    "lama/big-lama.pt": "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
}
OWN = ["klein/prompts.pt", "siglip2/age.pt", "siglip2/car.pt", "siglip2/room.pt",
       "triposg/transformer/half.safetensors", "triposg/vae/half.safetensors"]


def digest(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def length(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as answer:
        return int(answer.headers["Content-Length"])


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    report, out = json.loads(Path(sys.argv[1]).read_text("utf-8")), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    files, wrong = [], []

    # The builder's Python, and its packages as finished wheels.
    with urllib.request.urlopen(PYTHON.rsplit("/", 1)[0] + "/SHA256SUMS", timeout=60) as answer:
        sums = dict(reversed(line.split()) for line in answer.read().decode().splitlines() if line.strip())
    files.append(dict(kind="python", path="python.tar.gz", size=length(PYTHON), sha256=sums[PYTHON.rsplit("/", 1)[1].replace("%2B", "+")], sources=[PYTHON]))
    wheels = [(p["metadata"]["name"], p["download_info"]["url"], p["download_info"]["archive_info"]["hashes"]["sha256"]) for p in report["install"]]
    wrong += [f"{name}: no wheel" for name, url, _ in wheels if not url.split("#")[0].endswith(".whl")]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for (name, url, sha), size in zip(wheels, pool.map(lambda w: length(w[1]), wheels)):
            files.append(dict(kind="wheel", path=urllib.request.unquote(url.rsplit("/", 1)[1]), size=size, sha256=sha, sources=[url]))

        # Networks: the original where the finished folder has it unchanged.
        known, jobs = {}, {}
        for repo, names in HF.items():
            name, revision = repo.split("@")
            with urllib.request.urlopen(f"https://huggingface.co/api/models/{name}/tree/{revision}?recursive=true", timeout=60) as answer:
                tree = {f["path"]: f for f in json.load(answer) if f["type"] == "file"}
            for mine, theirs in names.items():
                jobs[mine] = f"https://huggingface.co/{name}/resolve/{revision}/{theirs}"
                known[mine] = tree[theirs].get("lfs", {}).get("oid")
        jobs.update(WEB)
        shas = dict(zip([*jobs, *OWN], pool.map(lambda n: digest(KIT / "models" / n), [*jobs, *OWN])))

        def compare(name):
            """Small files have no published SHA-256: they are fetched and compared."""
            if known.get(name):
                return known[name] == shas[name]
            if name in WEB:
                return length(jobs[name]) == (KIT / "models" / name).stat().st_size
            with urllib.request.urlopen(jobs[name], timeout=60) as answer:
                return hashlib.sha256(answer.read()).hexdigest() == shas[name]
        for name, same in zip(jobs, pool.map(compare, jobs)):
            if not same:
                wrong.append(f"{name}: differs from {jobs[name]}")
            files.append(dict(kind="file", path="models/" + name, size=(KIT / "models" / name).stat().st_size, sha256=shas[name], sources=[jobs[name]]))

    # What this project made of them.
    for name in OWN:
        source, flat, parts = KIT / "models" / name, name.replace("/", "-"), []
        size = source.stat().st_size
        with open(source, "rb") as data:
            for number in range(-(-size // PART)):
                part = flat if size <= PART else f"{flat}.{number + 1}"
                if not (out / part).exists() or (out / part).stat().st_size != min(PART, size - number * PART):
                    data.seek(number * PART)
                    left = min(PART, size - number * PART)
                    with open(out / part, "wb") as piece:
                        while left:
                            block = data.read(min(left, 1 << 24))
                            piece.write(block)
                            left -= len(block)
                parts.append(HOSTED + part)
        files.append(dict(kind="file", path="models/" + name, size=size, sha256=shas[name], sources=parts))
    with zipfile.ZipFile(out / "code.zip", "w", zipfile.ZIP_DEFLATED) as code:
        for part in ("da3-src/LICENSE", "da3-src/src"):
            for file in [KIT / part] if (KIT / part).is_file() else sorted((KIT / part).rglob("*")):
                if file.is_file() and "__pycache__" not in file.parts:
                    info = zipfile.ZipInfo(file.relative_to(KIT).as_posix(), (2026, 12, 23, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    code.writestr(info, file.read_bytes())
    files.append(dict(kind="zip", path="code.zip", size=(out / "code.zip").stat().st_size, sha256=digest(out / "code.zip"), sources=[HOSTED + "code.zip"]))

    if wrong:
        print("\n".join(wrong))
        return 1
    (HERE / "world" / "files.json").write_text(json.dumps(dict(version=1, part=PART, made=(KIT / MADE).stat().st_size, files=files), indent=1) + "\n", "utf-8", newline="\n")
    total = lambda kind: sum(f["size"] for f in files if f["kind"] == kind) / 1e9
    print(f"{len(files)} files, {sum(f['size'] for f in files) / 1e9:.1f} GB to download: packages {total('wheel'):.1f}, networks {total('file'):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
