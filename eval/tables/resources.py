"""Fixed inputs for comparing CPU runs across checkouts."""

from hashlib import sha256
from urllib.request import urlopen

from huggingface_hub import snapshot_download

from waraqa.book.convert import ModelPaths, load_models_from_paths

FONT_URL = "https://raw.githubusercontent.com/google/fonts/39d11bc313031c9f68e21a297ce5e4a15cc5365e/ofl/amiri/Amiri-Regular.ttf"
REVISION = "6b7b57c6ce46d284612b5995106e5c7d3964c816"
FONT_SHA = "ab391c4147d054c48976e98322ad0eefe1427aa0e0502a12a4c75d80a70cfcd7"
DIGESTS = {
    "reader": "4b365feb518204c465543c94174d839234c07d3f00444d1ed9b7d963ee3b65d5",
    "layout": "5ce841cb310364d095f77e3093f5c105f87ee31292b3699cc8827713740b399e",
    "tables": "d57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b",
    "english": "4fe33db7096d5f684c4432f857f395c82a6cdfae783bee493aff207ee1e888fb",
    "lines": "6e58ad7b36ebe196f8dfabc26bb5a47e2dde247d8aba0c084149a00ef67af85e",
    "couplets": "dde9a28ca81d40702cce02293f76321425727a976eb74cddb74b15693f649139",
}
FILES = {key: "models/v1.onnx" if key == "reader" else f"book/{key}.onnx" for key in DIGESTS}


def checked(path, expected):
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected checksum for {path}")
    return str(path)


def models_at(directory):
    paths = ModelPaths(**{key: checked(directory / name, DIGESTS[key]) for key, name in FILES.items()})
    models = load_models_from_paths(paths, threads=1)
    for key in DIGESTS:
        if getattr(models, key, None) is None:
            raise RuntimeError(f"Required model failed to load: {key}")
    return models


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    font = directory / "Amiri-Regular.ttf"
    with urlopen(FONT_URL, timeout=60) as response:
        data = response.read()
    if sha256(data).hexdigest() != FONT_SHA:
        raise ValueError("Amiri font checksum mismatch")
    font.write_bytes(data)
    fetch_models(directory)


def fetch_models(directory):
    snapshot_download(
        "ieasybooks-org/waraqa", revision=REVISION, local_dir=directory, allow_patterns=list(FILES.values())
    )
    for key, name in FILES.items():
        checked(directory / name, DIGESTS[key])
