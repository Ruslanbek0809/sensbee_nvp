# The same Qwen checkpoint is checked online before staging and offline before either job mode.
import hashlib
from pathlib import Path

from benchmark.models import QWEN3_14B

# Complete Hub model_info(files_metadata=True) listing for QWEN3_14B. LFS SHA-256 or Git blob ID.
FILES = {
    ".gitattributes": "52373fe24473b1aa44333d318f578ae6bf04b49b",
    "LICENSE": "6634c8cc3133b3848ec74b9f275acaaa1ea618ab",
    "README.md": "3f1eaf4222cee3d84fdb3c6611afd7ff3a11dd8c",
    "config.json": "37e7491082573462e8545299cdf6938e8b684e31",
    "generation_config.json": "20a8a9156fc8c3f25295ca067f61fdf120d517c5",
    "merges.txt": "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7",
    "model-00001-of-00008.safetensors": "e942bdbdf08857d16a8fef7d1dae9fceabeb4e84def6043485fe2f6f085dab0e",
    "model-00002-of-00008.safetensors": "f7c9c6eee628f5ad831d2d1d292e120505e5fcadeb38f88b4d3c4cb86306ccf9",
    "model-00003-of-00008.safetensors": "dfb8c5df9404b41ad6ae74e8b6b367135f017b4467b884cf71b17c71954f18a9",
    "model-00004-of-00008.safetensors": "eab286fec759e3e59ab228621aefa0fef14ed56039e06f959e67257d5af7604d",
    "model-00005-of-00008.safetensors": "97f0dc2992e59da95c466eff6f4fd0c8335843bbc36ed5c913a6f5150748c0e6",
    "model-00006-of-00008.safetensors": "9e8e76a013cd5e253865b792991e0b410f869b136b3c500079b531b09198e99e",
    "model-00007-of-00008.safetensors": "0aee70ee6e91dc00d818804fb47f124d13ee4ad5b4a64553e09dbf9391cd5750",
    "model-00008-of-00008.safetensors": "0d6b92296e326d39bbbaeb32c3ec454ac606da843d4c8ffa8edf010b62b8c9e0",
    "model.safetensors.index.json": "b4d92f9fec7ec78a89aaf1cf9d740ffc69cb9aac",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "417d038a63fa3de29cfde265caedae14d1a58d92",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
}


# Refuse revision or file drift before snapshot_download. The loader allows remote code.
def check_listing(info) -> None:
    actual = {f.rfilename: f.lfs.sha256 if f.lfs else f.blob_id for f in info.siblings}
    if (info.id, info.sha) != QWEN3_14B or len(info.siblings) != len(FILES) or actual != FILES:
        raise ValueError("UNEXPECTED QWEN REVISION OR FILE LIST")


# Stream even the largest shard. Small Git objects include their size in the hashed header.
def verify_file(path: Path, expected: str) -> None:
    if not path.is_file():
        raise ValueError(f"EXPECTED A REGULAR FILE: {path.name}")
    digest = hashlib.sha256()
    if len(expected) == 40:
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"QWEN CHECKPOINT FILE MISMATCH: {path.name}")


# Accept ordinary transferred files or Hub links to their exact blobs, never arbitrary links or subtrees.
def verify_checkpoint(home: Path) -> None:
    model, revision = QWEN3_14B
    root = home.resolve() / ("models--" + model.replace("/", "--"))
    folder = root / "snapshots" / revision
    if folder.resolve() != folder or {p.name for p in folder.iterdir()} != FILES.keys():
        raise ValueError("UNEXPECTED QWEN SNAPSHOT CONTENTS")
    for name, expected in FILES.items():
        path = folder / name
        if path.is_symlink() and path.resolve() != root / "blobs" / expected:
            raise ValueError(f"UNEXPECTED QWEN LINK: {name}")
        verify_file(path, expected)
