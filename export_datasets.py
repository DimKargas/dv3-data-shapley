"""Download datasets through OpenDataVal and save them as plain .npz files.

Runs in the separate OpenDataVal environment (.venv-odv), because OpenDataVal pins
older torch/transformers versions than pyDVL. The main experiments (.venv) only read
the .npz files, so the two libraries never have to live in one environment.

Usage:
    .venv-odv/bin/python export_datasets.py electricity 2dplanes cifar10-embeddings
"""
import sys
from pathlib import Path

import numpy as np

from opendataval.dataloader import Register

OUT = Path(__file__).parent / "data"
CACHE = OUT / "odv_cache"


def load_cifar10_embeddings():
    """ResNet50 embeddings of the 50,000 CIFAR10 training images.

    The first call runs OpenDataVal's embedder (ResNet50, avgpool output, 2048 dims) and
    caches the batches on disk. OpenDataVal's own label transform breaks on this dataset,
    so we read the cached embedding batches and the labels (same order, no shuffling) here.
    """
    from torchvision.datasets import CIFAR10
    from opendataval.dataloader.util import FolderDataset

    root = CACHE / "cifar10-embeddings"
    embed_path = root / "CIFAR10_embed"
    if not FolderDataset.exists(embed_path):
        try:  # computes and caches the embeddings, then fails on labels
            Register.Datasets["cifar10-embeddings"].load_data(cache_dir=str(CACHE))
        except AttributeError:
            pass
    fd = FolderDataset.load(embed_path)
    X, b = [], 0
    while sum(map(len, X)) < len(fd):
        X.append(fd.get_batch(b).numpy())
        b += 1
    y = np.array(CIFAR10(root=root, train=True, download=False).targets)
    return np.concatenate(X), y


def export(name: str) -> None:
    out_file = OUT / f"{name}.npz"
    if out_file.exists():
        print(f"{name}: already exported -> {out_file}")
        return
    if name == "cifar10-embeddings":
        X, y = load_cifar10_embeddings()
    else:
        X, y = Register.Datasets[name].load_data(cache_dir=str(CACHE))
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    if y.ndim == 2:  # one-hot -> class index
        y = y.argmax(axis=1)
    y = y.astype(np.int64)
    np.savez_compressed(out_file, X=X, y=y)
    classes, counts = np.unique(y, return_counts=True)
    print(f"{name}: X {X.shape}, classes {dict(zip(classes.tolist(), counts.tolist()))} -> {out_file}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        export(name)
